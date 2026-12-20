"""Test-only emulation of MongoDB Atlas Vector Search on top of mongomock.

mongomock has no `$vectorSearch` stage and the sandbox can't reach Atlas, so this patches
`aggregate` / `list_search_indexes` / `create_search_index` to follow Atlas' documented behaviour:

  * score = (1 + cosine) / 2        (Atlas' normalisation for the `cosine` similarity)
  * `filter` restricts candidates   (equality filters on declared filter fields)
  * results are the top `limit` by score and `$project` can add {"$meta": "vectorSearchScore"}

It is NOT a substitute for running against real Atlas: see scripts/atlas_smoke_test.py.
"""
import math

import mongomock
from pymongo.errors import OperationFailure


class VectorEmulator:
    def __init__(self, leaky: bool = False):
        self.leaky = leaky  # True = ignore `filter` (simulates a broken/forgotten filter)
        self.vector_search_calls: list[dict] = []
        self.search_indexes: dict[str, dict] = {}
        self.fail_with: Exception | None = None
        self.search_indexes_supported = True

    def install(self, monkeypatch):
        emu = self
        original_aggregate = mongomock.collection.Collection.aggregate

        def aggregate(self_, pipeline, *args, **kwargs):
            if pipeline and "$vectorSearch" in pipeline[0]:
                if emu.fail_with:
                    raise emu.fail_with
                return iter(emu._run(self_, pipeline))
            return original_aggregate(self_, pipeline, *args, **kwargs)

        def list_search_indexes(self_, name=None, **kw):
            if not emu.search_indexes_supported:
                raise OperationFailure("Search indexes are not supported on this server")
            return iter([d for n, d in emu.search_indexes.items() if name in (None, n)])

        def create_search_index(self_, model, **kw):
            if not emu.search_indexes_supported:
                raise OperationFailure("Search indexes are not supported on this server")
            doc = model.document
            emu.search_indexes[doc["name"]] = doc
            return doc["name"]

        monkeypatch.setattr(mongomock.collection.Collection, "aggregate", aggregate)
        monkeypatch.setattr(mongomock.collection.Collection, "list_search_indexes", list_search_indexes, raising=False)
        monkeypatch.setattr(mongomock.collection.Collection, "create_search_index", create_search_index, raising=False)
        return self

    def _run(self, collection, pipeline):
        spec = pipeline[0]["$vectorSearch"]
        self.vector_search_calls.append(spec)
        assert spec["limit"] <= spec["numCandidates"], "Atlas requires limit <= numCandidates"
        query = spec["queryVector"]
        docs = list(collection.find({} if self.leaky else spec.get("filter", {})))
        scored = []
        for d in docs:
            emb = d.get("embedding")
            if not emb or len(emb) != len(query):
                continue
            dot = sum(a * b for a, b in zip(emb, query))
            norm = math.sqrt(sum(a * a for a in emb)) * math.sqrt(sum(b * b for b in query)) or 1.0
            scored.append((((1 + dot / norm) / 2), d))
        scored.sort(key=lambda t: t[0], reverse=True)
        out = []
        for score, d in scored[: spec["limit"]]:
            proj = pipeline[1]["$project"] if len(pipeline) > 1 else {}
            row = {"_id": d["_id"]} if proj else dict(d)
            for key, val in proj.items():
                if isinstance(val, dict) and val.get("$meta") == "vectorSearchScore":
                    row[key] = score
                elif val == 1:
                    row[key] = d.get(key)
            out.append(row)
        return out
