"""Independent BM25 keyword retrieval over every eligible chunk of ONE project.

This is a real inverted index, not a re-scoring of vector-search candidates: a chunk the embedding model ranks nowhere near the
top can still be found here by an exact term (an error code, a product name, a rare acronym).

* Built lazily per project from the chunk text in MongoDB (embeddings are not loaded), kept in an in-process LRU cache and
  rebuilt automatically when the project's chunks change (a cheap `count + newest _id` version check on every search, plus explicit
  invalidation when a document is added or deleted). Nothing is ever shared between projects: the index of project A is only built
  from `{"project_id": A}` and only ever returned for A.
* Parameters k1 and b are configurable (Okapi BM25, Lucene-style idf `ln(1 + (N - df + 0.5)/(df + 0.5))`).
* No external search service: this keeps the MongoDB-only architecture. Trade-off: the index lives in this process's memory, so it
  scales with chunks per project (capped by `BM25_MAX_CHUNKS`; above the cap BM25 reports unavailable and the engine falls back to dense).
"""
import logging
import math
import threading
from collections import OrderedDict, defaultdict

from bson import ObjectId
from pymongo.database import Database

from app.db.mongo import CHUNKS
from app.services.retrieval.types import Candidate
from app.services.text_analysis import term_list

logger = logging.getLogger("researchpilot.bm25")


class Bm25Unavailable(Exception):
    """The index can't be built or used (too large, database error). The engine falls back to dense retrieval."""


class Bm25Index:
    def __init__(self, docs: list[dict]):
        self.docs = docs
        self.lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            terms = term_list(f"{d.get('section') or ''} {d['text']}")
            self.lengths.append(len(terms))
            counts: dict[str, int] = defaultdict(int)
            for t in terms:
                counts[t] += 1
            for t, tf in counts.items():
                self.postings[t].append((i, tf))
        self.n = len(docs)
        self.avg_len = (sum(self.lengths) / self.n) if self.n else 0.0

    def search(self, query: str, top_n: int, k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
        """[(doc position, score)] best first; chunks with no query term are never returned."""
        if not self.n:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in set(term_list(query)):
            posting = self.postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for i, tf in posting:
                norm = 1 - b + b * (self.lengths[i] / self.avg_len if self.avg_len else 1.0)
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * norm)
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]


class Bm25Cache:
    """Per-project index cache. Thread-safe; at most `max_projects` indexes are kept (least recently used evicted)."""

    def __init__(self, max_projects: int = 16):
        self.max_projects = max_projects
        self._items: OrderedDict[str, tuple[tuple, Bm25Index]] = OrderedDict()
        self._lock = threading.Lock()
        self.builds = 0  # for tests / diagnostics

    def invalidate(self, project_id: ObjectId | str) -> None:
        with self._lock:
            self._items.pop(str(project_id), None)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def get(self, db: Database, project_id: ObjectId, max_chunks: int) -> Bm25Index:
        key = str(project_id)
        try:
            version = _version(db, project_id)
        except Exception as exc:
            raise Bm25Unavailable(type(exc).__name__) from None
        with self._lock:
            hit = self._items.get(key)
            if hit and hit[0] == version:
                self._items.move_to_end(key)
                return hit[1]
        if version[0] > max_chunks:
            raise Bm25Unavailable(f"project has {version[0]} chunks (limit {max_chunks})")
        index = _build(db, project_id)
        with self._lock:
            self.builds += 1
            self._items[key] = (version, index)
            self._items.move_to_end(key)
            while len(self._items) > self.max_projects:
                self._items.popitem(last=False)
        return index


def _version(db: Database, project_id: ObjectId) -> tuple[int, str]:
    count = db[CHUNKS].count_documents({"project_id": project_id})
    newest = next(iter(db[CHUNKS].find({"project_id": project_id}, {"_id": 1}).sort("_id", -1).limit(1)), None)
    return count, str(newest["_id"]) if newest else ""


def _build(db: Database, project_id: ObjectId) -> Bm25Index:
    docs = []
    # embeddings are deliberately not projected: the index only needs text and provenance
    for c in db[CHUNKS].find({"project_id": project_id}, {"embedding": 0}):
        if c.get("project_id") != project_id:  # defence in depth
            continue
        meta = c.get("metadata") or {}
        docs.append({
            "chunk_id": str(c["_id"]), "document_id": str(c["document_id"]), "project_id": str(c["project_id"]),
            "filename": meta.get("filename", "unknown"), "page": meta.get("page"), "chunk_index": int(c.get("chunk_index", 0)),
            "text": c["text"], "section": meta.get("section"), "title": meta.get("title"),
        })
    logger.info("bm25 index built", extra={"project_id": str(project_id), "chunks": len(docs)})
    return Bm25Index(docs)


CACHE = Bm25Cache()


class Bm25Retriever:
    """Searches the whole project's chunk collection by keyword. `project_id` is fixed per call."""

    def __init__(self, db: Database, k1: float = 1.5, b: float = 0.75, max_chunks: int = 100_000, cache: Bm25Cache | None = None):
        self.db, self.k1, self.b, self.max_chunks = db, k1, b, max_chunks
        self.cache = cache or CACHE

    def retrieve(self, project_id: ObjectId, query: str, top_n: int) -> list[Candidate]:
        index = self.cache.get(self.db, project_id, self.max_chunks)
        out: list[Candidate] = []
        for rank, (i, score) in enumerate(index.search(query, top_n, self.k1, self.b), start=1):
            d = index.docs[i]
            if d["project_id"] != str(project_id):
                continue
            out.append(Candidate(
                chunk_id=d["chunk_id"], document_id=d["document_id"], project_id=d["project_id"], filename=d["filename"],
                page=d["page"], chunk_index=d["chunk_index"], text=d["text"], section=d["section"], title=d["title"],
                bm25_score=float(score), bm25_rank=rank,
            ))
        return out
