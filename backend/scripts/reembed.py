"""Re-embed stored chunks with the configured embedding model (see app/services/rag/reembed.py).

    python -m scripts.reembed --dry-run          # how many chunks are stale
    python -m scripts.reembed                    # re-embed the stale ones
    python -m scripts.reembed --project <id>     # one project only
    python -m scripts.reembed --all              # re-embed everything (e.g. after changing the query/document prefix or chunking)
"""
import argparse

from bson import ObjectId

from app.core.config import get_settings
from app.db.mongo import create_client
from app.services.rag.embeddings import EmbeddingService
from app.services.rag.reembed import reembed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()
    settings = get_settings()
    db = create_client(settings)[settings.mongodb_database]
    embedder = EmbeddingService(settings.embedding_model, settings.embedding_dimension, settings.embedding_query_prefix)
    res = reembed(db, embedder, settings, project_id=ObjectId(a.project) if a.project else None, everything=a.all,
                  batch_size=a.batch_size, dry_run=a.dry_run, progress=lambda n: print(f"  re-embedded {n}"))
    print(res)


if __name__ == "__main__":
    main()
