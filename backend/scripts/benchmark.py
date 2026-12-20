"""Performance benchmark: latency, LLM calls, tool calls and sources for four kinds of question.

    python -m scripts.benchmark --mode live --base-url http://localhost:8000 --email you@example.com --password '...' [--runs 3]
    python -m scripts.benchmark --mode offline                      (development checkout; test doubles)

The four scenarios go through the real HTTP API (POST /api/research/query):
  document   a question answered from the uploaded sample documents      (mode=documents)
  web        a question that needs current web information               (mode=web)
  combined   documents and web together, fixed Phase 4 pipeline          (mode=both)
  agentic    the Phase 6 agent decides what to use                       (mode=auto)

Nothing here is a stored result. Numbers exist only if YOU run it, and they depend on your model, network and database.
`offline` measures the application's own overhead with instant test doubles (no network, no real model): it shows how much time
the code itself adds, NOT what a user will experience. Run `live` for real latency. Needs the project's sample documents, which
the script uploads to a throw-away project and deletes afterwards.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
SCENARIOS = [
    ("document", "documents", "What are the building blocks of agentic AI?"),
    ("web", "web", "What are the latest developments in retrieval augmented generation?"),
    ("combined", "both", "Compare what my documents say about RAG with recent news about it."),
    ("agentic", "auto", "Compare what my documents say about RAG with recent news, and check the claims."),
]


def _wait_ready(client, headers, project_id: str, timeout: float = 180.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        docs = client.get(f"/api/projects/{project_id}/documents", headers=headers).json()
        if docs and all(d["status"] in ("READY", "FAILED") for d in docs):
            if any(d["status"] == "FAILED" for d in docs):
                raise SystemExit("A sample document failed to process; check the backend log.")
            return
        time.sleep(1)
    raise SystemExit("Timed out waiting for the sample documents to be processed.")


def run(client, headers, runs: int) -> list[dict]:
    project = client.post("/api/projects", json={"title": "benchmark (temporary)", "description": ""}, headers=headers).json()
    pid = project["id"]
    try:
        for path in sorted(SAMPLE_DIR.glob("*.txt")):
            r = client.post(f"/api/projects/{pid}/documents/upload", files={"file": (path.name, path.read_bytes(), "text/plain")}, headers=headers)
            r.raise_for_status()
        _wait_ready(client, headers, pid)
        session = client.post(f"/api/projects/{pid}/sessions", json={"title": "benchmark"}, headers=headers).json()
        rows = []
        for name, mode, question in SCENARIOS:
            samples = []
            for _ in range(runs):
                t0 = time.perf_counter()
                resp = client.post("/api/research/query", json={"session_id": session["id"], "question": question, "mode": mode}, headers=headers)
                elapsed = (time.perf_counter() - t0) * 1000
                if resp.status_code != 200:
                    samples.append({"error": resp.status_code})
                    continue
                body = resp.json()
                meta = body.get("metadata") or {}
                samples.append({"latency_ms": elapsed, "llm_calls": meta.get("llm_calls"), "tool_calls": meta.get("tool_calls"),
                                "iterations": meta.get("iterations"), "sources": len(body["sources"])})
            ok = [s for s in samples if "error" not in s]
            rows.append({"scenario": name, "mode": mode, "runs": runs, "failed": len(samples) - len(ok),
                         "latency_ms_median": round(statistics.median(s["latency_ms"] for s in ok), 1) if ok else None,
                         "latency_ms_max": round(max(s["latency_ms"] for s in ok), 1) if ok else None,
                         **{k: (ok[-1].get(k) if ok else None) for k in ("llm_calls", "tool_calls", "iterations", "sources")}})
        return rows
    finally:
        client.delete(f"/api/projects/{pid}", headers=headers)


def _print(rows: list[dict], mode: str) -> None:
    print(f"\nBenchmark ({mode}) - measured on this run only\n")
    cols = ["scenario", "mode", "runs", "failed", "latency_ms_median", "latency_ms_max", "llm_calls", "tool_calls", "iterations", "sources"]
    print("  ".join(f"{c:>17}" for c in cols))
    for r in rows:
        print("  ".join(f"{str(r[c]):>17}" for c in cols))
    print("\nllm/tool/iteration/source columns show the LAST run of each scenario (they vary a little between runs).")
    if mode == "offline":
        print("OFFLINE: instant test doubles; these are application overhead numbers, not user-facing latency.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["live", "offline"], default="live")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--email")
    ap.add_argument("--password")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--json", type=Path, help="also write the rows to this file")
    args = ap.parse_args()

    if args.mode == "live":
        import httpx

        if not (args.email and args.password):
            ap.error("live mode needs --email and --password (an existing account)")
        client = httpx.Client(base_url=args.base_url, timeout=300)
        login = client.post("/api/auth/login", json={"email": args.email, "password": args.password})
        if login.status_code != 200:
            raise SystemExit(f"Login failed ({login.status_code}).")
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        rows = run(client, headers, args.runs)
    else:
        import mongomock
        from _pytest.monkeypatch import MonkeyPatch
        from fastapi.testclient import TestClient

        from app.core.config import Settings
        from app.main import create_app
        from tests.fakes import FakeEmbedder, FakeLLM
        from tests.vector_emulator import VectorEmulator
        from tests.web_fakes import make_web_service

        settings = Settings(mongodb_uri="mongodb://offline", mongodb_database="bench", jwt_secret="offline-" + "x" * 32, rate_limit_enabled=False)
        patch = MonkeyPatch()
        VectorEmulator().install(patch)
        web, _, _ = make_web_service(settings)
        app = create_app(settings, database=mongomock.MongoClient(tz_aware=True)["bench"], embedder=FakeEmbedder(), llm=FakeLLM(), web_service=web)
        with TestClient(app) as client:
            token = client.post("/api/auth/register", json={"name": "Bench", "email": "bench@example.com", "password": "benchmark-password"}).json()["access_token"]
            rows = run(client, {"Authorization": f"Bearer {token}"}, args.runs)
        patch.undo()
    _print(rows, args.mode)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
