# Final audit: change report

Scope: audit and improve the existing Phase 1–7 project; nothing rebuilt or removed. Everything below was verified in this environment unless it says otherwise.

## Defects found and fixed
| # | Finding | Fix | Test |
|---|---|---|---|
| 1 | `rag/context.py` used a nested same-quote f-string, valid only on Python 3.12+; the app crashed at import on Python 3.10 (found on the user's machine) | split into two statements; every Python file now compiles on 3.10 and the whole suite passes on 3.10 | full suite |
| 2 | Citations were validated for *existence* only. A sentence citing source [2] that [2] does not support was returned as-is | `guardrails/claims.py` claim-level check wired into `final_validator` (re-point, or mark unverified) | `tests/test_claims.py` (12) |
| 3 | Circular import `guardrails → agents → graph → guardrails` when the claim check needed the text helpers | shared helpers moved to `services/text_analysis.py`; `agents/evidence.py` re-exports them | import of the new module in isolation |
| 4 | `langgraph>=1.0,<2.0` allows 1.4, which removes `step_timeout` (used by both research graphs); a fresh install would break research runs. Installed 1.3.5 already warns | pinned `langgraph>=1.0,<1.4` | suite on 1.3.5 |
| 5 | Same document uploaded twice could fill the top-K with copies | near-duplicate removal over an over-fetched candidate pool | `tests/test_ranking.py` |

## Improvements
* Retrieval: query normalisation, candidate over-fetch, near-duplicate removal (on), optional BM25+RRF hybrid re-ranking (off), `RETRIEVAL_*` settings.
* UI: `[n]` citations are buttons that highlight the source and open a passage preview; document sources carry a short excerpt; evaluation page labels Recall@K.
* Evaluation: bundled baseline regenerated from the current code; before/after run (see README section 9).

## Evaluated and deliberately not done
* **Cross-encoder reranking**: no measurement supports it and it adds a second model; not implemented.
* **Atlas Search BM25 (true hybrid)**: needs a text index on Atlas that cannot be tested offline; not implemented.
* **Agent loop**: reviewed (validated actions, repeat-search prevention, URL allow-list from earlier results, hard limits); no defect found, left unchanged.
* **Auth/upload/SSRF**: reviewed JWT (algorithm pinned, `exp`/`sub` required), bcrypt, ownership, upload validation, SSRF guard; no new vulnerability found, existing tests kept.

## Not verified
Real Atlas Vector Search and the real embedding model; any real LLM (so the claim check's behaviour on real answers, and hybrid on real embeddings, are untested); Tavily/Serper; Docker image builds (no daemon here, only `docker compose config`); live evaluation.
