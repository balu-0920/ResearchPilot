# ResearchPilot

ResearchPilot is a research workspace. You organise a line of inquiry into **projects**, upload **documents** to a project, and ask questions in a conversation that is **answered from those documents, with citations**.

| Phase | Status | What it adds |
| --- | --- | --- |
| 1 | done | Auth, dashboard, projects, sessions, stored messages, Docker |
| 2 | done | Document RAG: upload, extraction, chunking, embeddings, MongoDB Atlas Vector Search, LLM answers with citations |
| 3 | done | LangChain: the same RAG, now orchestrated by a retriever, prompt templates, a chat model and a Runnable chain; session-scoped conversation memory |
| 4 | done | Web research: a search API, page reading, web `Document`s, and a Documents / Web / Both pipeline with typed citations |
| 5 | done | LangGraph: one workflow analyses the question, routes to documents / web / both on its own, evaluates the evidence, researches a little more if needed, answers, builds and validates citations, and returns a research trace |
| 6 | **this repo** | Controlled agentic research: a tool-using research agent inside LangGraph (document search, web search, page fetch, evidence comparison, claim verification) with hard limits, verified claims and a Research Activity trace |
| 7+ | planned | Reports, evaluation, more (see [Roadmap](#roadmap)) |

Phase 2 implemented RAG **by hand** on purpose, to show how it works. Phase 3 replaces the hand-written orchestration with LangChain (see [PHASE 3 — LANGCHAIN](#phase-3--langchain)) without removing any feature. Phase 4 adds web research ([PHASE 4 — WEB RESEARCH](#phase-4--web-research)). Phase 5 puts a LangGraph workflow on top ([PHASE 5 — LANGGRAPH](#phase-5--langgraph)) so the user no longer chooses a source: the workflow does. Phase 6 turns that workflow into a controlled agent ([PHASE 6 — AGENTIC RESEARCH](#phase-6--agentic-research)) that picks tools and does several research steps within strict limits. There is still no MCP, no Deep Agents, no long-term memory, no uncontrolled autonomy, and no vector database other than MongoDB.

## Contents

0. [PHASE 6 — AGENTIC RESEARCH](#phase-6--agentic-research)
0. [PHASE 5 — LANGGRAPH](#phase-5--langgraph)
0. [PHASE 4 — WEB RESEARCH](#phase-4--web-research)
0. [PHASE 3 — LANGCHAIN](#phase-3--langchain)
1. [Quick start](#1-quick-start)
2. [Tech stack and new dependencies](#2-tech-stack-and-new-dependencies)
3. [What is RAG?](#3-what-is-rag)
4. [Architecture](#4-architecture)
5. [The ingestion pipeline](#5-the-ingestion-pipeline)
6. [Chunking strategy](#6-chunking-strategy)
7. [Embedding model](#7-embedding-model)
8. [MongoDB Atlas Vector Search](#8-mongodb-atlas-vector-search)
9. [Retrieval, context and generation](#9-retrieval-context-and-generation)
10. [Citations](#10-citations)
11. [MongoDB collections](#11-mongodb-collections)
12. [API endpoints](#12-api-endpoints)
13. [Environment variables](#13-environment-variables)
14. [MongoDB Atlas setup](#14-mongodb-atlas-setup)
15. [Running the system](#15-running-the-system)
16. [Testing](#16-testing)
17. [Security](#17-security)
18. [Folder structure](#18-folder-structure)
19. [Known limitations](#19-known-limitations)
20. [Screenshots](#20-screenshots)
21. [Roadmap](#roadmap)

## PHASE 6 — AGENTIC RESEARCH

Phase 5 ran a fixed workflow (retrieve, evaluate, maybe retry, answer). Phase 6 makes the middle of that workflow an **agent loop**: the system plans the research, chooses a tool, runs it, looks at the result, and decides what to do next, several times if needed, until the evidence is enough or a limit is reached. It is *controlled* agentic AI: the model chooses among actions the code allows; it never gets a free hand.

### How the agent works

Code: `backend/app/services/agents/` (`tools/`, `state.py`, `nodes.py`, `policy.py`, `edges.py`, `graph.py`, `service.py`, `trace.py`, `prompts.py`, `evidence.py`, `config.py`). The Phase 5 answer generator, citation builder and final validator are reused unchanged.

```mermaid
flowchart TD
    START([START]) --> PL[plan]
    PL -->|needs clarification| CL[clarify] --> END1([END])
    PL -->|no source needed or available| AG[answer_generator]
    PL -->|sources to research| AGT[agent: choose next action]
    AGT -->|tool| EX[execute_tool]
    EX --> EV[evaluate evidence]
    EV --> AGT
    AGT -->|enough evidence or a limit| FZ[finalize]
    FZ --> AG
    AG --> CB[citation_builder] --> FV[final_validator]
    FV -->|invalid, one retry left| AG
    FV --> END2([END])
```

1. **Plan.** The planner returns a structured `ResearchPlan` (`goal`, `sub_questions`, `preferred_sources`, `verification_required`, ...). If the planning model fails, a keyword fallback is used. Availability (no ready documents, web search not configured) is enforced in code.
2. **Choose.** `policy.py` computes the *allowed* actions from the state and the limits, and a default next action: documents for questions about the user's files, web for current information, fetch promising pages after a search, compare when two or more sources exist, search again for a missing sub-question or when the evidence is insufficient, verify the key claims, then answer. The model (structured output `AgentAction`) may pick a different **allowed** action and write the query or choose which listed pages to fetch. Its choice is rejected if the action is not allowed, repeats a search, names a URL that no search returned, or tries to answer before any evidence exists; the default is used instead.
3. **Execute.** One tool per cycle, always through the tool registry.
4. **Observe and evaluate.** Results are merged into normalised evidence (de-duplicated by chunk id / URL). The evaluator rates the evidence GOOD / INSUFFICIENT / CONFLICTING (cheap rules first, a model assessment only when the evidence changed). INSUFFICIENT sends the agent back to search with a better query.
5. **Verify.** Key claims are extracted (by the model, or from the passages if it fails) and checked by the **Source Verification Tool**.
6. **Answer.** The answer prompt receives which claims are verified, unverified or conflicting, which research actually ran, and whether limits were hit. It must not present conflicting claims as settled fact or claim research that did not happen.
7. **Cite and validate** exactly as in Phase 5: sources come from retrieved metadata, `[n]` markers and unknown URLs are validated or scrubbed, document sources are re-checked in MongoDB against the project, and one regeneration is allowed.

Example run for "Compare my uploaded paper with the latest research": analyze → document search → evaluate (current information is missing) → web search → fetch pages → evaluate → compare sources → verify claims → answer → citations → validation. A question about only the uploaded document skips every web step.

### Tools (LangChain `StructuredTool`s)

| Tool | Purpose | Reuses |
| --- | --- | --- |
| `document_search` | Search the **current** project's documents. The project is bound by the server (and re-checked against the user), it is *not* an argument | Phase 3 `MongoVectorRetriever` |
| `web_search` | Titles, URLs, snippets, dates; counts against the web rate limit | Phase 4 `WebResearchService.search` |
| `web_fetch` | Read selected pages. Only URLs that a search of this run returned are accepted | Phase 4 fetcher + parser (SSRF-safe) |
| `evidence_compare` | Agreement, conflicts and missing evidence across sources | deterministic code |
| `source_verify` | `supported` / `unsupported` / `conflicting` per claim | deterministic code |

All tools validate their input (a Pydantic schema that **rejects unknown arguments**), return a structured `ToolOutput` (`ok`, `summary`, `data`, `error`), turn every failure into data instead of an exception, and have limits. `evidence_compare` and `source_verify` are deliberately not model calls: they compare the retrieved text (shared content words, numbers, negation/limitation cues) and quote it verbatim, so a model cannot invent a verification result or a conflict. A model-suggested evidence id never changes a verdict.

### Limits (all configurable)

`MAX_AGENT_ITERATIONS=8` decision cycles, `MAX_TOOL_CALLS=12`, `MAX_WEB_SEARCHES=4`, `MAX_WEB_FETCHES=5` pages, `MAX_LLM_RETRIES=1`, plus the existing `MAX_SEARCH_RESULTS`, `MAX_PAGES_TO_FETCH`, `MAX_CONTENT_PER_PAGE`, a per-step timeout and a hard LangGraph `recursion_limit`. When a limit is reached the agent stops researching, uses the evidence it has (search snippets stand in for pages it could not read), and adds a warning and a trace entry if the stop mattered.

### State, trace and storage

`AgentState` extends the Phase 5 state with `current_goal`, `sub_questions`, `next_action`, `tool_calls`, `web_candidates`, `evidence_items`, `comparison`, `claims`, `verified_claims`, `unverified_claims`, `conflicting_claims`, `iteration_count`, `tool_call_count` and the web counters. It is JSON-like, checkpointed per session (see Phase 5), and holds no reasoning. The **research trace** is numbered high-level actions with one plain sentence each (`{"step": 2, "action": "document_search", "summary": "Retrieved 5 relevant document chunks"}`); the sentences are written by the code from counts, never by the model. `research_runs` additionally records `agent_mode`, `iterations`, `tool_calls_count`, `verified_claims_count`, `unverified_claims_count`, `conflicting_claims_count` (and `sources_count`).

A run that failed after its research (for example the model call) leaves a checkpoint; `graph.invoke(None, config)` resumes from it without searching again (tested).

### API and UI

`POST /api/research/query` `{session_id, question}` → `{answer, sources[], research_trace[], metadata: {iterations, tool_calls, sources_used}, ...}`. No agent state, prompts or reasoning is returned. The UI shows the live stages that really run (adds *Comparing sources…* and *Verifying claims…*) and a **Research Activity** list with check marks under each answer. Citations keep the existing `[n]` system; the source list under the answer shows filename and page, or title and link, built from metadata.

`RESEARCH_ENGINE=workflow` switches `auto` mode back to the fixed Phase 5 graph (default `agent`). Explicit `documents` / `web` / `both` modes still run the Phase 4 pipeline.

### Failure handling

| Failure | Behaviour |
| --- | --- |
| Web search fails or is rate limited | Continue with documents; a warning says so |
| Document search fails or finds nothing | Continue with the web (a "web" question with no documents is unaffected) |
| A page can't be fetched | The search snippet is used; the run goes on |
| Both sources fail | Safe `502` / `503` / `429`, no invented answer |
| Model returns malformed or disallowed output | The default action is used |
| Planner / evaluator / claim model fails | Keyword plan, assume GOOD, claims from the passages |
| Answer model fails | One retry, then a safe `502` |
| Wrong project / session / user | `404`, no tool runs, nothing is recorded |
| Limits (iterations, tools, searches, fetches) | Stop researching, answer from the evidence, warn |
| Step too slow / too many graph steps | Safe `502` |

### Security

The project id comes from the verified session and is bound into the tools; the model cannot name a project, and a tool re-checks that the user owns it. `web_fetch` cannot reach a URL a search did not return, and the fetcher still blocks private networks. Prompts, API keys and reasoning are never returned or stored. Web and document text is treated as untrusted data in every prompt.

### Example questions to try

- "What does my uploaded document say about X?" (documents only)
- "What are the latest developments in X?" (web: search, read pages, compare, verify)
- "Compare my uploaded paper with the latest research on X." (both, several tool calls)
- Ask a follow-up ("What are its limitations?") in the same session; it uses only that session's recent messages.

### Limits of the approach

- Comparison and verification are lexical heuristics: they find overlapping wording with opposite polarity ("improves" vs "does not improve") and numbers that don't match. They miss paraphrases and can mistake an unrelated negation for a conflict. They never invent anything, but they are not semantic understanding.
- Documents and web are researched one after the other (the agent loop takes one action per cycle), unlike the parallel Phase 5 fan-out; use `RESEARCH_ENGINE=workflow` if latency matters more than adaptivity.
- Routing, planning and claim extraction quality depend on the model; the tests script them. A real model was not run.
- A cooperative-looking model can still waste iterations (bounded by the limits) but cannot exceed them.

## PHASE 5 — LANGGRAPH

Phase 4 made the user choose *Documents*, *Web* or *Both*. Phase 5 removes that choice. A LangGraph workflow reads the question (and this session's recent messages), decides which sources are needed, retrieves, checks whether the evidence is good enough, does a bounded amount of extra research if not, answers, and verifies the citations. The UI shows **Research mode: Automatic**.

### 1. Why LangGraph

The Phase 3/4 pipelines are straight lines: retrieve, build context, generate. A research workflow is not a line. It *branches* (documents, web, both or neither), *runs branches in parallel*, *loops* (insufficient evidence → search again, but at most N times), *recovers* (one source failed, the other is fine) and has to *keep state* between steps. Writing that by hand means a tangle of `if`/`while` code with no guarantee that every path ends. LangGraph makes the workflow an explicit graph: named steps, a typed shared state, conditional edges that decide the next step, and a built-in step limit and checkpointing.

### 2. Graph architecture

All code is in `backend/app/services/graph/` and is independent of the HTTP routes (`state.py`, `nodes.py`, `edges.py`, `graph.py`, `config.py`, `utils.py`, plus `prompts.py`, `checkpoint.py`, `service.py`). The routes only call `run_research_graph(...)`.

```mermaid
flowchart TD
    START([START]) --> QA[query_analysis]
    QA -->|documents only| DR[document_retrieval]
    QA -->|web only| WR[web_research]
    QA -->|both: run in parallel| DR
    QA -->|both: run in parallel| WR
    QA -->|needs clarification| CL[clarify]
    QA -->|no source needed| AG[answer_generator]
    CL --> END1([END])
    DR --> CC[context_combiner]
    WR --> CC
    CC --> EE[evidence_evaluator]
    EE -->|INSUFFICIENT and rounds left| AR[additional_research]
    EE -->|GOOD / CONFLICTING / limit reached| AG
    AR -->|documents| DR
    AR -->|web| WR
    AR -->|nothing new to try| AG
    AG -->|all sources failed| END2([END: error])
    AG --> CB[citation_builder]
    CB --> FV[final_validator]
    FV -->|invalid, one retry left| AG
    FV -->|valid / retries used| END3([END])
```

### 3. State

`ResearchState` (a `TypedDict` in `state.py`) holds the question, `project_id`, `session_id`, `conversation_history`, `research_plan`, `use_documents` / `use_web`, `document_results`, `web_results`, `combined_context`, `evidence_quality`, `retry_count`, `answer`, `sources` and `errors`, plus the bookkeeping the loops need (`search_log`, `llm_attempts`, `trace`, `warnings`, `status`, `failure`). It is plain JSON-like data, so it can be checkpointed. Fields written by parallel branches use *reducers* (evidence is merged and de-duplicated by chunk id / URL; errors, trace entries and warnings are appended). Database handles, the model and callbacks are **not** in the state; they live in the closures that `build_nodes` creates for each request.

### 4. Nodes

These are graph steps, not agents: each is a plain function that reads the state and returns a partial update.

| Node | What it does | Reuses |
| --- | --- | --- |
| `query_analysis` | Chooses *sources* (never runs a tool): a structured `QueryPlan` from the model (documents? web? time-sensitive? needs clarification? standalone question) with a keyword fallback if the model fails. Facts such as "this project has no ready documents" and "web search isn't configured" are enforced in code | LangChain structured output |
| `document_retrieval` | Atlas Vector Search for this project | Phase 3 `MongoVectorRetriever` |
| `web_research` | Search, fetch, extract; every search is rate limited | Phase 4 `WebSearchRetriever` |
| `context_combiner` | Merges document and web evidence into one list | Phase 4 `combine_context` |
| `evidence_evaluator` | Returns `GOOD`, `INSUFFICIENT` or `CONFLICTING` | LangChain structured output |
| `additional_research` | Picks the next round's sources and query | none |
| `answer_generator` | Writes the answer from numbered sources | Phase 3 `build_generator` + the existing LLM |
| `citation_builder` | Turns the model's `[n]` / `source_ids` into sources built from *retrieved metadata* | Phase 3 `resolve_citations` |
| `final_validator` | Re-checks every source; may ask for one regeneration | none |

### 5. Edges

`edges.py` holds the routing functions. Normal edges: `document_retrieval → context_combiner`, `web_research → context_combiner`, `context_combiner → evidence_evaluator`, `citation_builder → final_validator`. Everything else is a conditional edge (below).

### 6. Conditional routing

`route_after_analysis` returns a **list** when both sources are needed, and LangGraph then runs `document_retrieval` and `web_research` in the same step, in parallel (the web search never waits for the documents; a test proves it with a barrier that only parallel branches can pass). Examples:

| Question | Route |
| --- | --- |
| "What does my uploaded document say about RAG?" | documents only; no web search is made |
| "What are the latest developments in RAG?" | web research |
| "Compare my uploaded paper with the latest research." | both, in parallel |
| "Thanks!" | neither: a short direct reply, no sources |
| "and that?" with nothing to refer to | a clarifying question |

If a wanted source is unavailable (no ready documents, web search not configured) the answer says so rather than inventing something.

### 7. Loops

There are exactly two loops, both bounded:

- **Research loop:** `evidence_evaluator → additional_research → retrieval → … → evidence_evaluator`. It runs at most `MAX_RESEARCH_ITERATIONS` (default 2) extra rounds. A (source, query) pair that already ran is never repeated, and a time-sensitive web query gets the current year appended.
- **Generation loop:** `final_validator → answer_generator`. The answer node retries a failed model call and the validator can ask for a regeneration, but total generations never exceed `1 + MAX_LLM_RETRIES` (default 1 retry).

Two more guards cannot be bypassed by a routing bug: a hard `recursion_limit` computed from those two limits, and a per-step timeout (`RESEARCH_STEP_TIMEOUT_SECONDS`, default 90).

### 8. Evidence evaluation

Cheap deterministic checks come first (nothing retrieved → `INSUFFICIENT`; a time-sensitive question with only old uploads and no web search yet → `INSUFFICIENT`, needs web). Otherwise the model sees a short digest of the evidence and returns `GOOD`, `INSUFFICIENT` (with where to look and a better query) or `CONFLICTING`. If that call fails, the workflow assumes `GOOD` and answers. `CONFLICTING` does not trigger more research; the answer prompt is told to explain the disagreement. When the round limit is hit with evidence still thin, the answer carries a warning that it may be incomplete.

### 9. Checkpointing

The graph is compiled with LangGraph's `InMemorySaver`, keyed by `thread_id = session_id`, so one session's progress is never mixed with another's. To keep it simple and safe: each run starts from a **complete fresh state** after the session's old checkpoints are deleted, so nothing from an earlier question can leak in; only the most recent `RESEARCH_CHECKPOINT_MAX_SESSIONS` (200) sessions are kept. A failed run leaves its partial progress in the checkpoint (for example, retrieved evidence when only the model failed). The checkpoint store is **process-local**; the durable record of every run is the `research_runs` collection.

### 10. Error handling

A step that fails records a user-safe error and the graph carries on with what is left:

| Failure | Behaviour |
| --- | --- |
| Web search / page extraction fails | Answer from documents with a warning (a single unreadable page just becomes a snippet) |
| Vector search / MongoDB fails | Answer from the web with a warning |
| Both fail | `502` / `503` / `429` with a safe message, no invented answer |
| Empty retrievals | Fixed "couldn't find enough information" answer without calling the model |
| Conflicting evidence | Answered, with the conflict called out |
| Model failure | Retried within the limit, then a safe `502` |
| Model missing | `503` before anything is searched |
| Analyzer or evaluator model failure | Keyword routing / assume `GOOD` |
| Invalid project/session, other user's session | `404`, nothing runs or is recorded |
| Web rate limit | That branch is skipped with a warning; `429` only if nothing else can answer |
| Step too slow, too many steps, max iterations | Safe `502`, or an answer with a warning for the iteration cap |

### 11. Research trace

The response contains `research_trace: [{step, status, detail?}]`, for example `query_analysis · documents + web`, `document_retrieval · 5 passages`, `web_research · 3 pages`, `evidence_evaluation · GOOD`. It holds step names, statuses and counts only. The analyzer's free-text reason is never returned or stored, so no model reasoning is exposed. The UI shows it under the answer ("Research steps") and, while running, shows only the stages that really happen: *Understanding your question…, Searching your documents…, Searching the web…, Reading sources…, Combining sources…, Checking evidence…, Generating answer…, Verifying sources…* (a stage that finishes in a few milliseconds may be replaced before the browser paints it).

### 12. LangChain vs LangGraph

LangChain provides the *parts*: retriever, prompts, chat model, structured output, the answer chain. LangGraph provides the *control flow* between those parts: which step runs next, which run in parallel, when to loop and when to stop, and what state carries over. The nodes call LangChain; the graph decides when. Phases 2–4 code was reused unchanged.

### Security and data

The route authenticates (JWT) and `get_owned_session` verifies the session belongs to the user; the graph receives the `project_id` from that session. The model never chooses a project and the question can't change it (a test tries). The final validator re-checks in MongoDB that every cited document belongs to that project. History is only this session's last `MAX_HISTORY_MESSAGES`. `research_runs` stores `{project_id, session_id, question, status, started_at, completed_at, sources_count, created_at}` plus source metadata, the final answer, errors and the trace; no chain-of-thought.

### API

`POST /api/research/query` takes `{session_id, question}` (mode now defaults to `auto`) and returns `{answer, sources[], research_trace[{step,status}], mode, warnings, ...}`. Explicit `mode: "documents" | "web" | "both"` still runs the fixed Phase 4 pipeline (kept for API clients). `POST /sessions/{id}/messages` and `/messages/stream` accept `mode: "auto"`, which the UI always sends; their default stays `documents` for older clients.

## PHASE 4 — WEB RESEARCH

### Why web research was added
Uploaded documents are private and fixed in time. Many research questions are about what is true or new *now*. Phase 4 lets a question be answered from the web, from the user's documents, or from both, and shows which source came from where. Everything from Phases 1–3 still works, and Documents mode is exactly the Phase 3 pipeline.

### Search provider
`WEB_SEARCH_PROVIDER` selects `tavily` (the default recommendation) or `serper`; `WEB_SEARCH_API_KEY` is read only from the environment. Both are thin `httpx` calls in `services/web/search.py` that return the same normalised `WebResult(title, url, snippet, source, published_date, content)`; any missing field is handled (the title falls back to the domain, the date to `null`). Adding a provider means one small class. Without a provider, the app starts normally, Documents mode works, Web mode returns a clear `503`, and Both mode answers from documents with a notice.

### Web search architecture
```mermaid
flowchart TD
  U[User question + mode] --> API["Research API (auth, session ownership, rate limit)"]
  API --> M{mode}
  M -->|documents| D["Phase 3 document RAG<br/>MongoDB Vector Search"]
  M -->|web| W
  M -->|both| D
  M -->|both| W
  subgraph W["Web research (services/web)"]
    direction TB
    S["search provider<br/>one call per request"] --> N["normalise, drop duplicate URLs<br/>and empty results"]
    N --> F["fetch top pages (parallel,<br/>public addresses only)"]
    F --> P["extract readable text,<br/>truncate, drop duplicate content"]
    P --> WD["LangChain Documents<br/>source_type = web"]
  end
  D --> C["Context combiner<br/>DOCUMENT SOURCES / WEB SOURCES"]
  WD --> C
  C --> L["LangChain prompt + chat model<br/>structured {answer, source_ids}"]
  L --> V["Validate citations against what was retrieved"]
  V --> R["Answer + typed sources"]
```
`WebResearchService` (`service.py`) is independent of FastAPI: `search(query)` then `read(results)`; `WebSearchRetriever` wraps them as a LangChain `BaseRetriever`. `research/pipeline.py` composes the web and combined chains from the same Runnable building blocks as Phase 3 (query rewrite, generator with structured output and text fallback, citation validation). The mode is the user's explicit choice; there is no router. Each piece is a plain, stateless function, which is what a later orchestration layer can call.

### Web page extraction
Search results are third-party data, so every page URL is checked before download (`fetch.py`): only `http`/`https` on ports 80/443, only public IP addresses (localhost, private ranges, link-local/cloud-metadata addresses and IPv6 equivalents are refused), redirects are followed by hand and **re-checked at every hop**, and each download has a timeout and a size cap; PDFs and other non-HTML types are skipped. `parser.py` (BeautifulSoup) removes scripts, navigation, headers/footers, cookie banners, sidebars and forms, prefers `<article>`/`<main>`, keeps paragraph-like blocks, drops one- and two-word fragments and repeated paragraphs, reads the title and publication date from page metadata, and cuts text at a sentence boundary at `MAX_CONTENT_PER_PAGE`. Limits: `MAX_SEARCH_RESULTS` (5), `MAX_PAGES_TO_FETCH` (3), `MAX_CONTENT_PER_PAGE`; duplicate URLs (ignoring tracking parameters and fragments) and duplicate page content are removed. Results beyond the page limit, and pages that can't be read, are used as search snippets if the provider gave a useful one.

### LangChain web Documents
```python
Document(page_content="…page text (or snippet)…",
         metadata={"source_type": "web", "title": "…", "url": "…", "domain": "…",
                   "published_date": "…" | None, "retrieved_at": "…", "content_kind": "page" | "snippet", "snippet": "…"})
```
Web content is temporary: it is never written to the document collections. The model is told when a source is "snippet only" and not to treat snippets as full evidence.

### Documents vs Web vs Both
| Mode | What runs | Notes |
| --- | --- | --- |
| Documents | The Phase 3 chain (MongoDB Vector Search → LangChain → LLM) | No web call, no search quota used |
| Web | Query rewrite → search → read pages → web prompt → LLM | Document search is not run |
| Both | Documents, then web, then the **context combiner** (`research/context_combiner.py`), then one combined prompt | If web search fails or isn't configured, the answer uses documents only and says so |

The combiner builds one numbered context with `DOCUMENT SOURCES:` and `WEB SOURCES:` sections, so the model always knows where text came from; page text cannot forge a `[Source n]` block. The web prompt and the combined prompt are in `research/prompts.py`; the document prompt in `rag/prompts.py` is untouched. The UI shows real progress from the server, per mode: Documents: *Searching your documents…* → *Generating answer…*; Web: *Searching the web…* → *Reading sources…* → *Generating answer…*; Both: documents, web, reading, *Combining sources…*, generating. These come from the streaming endpoint, so each label appears when that stage actually starts.

### Citation handling
Citations are built only from retrieved data: document sources from MongoDB chunk metadata (`filename`, `page`, `score`), web sources from the search result and fetched page (`title`, `url`, `domain`, `published_date`, `retrieved_at`, a short `snippet`). The model sees only numbers; `[n]` markers and `source_ids` that don't match a retrieved source are removed, and **any URL the model writes that was not in its context is replaced with "(link removed)"**. Sources carry `type: "document" | "web"`; the UI groups them under DOCUMENTS and WEB, web entries show title, domain, date, a short description and an **Open source** link (`target="_blank"`, `rel="noopener noreferrer"`, `http(s)` only). Only this metadata is stored with a saved answer; page text is not. Old messages without a `type` are treated as documents.

### Error handling
A failing **page** never fails the request: it is skipped (snippet used if available) and the response carries a warning such as "1 web page couldn't be read". Handled: missing API key / unconfigured provider, search provider unavailable / timeout / rejected key / rate limit (safe messages, `502`), no results (a clear "couldn't find relevant web sources" answer without calling the model), invalid or private URLs, blocked sites (403/429), 404, non-HTML content, empty pages, oversized pages, and our own limit (`429` with `Retry-After`). Provider response bodies, keys and stack traces are never returned or logged. The rate limit is a simple in-memory per-user window (`WEB_RATE_LIMIT_PER_MINUTE`) applied only to requests that use the web; each request makes exactly one search call and fetches at most `MAX_PAGES_TO_FETCH` pages, so nothing loops.

### Source prioritization
Prioritization is done by instruction and light filtering, not by a ranking model. The prompts tell the model to prefer the user's documents when the question refers to them, to prefer primary/official and recent sources for time-sensitive questions without blindly trusting the newest, to say when sources conflict or are uncertain, and to label which kind of source supports each claim. Before that, results with a useful snippet are ordered first, duplicates and empty results are dropped, and publication dates and domains are preserved and shown to the model. How well a given model follows these instructions is not tested here.

### Phase 5 roadmap (now built: see PHASE 5)
Phase 5 is meant to add LangGraph: planning a research question, choosing between documents and web automatically, verifying sources, retrying failed steps and keeping workflow state. Phase 4 prepares for it without implementing any of it: `WebResearchService.search/read`, `answer_research`, the retrievers, `combine_context` and `resolve_citations` are stateless functions with explicit inputs and outputs that can become graph nodes or tools. Nothing here chooses the mode, plans, or loops.

## PHASE 3 — LANGCHAIN

### Why LangChain
Phase 2 wrote the RAG loop by hand so the mechanics were visible. Once there is more than one prompt, conversation history, a choice of providers and structured output, the hand-written glue (string prompts, one-off HTTP clients, manual call ordering) becomes the part that is hard to change. LangChain gives these pieces standard interfaces, so a prompt, a retriever or a model can be swapped or tested on its own. LangChain is used only where it earns that: it is **not** the vector database, **not** the web framework, and nothing here uses LangGraph or agents.

### What Phase 2 did manually
A function embedded the question and called `$vectorSearch`; another built a context string; a prompt was a Python string; an `httpx` client per provider posted the request and parsed the reply; and a function called these in order. Citations were validated by hand.

### What LangChain now handles
| Concern | LangChain piece | Where |
| --- | --- | --- |
| Documents | `Document(page_content, metadata)` | `services/rag/retriever.py` |
| Retrieval | `BaseRetriever` subclass over the **existing** Atlas Vector Search | `services/rag/retriever.py` |
| Prompts | `ChatPromptTemplate`, `MessagesPlaceholder` | `services/rag/prompts.py` |
| Model | `ChatAnthropic` / `ChatOpenAI` behind `BaseChatModel` | `services/llm/model.py` |
| Orchestration | Runnable composition (`RunnablePassthrough.assign`, `RunnableBranch`, `RunnableLambda`, `.with_fallbacks`) | `services/rag/pipeline.py` |
| Structured output | `model.with_structured_output(RagAnswer)` → `{answer, source_ids}` | `services/llm/model.py`, `pipeline.py` |
| Parsing | `StrOutputParser` (query rewrite, plain-text fallback) | `pipeline.py` |
| History | `HumanMessage` / `AIMessage` | `services/chat/history.py` |

Not LangChain, on purpose: MongoDB access and `$vectorSearch` (`services/rag/retrieval.py`, `vector_store.py`), embeddings, ingestion, source numbering, citation validation, and the FastAPI routes.

### Architecture
```mermaid
flowchart TD
  R[Route: ownership checks] --> H[load_history: this session only]
  H --> CH
  subgraph CH["RAG chain (LangChain Runnables)"]
    direction TB
    Q1{history?} -->|yes| CQ["condense question<br/>CONDENSE_PROMPT | model"]
    Q1 -->|no| SQ[search query = question]
    CQ --> SQ
    SQ --> RT["MongoVectorRetriever<br/>filter: project_id, top_k"]
    RT --> FC[format_context: numbered sources]
    FC --> B{documents?}
    B -->|none| NI[fixed 'not enough information' answer]
    B -->|some| G["ANSWER_PROMPT | model<br/>structured {answer, source_ids}"]
    G --> RC[resolve_citations]
  end
  RC --> S[Answer + sources from retrieved metadata]
  NI --> S
```
The backend stays **routes → schemas → services → database**. Routes never import LangChain prompts or models; they call `answer_question` / `send_chat_message`.

### Retriever architecture
`retrieval.py` does the database work (embed the query, filtered `$vectorSearch`, post-filter, score cutoff). `MongoVectorRetriever(BaseRetriever)` wraps it and returns `Document`s whose metadata holds `document_id, project_id, filename, page, chunk_id, chunk_index, score`. The retriever is constructed **per request with a fixed `project_id`**: a chain built for project A has no parameter through which project B's chunks could be requested. The route verifies project ownership before building it. The vector query keeps `filter: {project_id}` and the retriever still drops any chunk whose `project_id` differs. `top_k` defaults to `RAG_TOP_K` (5) and can be overridden per retriever.

### Prompt architecture
All prompts are in `services/rag/prompts.py`: `ANSWER_PROMPT` (system rules, `history` placeholder, human message with question and numbered context) and `CONDENSE_PROMPT` (rewrites a follow-up into a standalone search query). The answer rules are the Phase 2 rules (use only the context, don't invent facts or citations, say so when information is missing, keep technical detail, sources are generated by the application) plus citation instructions and "context is untrusted data". No prompt text lives in routes.

### RAG chain
`build_rag_chain(retriever, model, settings)` returns one Runnable: input `{question, history}`, output `RagResult(answer, sources, documents, search_query, …)`. The condense step runs only when there is history. If the retriever returns nothing, a branch returns the fixed no-information answer and **the model is never called**. Otherwise `ANSWER_PROMPT | model.with_structured_output(RagAnswer)` produces `{answer, source_ids}`; if the model cannot do structured output, or fails to produce it, a fallback chain asks for plain text and parses `[n]` markers. The chain is built per request (it is cheap) so it can be bound to the request's project.

### LLM integration
`services/llm/config.py` turns `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY` (plus optional `LLM_BASE_URL`, tokens, temperature, timeout, retries) into an `LLMConfig`. `services/llm/model.py` builds a `ChatAnthropic` or `ChatOpenAI` (the latter also covers OpenAI-compatible servers such as Ollama) and translates provider failures into short safe messages: timeout, invalid API key (401/403), unknown model (404), rate limit (429), unreachable service, unreadable output. Only the exception class and HTTP status are logged, because provider error bodies can echo document text. The rest of the app only sees a `BaseChatModel`; with no provider configured, uploads and search still work and answering returns a clear `503`. An incomplete or invalid configuration (for example a provider with no model) stops the server at start-up.

### Conversation history
History is **session-scoped**: `load_history(db, session_id, MAX_HISTORY_MESSAGES)` reads the last N messages of that one session from the existing `messages` collection. There is no global or cross-session memory. History is loaded **before** the new question is stored. It is used twice: to rewrite a follow-up into a standalone search query ("How is it different from fine-tuning?" → "How is retrieval augmented generation different from fine-tuning?") so retrieval finds the right chunks, and as context for the answer prompt. The prompt tells the model that facts must still come from the retrieved context, not earlier answers. `/rag/query` accepts an optional `session_id` for the same behaviour without storing anything.

### Citation handling
The model sees only numbers (`[Source 1]`, `[Source 2]`). It returns `source_ids` and may write `[n]` in the text. The backend maps numbers to the retrieved chunks, **drops any number that was not retrieved** (also from the text), and builds the final `sources` only from retrieved MongoDB metadata: `document_id`, `filename`, `page`, `chunk_id`, `score`. The model cannot introduce a filename or page. An answer that cites nothing valid is shown without sources. The UI shows `[1] research.pdf — Page 4 · relevance 87%`; the percentage is the Atlas similarity score (1 + cosine) / 2, a ranking signal and not a probability of being correct.

### Phase 2 vs Phase 3
| | Phase 2 (manual) | Phase 3 (LangChain) |
| --- | --- | --- |
| Retrieval | `retrieve()` function returning dataclasses | `MongoVectorRetriever(BaseRetriever)` returning `Document`s (same `$vectorSearch`) |
| Prompt | Python strings joined by hand | `ChatPromptTemplate` with `MessagesPlaceholder` in `prompts.py` |
| LLM call | Own `httpx` client per provider, hand-parsed JSON | `ChatAnthropic` / `ChatOpenAI` behind `BaseChatModel` |
| Output | Free text, `[n]` parsed with a regex | Structured `{answer, source_ids}`, text fallback |
| Orchestration | One function calling steps in order | One Runnable chain with a branch for "no documents" and a conditional rewrite step |
| Follow-ups | Each question stood alone | Session history + query rewrite |
| Unchanged | MongoDB, Atlas Vector Search, ingestion, embeddings, project filter, API, UI | |

## 1. Quick start

```bash
cp .env.example .env
# edit .env: set JWT_SECRET (openssl rand -hex 32). To get answers, also set LLM_PROVIDER, LLM_API_KEY, LLM_MODEL. For web research, also set WEB_SEARCH_PROVIDER and WEB_SEARCH_API_KEY (Tavily or Serper).
docker compose up --build
```

- App: http://localhost:3000, API docs: http://localhost:8000/docs
- The first start downloads the embedding model (about 130 MB) into a Docker volume; later starts reuse it.
- Without an LLM configured, uploading and retrieval still work. Questions about your documents return a clear "AI assistant isn't configured" message and the question is still saved.

## 2. Tech stack and new dependencies

| Layer | Choice |
| --- | --- |
| Frontend | Next.js 15 (App Router), React 19, TypeScript, Tailwind CSS 4, Radix UI, Lucide, Sonner |
| Backend | Python 3.12, FastAPI, Pydantic v2, PyMongo |
| Database + vector store | MongoDB (Atlas, or the `mongodb-atlas-local` image for development) |
| Embeddings | `sentence-transformers` with `BAAI/bge-small-en-v1.5` (384 dimensions) |
| Documents | PyMuPDF (PDF), python-docx (DOCX), plain UTF-8 (TXT) |
| LLM orchestration | LangChain: `langchain-core` plus `langchain-anthropic` and `langchain-openai` (no `langchain` meta-package, no LangGraph) |
| LLM | Anthropic, or any OpenAI-compatible API, as a LangChain chat model |
| Web search | Tavily or Serper through `httpx` (configurable); pages read with `httpx` + `beautifulsoup4` |

**Dependencies added in Phase 2** (backend only; the frontend gained none):
`pymupdf`, `python-docx`, `python-multipart` (file uploads), `httpx` (LLM calls), `sentence-transformers` (which brings in PyTorch). Test-only: none beyond Phase 1 (`pytest`, `mongomock`).

**Dependencies added in Phase 3** (backend only): `langchain-core`, `langchain-anthropic`, `langchain-openai` (these pull in the `anthropic` / `openai` SDKs). `httpx` is still used in tests. Nothing was added to the frontend.

**Dependencies added in Phase 6:** none (it uses the `langchain-core` tools and `langgraph` already installed).

**Dependencies added in Phase 5** (backend only): `langgraph` (>=1.0,<2.0; installs `langgraph-checkpoint` and friends). Nothing was added to the frontend.

**Dependencies added in Phase 4** (backend only): `beautifulsoup4` (HTML to text). Search and page downloads use `httpx`, which was already installed. Nothing was added to the frontend.

## 3. What is RAG?

A language model only knows what it saw in training, and it cannot see your private documents. **Retrieval-Augmented Generation** fixes that in two steps: first *retrieve* the passages of your documents that are relevant to the question, then ask the model to *generate* an answer using only those passages. Because the answer is grounded in retrieved text, it can cite where each statement came from, and updating a document changes future answers without retraining anything.

## 4. Architecture

```mermaid
flowchart LR
  subgraph Ingestion["Ingestion (background task after upload)"]
    U[Upload PDF / DOCX / TXT] --> V[Validate type, size, content]
    V --> X[Extract text + page numbers]
    X --> C[Clean text]
    C --> K[Chunk]
    K --> E[Embed with bge-small]
    E --> S[(MongoDB<br/>document_chunks)]
  end
  subgraph Query["Query (every chat message)"]
    Q[Question] --> QE[Embed question]
    QE --> VS["$vectorSearch<br/>filter: project_id"]
    S --> VS
    VS --> T[Top-k chunks]
    T --> CB[Build numbered context]
    CB --> L[LLM]
    L --> R[Validate citations against retrieved chunks]
    R --> A[Answer + sources, stored in messages]
  end
```

Backend layering is unchanged from Phase 1: **routes → schemas → services → database**. The RAG code lives in `backend/app/services/rag/`, one module per pipeline stage, so each can be read, tested and replaced on its own.

## 5. The ingestion pipeline

`POST /api/projects/{id}/documents/upload` validates the file and creates a `documents` record (`UPLOADED`), then returns immediately. A background task runs the rest:

| Step | Module | Notes |
| --- | --- | --- |
| Validate | `document_loader.py` | Allowed extensions (`pdf`, `docx`, `txt`), size limit, and the file's actual content (PDF header, DOCX zip structure, no binary bytes in TXT). Filenames are sanitised. The file is never written to disk. |
| Extract | `document_loader.py` | PDF: text per page with page numbers. DOCX: paragraphs and tables (no pages). TXT: UTF-8 (BOM tolerated). Password-protected, corrupt, over-long (`MAX_PDF_PAGES`) and text-less files fail safely. |
| Clean | `text_cleaner.py` | Removes invisible/control characters, expands ligatures (ﬁ → fi), re-joins words hyphenated across lines, drops bare page numbers, turns PDF hard line-wraps into spaces, keeps paragraph breaks and list items. |
| Chunk | `chunker.py` | See below. |
| Embed | `embeddings.py` | 384-d, L2-normalised vectors. |
| Store | `vector_store.py` | Chunks are inserted with their `project_id`; the document becomes `READY` with a `chunk_count`. |

Statuses: `UPLOADED` → `PROCESSING` → `READY` or `FAILED`. A failure stores a short, safe message (never a stack trace) and removes any partial chunks. A document stuck in `UPLOADED`/`PROCESSING` for 15 minutes (for example after a server restart) is shown as `FAILED` ("Processing was interrupted"). If you delete a document while it is still processing, nothing is left behind.

## 6. Chunking strategy

`CHUNK_SIZE=800` and `CHUNK_OVERLAP=150` are measured in **characters**, not tokens: 800 characters is roughly 200 tokens of English, comfortably inside bge-small's 512-token input. (Counting characters avoids loading a tokenizer in the chunker; both values are configurable.)

The chunker prefers natural boundaries, in this order: **paragraph, then sentence, then word, then character**. A chunk is filled with whole sentences until the next one would not fit. The next chunk then starts with the trailing sentence(s) of the previous one (up to the overlap budget), so a sentence that straddles a boundary is not lost. If the last sentence is longer than the overlap budget, a word-aligned tail of it is carried instead. Chunks never span pages, so a chunk's page number is exact. Each chunk records `chunk_index`, text, filename and page.

## 7. Embedding model

`BAAI/bge-small-en-v1.5` through `sentence-transformers`: 384 dimensions, English. `EmbeddingService` is created **once at application start-up** and shared by every request (the model is never reloaded per query). Vectors are normalised, so cosine similarity equals the dot product. bge models work best when *queries* get an instruction prefix and *passages* do not; `embed_query` adds it (`EMBEDDING_QUERY_PREFIX`), `embed_documents` does not. If the model cannot be loaded at start-up the app still runs and retries on first use; uploads then fail with a clear message instead of crashing.

## 8. MongoDB Atlas Vector Search

At start-up the backend creates this search index on `document_chunks` if it does not already exist:

```json
{
  "name": "chunk_embedding_index",
  "type": "vectorSearch",
  "definition": {
    "fields": [
      { "type": "vector", "path": "embedding", "numDimensions": 384, "similarity": "cosine" },
      { "type": "filter", "path": "project_id" }
    ]
  }
}
```

`project_id` is declared as a **filter field**, which is what lets the search be restricted to the current project. A new index takes about a minute to become queryable; until then queries return nothing. If your MongoDB does not support Atlas Search (a plain `mongo` image), the app logs a warning and keeps working, and RAG queries report that search is unavailable.

The query is a single aggregation stage:

```python
{"$vectorSearch": {
    "index": "chunk_embedding_index", "path": "embedding", "queryVector": <384 floats>,
    "numCandidates": max(top_k * 20, 100), "limit": top_k,
    "filter": {"project_id": <current project>},
}}
```

Scores are Atlas' normalised cosine, `(1 + cosine) / 2`, so they are in `[0, 1]`. `MIN_SIMILARITY` (default `0` = off) can drop weak matches.

## 9. Retrieval, context and generation

Phase 2 did these steps with plain functions; in Phase 3 the same steps are LangChain components. The full description is in [PHASE 3 — LANGCHAIN](#phase-3--langchain). In short: `MongoVectorRetriever` (filtered `$vectorSearch` → `Document`s) → `format_context` (numbered sources) → `ANSWER_PROMPT | chat model` (structured `{answer, source_ids}`) → `resolve_citations`. If **nothing relevant is retrieved**, no LLM call is made and the answer is: *"I couldn't find enough relevant information in your uploaded documents to answer this question."*

## 10. Citations

The model only ever sees *numbers* (`Source 1`, `Source 2`, …). The backend keeps the mapping from number to the real document, chunk, filename and page. After generation, `resolve_citations` (also given the `source_ids` the model returned through structured output):

- keeps `[n]` markers (and `source_ids`) that point at a source that was actually retrieved,
- **removes** markers that point at anything else, so the model cannot invent a source,
- returns the source list from the retrieved chunk records, containing only sources the answer actually cites.

Filenames and page numbers therefore always come from the database, never from model text. The chat UI shows them under the answer (`[1] handbook.pdf — Page 2`), and they are stored with the message. (Limits: the *prose* is still the model's, and a model can cite a real source for a claim it does not support, so citations show where to look, not proof of correctness.)

## 11. MongoDB collections

| Collection | Fields |
| --- | --- |
| `users` | `name`, `email` (unique), `hashed_password`, `created_at` |
| `research_projects` | `user_id`, `title`, `description`, `created_at`, `updated_at` |
| `research_sessions` | `project_id`, `title`, `created_at`, `updated_at` |
| `messages` | `session_id`, `role`, `content`, `created_at`, and for assistant answers `sources` and (automatic mode) `research_trace` |
| `research_runs` | `project_id`, `session_id`, `question`, `status` (running / completed / failed), `started_at`, `completed_at`, `sources_count`, `created_at`, plus `sources` (metadata), `answer`, `errors`, `trace`, `agent_mode`, and for agent runs `iterations`, `tool_calls_count`, `verified_claims_count`, `unverified_claims_count`, `conflicting_claims_count`. No reasoning is stored |
| `documents` | `project_id`, `filename`, `file_type`, `file_size`, `status`, `chunk_count`, `error`, `created_at`, `updated_at` |
| `document_chunks` | `document_id`, `project_id`, `chunk_index`, `text`, `embedding` (384 floats), `metadata {filename, page}`, `created_at` |

Standard indexes: unique `users.email`; `research_projects (user_id, updated_at)`; `research_sessions (project_id, updated_at)`; `messages (session_id, created_at)`; `documents (project_id, created_at)`; `document_chunks (document_id, chunk_index)` and `(project_id)`. Plus the Atlas **vector search index** above. Deleting a document deletes its chunks; deleting a project deletes its sessions, messages, documents, chunks and research runs. Extra indexes: `research_runs (session_id, created_at)` and `(project_id)`.

## 12. API endpoints

Interactive docs at `/docs`. All routes except register, login and health need `Authorization: Bearer <token>`.

| Method | Path | Description |
| --- | --- | --- |
| POST | `/api/auth/register`, `/api/auth/login` | Create account / sign in |
| GET | `/api/auth/me` | Current user |
| POST | `/api/auth/logout` | Sign out |
| GET, POST | `/api/projects` | List / create projects |
| GET, PUT, DELETE | `/api/projects/{project_id}` | Read / update / delete (cascades) |
| GET, POST | `/api/projects/{project_id}/sessions` | List / create sessions |
| **POST** | `/api/projects/{project_id}/documents/upload` | Upload a PDF, DOCX or TXT (multipart field `file`); returns the document (201), processing continues in the background |
| **GET** | `/api/projects/{project_id}/documents` | List documents with status and chunk counts |
| **GET** | `/api/documents/{document_id}` | One document |
| **DELETE** | `/api/documents/{document_id}` | Delete a document and all its chunks (204) |
| **POST** | `/api/projects/{project_id}/rag/query` | Question answering over one project. Request `{question, session_id?, debug?}`; response `{answer, sources[{document_id, filename, page, score, chunk_id, index}], answered_from_documents, session_id, debug?}`. Nothing is stored; `session_id` (optional) lets the session's recent messages resolve follow-ups |
| **POST** | `/api/research/web-search` | Search the web only: `{query, max_results?}` → `{query, results[{title, url, snippet, source, published_date}]}`. No pages are fetched and no model is called |
| **POST** | `/api/research/web-query` | Answer from the web only: `{question, session_id?}` → `{answer, sources, mode, warnings, ...}`. Nothing is stored |
| **POST** | `/api/research/query` | Research a question. `{session_id, question, mode?}`; `mode` defaults to `auto` (LangGraph picks the sources) and `documents` / `web` / `both` force the Phase 4 pipeline → `{answer, sources[], research_trace[], metadata{iterations, tool_calls, sources_used}, mode, answered_from_sources, session_id, warnings[]}` (agent trace entries: `{step: n, action, status, summary}`). The session fixes the project. An `auto` run is recorded in `research_runs` |
| GET | `/api/sessions/{session_id}/messages` | Conversation history (assistant messages include `sources`) |
| **POST** | `/api/sessions/{session_id}/messages` | Store the question, answer it, store the answer: `{user_message, assistant_message, warnings, error}`. Body `{content, mode?}`; `mode` is `auto` / `documents` / `web` / `both` and defaults to `documents`, so Phase 1–3 clients are unchanged; the UI sends `auto`. Assistant messages carry `research_trace` |
| **POST** | `/api/sessions/{session_id}/messages/stream` | Same, but streams real progress as newline-delimited JSON (`{"type":"stage","stage":...}` lines, then one `{"type":"result","exchange":...}`). The UI uses this |
| GET | `/api/health` | Liveness + MongoDB ping |

Status codes: `401` unauthenticated, `404` missing **or not yours** (including a `session_id` from another project or user), `409` duplicate email, `413` file too large, `415` unsupported or mismatched file type, `422` validation (including empty files), `429` too many web-research requests (with `Retry-After`), `502` the LLM or the search provider failed, `503` search/embeddings unavailable or LLM / web search not configured.

If answering fails, `POST /sessions/{id}/messages` still returns `201` with the saved `user_message`, `assistant_message: null` and a safe `error`, so a question is never lost.

**Debug mode.** Set `RAG_DEBUG=true` and send `"debug": true` to `/rag/query` to get `{query, search_query, retrieved_chunks: [{chunk_id, document_id, filename, page, score}]}`. It is off by default and the UI never requests it.

## 13. Environment variables

Copy `.env.example` to `.env`. Never commit `.env` or put real keys in `.env.example`.

| Variable | Default | Notes |
| --- | --- | --- |
| `MONGODB_URI`, `MONGODB_DATABASE` | required | Connection string and database |
| `JWT_SECRET` | required | At least 32 characters; the app refuses to start without it |
| `JWT_ALGORITHM`, `ACCESS_TOKEN_EXPIRE_MINUTES`, `CORS_ORIGINS` | `HS256`, `60`, `http://localhost:3000` | |
| `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION` | `BAAI/bge-small-en-v1.5`, `384` | The dimension must match the model; start-up checks it |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `800`, `150` | Characters; overlap must be smaller than size |
| `RAG_TOP_K` | `5` | Chunks retrieved per question (`TOP_K` still works as an alias) |
| `MAX_HISTORY_MESSAGES` | `10` | Messages of the current session given to the model for follow-ups; `0` disables history |
| `MIN_SIMILARITY` | `0` | Minimum Atlas score in `[0, 1]`; `0` disables |
| `VECTOR_INDEX_NAME` | `chunk_embedding_index` | |
| `MAX_UPLOAD_MB` | `10` | Server-enforced; the UI shows the same default |
| `LLM_PROVIDER` | empty | `anthropic` or `openai`; empty = not configured |
| `LLM_API_KEY`, `LLM_MODEL` | empty | Required when a provider is set (the key is optional for a keyless local `openai`-compatible server with `LLM_BASE_URL`) |
| `LLM_BASE_URL` | empty | Override the API base URL |
| `LLM_MAX_TOKENS`, `LLM_TEMPERATURE`, `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES` | `1024`, `0.1`, `60`, `1` | Optional model settings |
| `WEB_SEARCH_PROVIDER` | empty | `tavily` or `serper`; empty = web research off (Documents mode still works) |
| `WEB_SEARCH_API_KEY` | empty | Required when a provider is set; never logged or returned |
| `MAX_SEARCH_RESULTS` | `5` | Results requested per search (1–10) |
| `MAX_PAGES_TO_FETCH` | `3` | Pages downloaded per research request |
| `MAX_CONTENT_PER_PAGE` | empty → `4000` | Characters of text kept per page |
| `WEB_TIMEOUT_SECONDS`, `WEB_RATE_LIMIT_PER_MINUTE` | `10`, `10` | Search/download timeout; web-using requests per user per minute |
| `RESEARCH_ENGINE` | `agent` | `agent` (Phase 6) or `workflow` (the fixed Phase 5 graph) for automatic mode |
| `MAX_AGENT_ITERATIONS`, `MAX_TOOL_CALLS` | `8`, `12` | Agent decision cycles / tool executions per question |
| `MAX_WEB_SEARCHES`, `MAX_WEB_FETCHES` | `4`, `5` | Web searches / pages fetched per question by the agent |
| `MAX_RESEARCH_ITERATIONS` | `2` | Phase 5 workflow only: extra research rounds after the first (0–5) |
| `MAX_LLM_RETRIES` | `1` | Extra answer generations after the first (0–3), both engines |
| `RESEARCH_STEP_TIMEOUT_SECONDS`, `RESEARCH_CHECKPOINT_MAX_SESSIONS` | `90`, `200` | Per-step time limit; sessions kept in the in-memory checkpoint store |
| `RAG_DEBUG` | `false` | Developer diagnostics on `/rag/query` |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Browser → API URL (inlined at frontend build time) |

## 14. MongoDB Atlas setup

1. Create a cluster at https://cloud.mongodb.com (the free tier supports Vector Search).
2. **Database Access**: create a user with read/write on your database. **Network Access**: allow your IP (or your server's).
3. **Connect → Drivers**: copy the `mongodb+srv://…` string into `MONGODB_URI` in `.env`; set `MONGODB_DATABASE`.
4. Start the backend. It creates the vector index automatically. You can verify it in **Atlas Search → Indexes** (`chunk_embedding_index` on `document_chunks`, status *Ready*).
5. To create it by hand instead, use the JSON in [section 8](#8-mongodb-atlas-vector-search) (Atlas UI → *Create Search Index* → *Vector Search* → JSON editor, collection `document_chunks`).
6. With Docker, run only the app containers against Atlas: `docker compose up --build --no-deps backend frontend`.
7. Verify the real stack end to end with the smoke test in [section 16](#16-testing).

For local development the compose file uses `mongodb/mongodb-atlas-local`, which includes Vector Search, so no Atlas account is needed.

## 15. Running the system

**Docker (recommended):** see [Quick start](#1-quick-start). Stop with `docker compose down` (add `-v` to delete the database and model cache).

**Backend without Docker:**

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt          # includes sentence-transformers / PyTorch
cp ../.env.example .env                      # set JWT_SECRET, MONGODB_URI=mongodb://localhost:27017/?directConnection=true
uvicorn app.main:create_app --factory --reload --port 8000
```

**Frontend:**

```bash
cd frontend && npm install
echo "NEXT_PUBLIC_API_URL=http://localhost:8000" > .env.local
npm run dev          # or: npm run build && npm start
npm run typecheck
```

**Try it:** register, create a project, open it, upload one of the files in `backend/sample_data/` (Artificial Intelligence, RAG, Large Language Models, Agentic AI — development/test data only, not used by the application code), wait for *Ready*, and ask "How does retrieval-augmented generation reduce hallucination?".

## 16. Testing

```bash
cd backend
pip install -r requirements-test.txt     # no PyTorch needed
pytest -q                                # 303 tests
```

What the suite covers (Phase 6 additions are in `tests/test_agent.py`: tool choice for documents / web / both, multiple dependent tool calls, additional research, sub-question gaps, conflicting evidence and claim verification, the iteration / tool-call / web-search / fetch limits and a model that always wants more, web and document failure fallbacks, project authorization at the route and the tool, invented URLs and citations, no reasoning or internal state in responses, `research_runs` counters, streamed stages, checkpoint resume without repeating research, and unit tests of the deterministic tools and the decision policy; `FakeLLM` scripts the planner, action, claim and evaluator outputs. Phase 5 additions are in `tests/test_graph.py`: graph construction and state serialisation, analyzer routing (documents only / web only / both / neither / clarification / fallbacks), parallel branches, empty retrieval, evidence evaluation, the additional-research loop and its cap, answer generation, citation validation and the final validator (including a source from another project), web-failure-with-documents and documents-failure-with-web, rate limiting, timeouts and the recursion limit, unauthorised and cross-project access, checkpoint behaviour and session isolation, follow-ups from this session only, `research_runs`, and the streamed stages; the analyzer and evaluator are scripted in `FakeLLM`. Phase 4 additions are in `tests/test_web_service.py` and `tests/test_research.py`: search providers and normalisation, duplicate removal, page extraction, SSRF protection, web `Document`s, the three modes, citations, failed pages, empty results, search failures, authorization, history, streaming stages; the web layer runs on a scripted search provider and an HTTP mock transport. Phase 3 additions are in `tests/test_langchain.py`: prompts, retriever, chain, empty retrieval, LLM failures, citation validation, conversation history and follow-ups, unauthorised access, and the real LangChain `ChatOpenAI` against a mock HTTP transport): PDF/DOCX/TXT extraction (real files are generated, so the real extractors run), cleaning, chunking, upload validation, failed processing, deletion and orphan prevention, retrieval, **project isolation**, RAG queries, citation validation, error handling, debug mode, vector index definition, and the Phase 1 auth/project/session flows.

**Project A cannot retrieve project B's chunks** is tested three ways: normal retrieval across two projects, the HTTP flow end to end, and a "leaky search" test in which the vector search ignores its filter and the retriever must still drop foreign chunks. A test also asserts that every `$vectorSearch` carries the `project_id` filter. Deliberately removing the filter, the retriever's check, or chunk deletion each makes a test fail.

**What the tests do NOT prove.** The tests use test doubles for three things: an in-memory MongoDB (`mongomock`), an emulator of `$vectorSearch` (`tests/vector_emulator.py`, which follows Atlas' documented scoring and filtering), and a fake hashed bag-of-words embedder and fake LLM (`tests/fakes.py`). So they verify our logic and our request shapes, **not** that Atlas accepts the index/query or that bge-small ranks well. Run the smoke test against the real stack:

```bash
cd backend
MONGODB_URI="<atlas or atlas-local uri>" MONGODB_DATABASE=researchpilot_smoke JWT_SECRET=$(openssl rand -hex 32) \
  python -m scripts.atlas_smoke_test
```

It loads the real model, ingests the four sample documents, waits for the index, checks that each question's top result is the right document, checks project isolation, and cleans up. It does not call an LLM.

### What was verified when this was built

| Check | Result |
| --- | --- |
| Backend test suite (303 tests, doubles as above) | passed |
| Phase 6 mutation checks: iteration cap, tool-call cap, web-search cap, project authorization in the tools, verification forced to `supported`, repeated searches allowed, the model allowed to answer before researching, the reused nodes losing the agent notes | each broken variant failed a test (a variant that removes the URL check in `web_fetch` alone still fails safe because a second guard rejects unknown URLs) |
| Phase 5 mutation checks: routing forced to "both", research-loop cap removed, the project check in the final validator removed, the validator's retry bound removed, old checkpoints no longer cleared | each broken variant failed a test |
| Mutation checks on isolation, deletion and citation validation (search filter removed, retriever check removed, both removed, invalid ids accepted), plus Phase 4: unknown-URL scrubbing off, web mode also searching documents, SSRF check off, a failed page failing the request, the web rate limit off, history ignored for follow-ups | each broken variant failed a test |
| Frontend production build and typecheck | passed |
| Browser run (Chromium) of the full UI flow against the real FastAPI app with the doubles above: uploads of TXT/PDF/DOCX, rejected and failed files, document details, progress/searching states, answers with page-accurate sources, persistence after reload, LLM-failure state, isolation, document deletion, mobile layout | passed (22 checks, rerun for Phase 6 with the agent: the Phase 2/3 flow, "Research mode: Automatic" with no manual selector, automatic web and combined routing with the stages that really run, the expandable Research Activity list, WEB/DOCUMENT source groups, clickable `Open source` links, a failed page, and a search-API failure that still answers from documents with a warning) |
| Real MongoDB Atlas / Atlas-local `$vectorSearch` | **not run** (no database in the build environment) |
| Real `BAAI/bge-small-en-v1.5` model | **not run** (the model host was unreachable) |
| Real LLM planning, tool choice, claim extraction and evidence evaluation | **not run**: the planner, action chooser, claim extractor and evaluator are scripted in tests (keyword-based or fixed), so how well a real model plans and chooses tools is untested. Tool calling is done through structured output (`AgentAction`), not the provider's native tool-calling loop |
| Real Tavily / Serper call | **not run** (no API key; the sandbox cannot reach them). Request and response shapes are tested against a mock transport; Tavily's shapes were checked against its public API reference, Serper's from its documented format (not re-verified) |
| Fetching real websites | **not run** (the sandbox allows no outbound access beyond package registries); behaviour is tested against a mock transport |
| Real LLM call | **not run** (no API key). The real LangChain `ChatOpenAI` is exercised against a mock HTTP transport (tool-call request and response, 401/404/429/500, timeout); `ChatAnthropic` is only constructed, not called |
| Quality of the follow-up query rewrite and of structured output with a real model | **not run** (tests use a scripted model) |
| `docker compose up --build` | **not run** (no Docker); the compose file parses |

## 17. Security

Phase 1 protections remain (bcrypt, JWT, per-user ownership, validated input, CORS, no secrets in the repo or logs). Added in Phase 2:

- Every document, RAG and chat endpoint verifies project ownership first. Other users' resources return `404`.
- Retrieval is filtered by `project_id` in the database query and again in code.
- Uploads: allow-listed extension **and** content check, size limit enforced while reading, DOCX zip-bomb guard, PDF page limit, sanitised filenames (no path components); files are processed in memory and never written to disk, so no filesystem path can leak.
- Error messages shown to users are written to be safe; stack traces and provider response bodies are logged server-side only (and provider bodies are not logged at all, since they can echo document text).
- The LLM API key is a `SecretStr`, read from the environment, never logged or returned.
- Web research: search result URLs are untrusted; page downloads are restricted to public http(s) addresses with redirect re-checks, time and size limits (see Phase 4). Web content is never stored. The search API key is a `SecretStr`.
- Prompt-injection hygiene: the prompt marks document context as untrusted data. This reduces but does not eliminate the risk.

## 18. Folder structure

```
ResearchPilot/
├── frontend/
│   ├── app/                (auth) (app) (workspace) route groups
│   ├── components/         ui/ auth/ layout/ projects/ workspace/
│   │                       workspace/: chat-panel, composer, message-bubble (sources), research-trace (Research Activity),
│   │                       documents-panel, document-details-dialog, status-badge, right-panel
│   ├── hooks/              use-auth, use-fetch, use-documents (upload progress + polling)
│   └── lib/ types/ middleware.ts Dockerfile
├── backend/
│   ├── app/
│   │   ├── api/routes/     auth, projects, messages, documents, rag
│   │   ├── core/ db/ models/ schemas/
│   │   └── services/
│   │       ├── auth/ projects/ sessions/ messages/ (chat.py = RAG chat flow)
│   │       ├── documents/  service.py (ownership, upload), ingestion.py (background pipeline)
│   │       ├── rag/        document_loader, text_cleaner, chunker, embeddings, vector_store, errors,
│   │       │               retrieval (DB side), retriever (LangChain), context, prompts, pipeline (chain)
│   │       ├── llm/        config (LLMConfig), model (build_chat_model, errors)
│   │       ├── web/        models, search (Tavily/Serper), fetch (safe download), parser, service, retriever, rate_limit
│   │       ├── agents/     Phase 6: tools/ (document_search, web_search, web_fetch, evidence_compare, source_verify, registry), state, policy, nodes, edges, graph, service, trace, prompts, evidence, config
│   │       ├── graph/      state, nodes, edges, graph, config, utils, prompts, checkpoint, service (Phase 5 LangGraph)
│   │       ├── research/   context_combiner, prompts (web + combined), pipeline (modes), service
│   │       └── chat/       history (session-scoped memory)
│   ├── tests/              fakes.py, vector_emulator.py, test_* (303 tests; test_graph.py is Phase 5, test_agent.py is Phase 6)
│   ├── sample_data/        4 development/test documents
│   ├── scripts/            atlas_smoke_test.py (real-stack check)
│   └── requirements*.txt   Dockerfile
├── docker-compose.yml  .env.example  README.md
```

## 19. Known limitations

- The real Atlas Vector Search, bge-small model and LLM were **not exercised** in the build environment (see the table in section 16). Run the smoke test before relying on retrieval quality.
- bge-small is English-focused; other languages will retrieve poorly.
- Scanned PDFs (images of text) have no text layer; OCR is not supported and such files fail with an explanatory message.
- Ingestion runs in the web process (a FastAPI background task). It is fine for a single instance and modest files; a larger deployment should move it to a job queue. A restart during processing leaves the document `PROCESSING` until the 15-minute expiry marks it `FAILED`.
- Chunk size is in characters, not tokens. DOCX files have no page numbers; their sources show the filename only.
- The vector index can take about a minute to become ready after first creation.
- Citations are validated against what was retrieved, but the model's prose is still the model's. There is no answer-quality evaluation yet.
- Follow-ups work through a query-rewrite step that costs one extra model call per follow-up; how well it works depends on the model, and it was only tested with a scripted model here. History is limited to `MAX_HISTORY_MESSAGES` and to one session.
- The answer text itself is not streamed token by token; only the progress stages are (see Phase 4).
- Structured output uses tool calling. A model or server without tool support falls back to plain text with `[n]` citations parsed from it.
- The retrieval and chain run synchronously in a threadpool worker (FastAPI sync routes), which is fine for modest traffic.
- The login token cookie is readable by JavaScript (an `httpOnly` cookie issued by the backend is the safer production setup). Logout is client-side only. No password reset, rate limiting, or per-user upload quota.
- The upload size shown in the UI (10 MB) is a constant that mirrors the server default; if you change `MAX_UPLOAD_MB`, the server still enforces the real limit, but the UI hint will not change.

- Web research was **not run against a real search API or real websites** (see section 16). Page extraction is heuristic: JavaScript-rendered pages, paywalled pages and PDFs yield little or nothing (the search snippet is used instead).
- The SSRF check resolves a hostname before downloading and the HTTP client resolves it again, so DNS rebinding could in principle slip through; run the backend without access to internal networks as the real defence.
- The web rate limit is in memory per process: it resets on restart and isn't shared between instances.
- Documents and web are searched one after the other in Both mode, and which sources "win" a conflict is up to the model following its instructions.
- Search quality is whatever the provider returns plus simple de-duplication; there is no re-ranking.

- **Phase 5:** the checkpoint store is in memory and per process (lost on restart, not shared between instances); `research_runs` is the durable record. Routing and evidence evaluation depend on the model: with a weak model the keyword fallback is used, and it can mis-route. When a web question finds nothing on the web, the workflow falls back to the user's documents (with a note) instead of failing. Research is bounded (default 2 extra rounds, 1 generation retry), so a hard question may be answered from thin evidence with a warning. The answer text isn't streamed token by token.
- Explicit `documents` / `web` / `both` modes remain in the API only; the UI has no manual selector.
- **Phase 6:** see "Limits of the approach" above (heuristic comparison and verification, sequential sources, scripted-model testing, checkpoints in memory). The agent loop makes more model calls than the fixed workflow (planner, action choice, evidence assessment, claim extraction, answer): the limits bound the cost but latency and token use are higher.

## 20. Screenshots

_Placeholder — add screenshots here._

## Roadmap

- **Later:** specialised agents, source-backed report generation, evaluation and guardrails, job queue for ingestion, httpOnly cookie sessions, rate limiting.
