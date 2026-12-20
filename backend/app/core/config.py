from typing import Literal

from functools import lru_cache

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    # --- Phase 1 -----------------------------------------------------------
    mongodb_uri: str = Field(..., min_length=1)
    mongodb_database: str = Field(..., min_length=1)
    jwt_secret: str = Field(..., min_length=32)
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = Field(60, gt=0)
    cors_origins: str = "http://localhost:3000"

    # --- Phase 2: embeddings ----------------------------------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = Field(384, gt=0)
    # bge models recommend this instruction for *queries* (not for passages).
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "

    # --- Phase 2: chunking (measured in CHARACTERS, see README) -------------
    chunk_size: int = Field(800, ge=100)
    chunk_overlap: int = Field(150, ge=0)
    chunking_strategy: Literal["fixed", "structure"] = "fixed"  # "structure" = heading-aware (services/rag/chunker.py)
    chunk_min_chars: int = Field(200, ge=0, le=2000)  # structure strategy: sections shorter than this are folded into the next one
    duplicate_document_policy: Literal["reject", "allow"] = "reject"  # same file content uploaded twice to one project
    # optional OCR for scanned PDF pages (needs the Tesseract binary; off by default)
    ocr_enabled: bool = False
    ocr_language: str = "eng"
    ocr_dpi: int = Field(200, ge=72, le=400)
    ocr_max_pages: int = Field(50, ge=1, le=500)

    # --- Phase 2: retrieval -------------------------------------------------
    # RAG_TOP_K is the documented name; TOP_K (Phase 2) still works.
    top_k: int = Field(5, ge=1, le=50, validation_alias=AliasChoices("RAG_TOP_K", "TOP_K"))
    # Atlas cosine scores are (1 + cos)/2, i.e. in [0, 1]. 0 disables the cutoff.
    # --- Retrieval engine (see services/retrieval/). "dense" stays the default and is always available as the fallback. ---
    retrieval_mode: Literal["dense", "bm25", "hybrid"] = "dense"  # hybrid = independent dense + independent BM25, fused
    hybrid_fusion: Literal["rrf", "linear"] = "rrf"
    rrf_k: int = Field(60, ge=1, le=1000)
    hybrid_dense_weight: float = Field(1.0, ge=0.0, le=10.0)
    hybrid_bm25_weight: float = Field(1.0, ge=0.0, le=10.0)
    bm25_k1: float = Field(1.5, ge=0.0, le=5.0)
    bm25_b: float = Field(0.75, ge=0.0, le=1.0)
    bm25_max_chunks: int = Field(100_000, ge=100)  # per project; above this BM25 reports unavailable and dense is used
    retrieval_min_dense_score: float = Field(default=0.0, ge=0.0, le=1.0)  # drop dense candidates below this similarity (0 = off)
    retrieval_dedupe: bool = True  # drop near-identical chunks (e.g. the same passage in two uploaded files)
    retrieval_candidate_factor: int = Field(3, ge=1, le=10)  # candidates per retriever = top_k x this
    # optional cross-encoder reranking of the fused pool (off by default: measure before enabling)
    rerank_enabled: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = Field(20, ge=2, le=100)
    rerank_batch_size: int = Field(16, ge=1, le=128)
    rerank_timeout_seconds: float = Field(8.0, ge=0.5, le=120.0)
    # query transformation (deterministic; off by default)
    query_expansion: bool = False  # acronym <-> long form added to the search text
    query_multi: bool = False      # decompose clearly compound questions into sub-queries
    query_max_subqueries: int = Field(3, ge=1, le=6)
    query_glossary: str | None = None  # optional JSON object {"acronym": "long form"} merged with the built-in glossary
    min_similarity: float = Field(0.0, ge=0.0, le=1.0)
    vector_index_name: str = "chunk_embedding_index"
    max_context_chars: int = Field(12000, ge=1000)

    # --- Phase 2: uploads ---------------------------------------------------
    max_upload_mb: int = Field(10, ge=1, le=100)
    max_pdf_pages: int = Field(500, ge=1)

    # --- Phase 2: LLM (provider-agnostic) -----------------------------------
    llm_provider: str | None = None  # "anthropic" | "openai" (any OpenAI-compatible API)
    llm_api_key: SecretStr | None = None
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_max_tokens: int = Field(1024, ge=64)
    llm_temperature: float = Field(0.1, ge=0.0, le=1.0)
    llm_timeout_seconds: float = Field(60.0, gt=0)
    llm_max_retries: int = Field(1, ge=0, le=5)

    # --- Phase 3: conversation memory ---------------------------------------
    # How many of the most recent messages of the CURRENT session are given to the model (0 disables).
    max_history_messages: int = Field(10, ge=0, le=50)

    # --- Phase 4: web research ----------------------------------------------
    web_search_provider: str | None = None  # "tavily" | "serper"; empty = web research disabled
    web_search_api_key: SecretStr | None = None
    max_search_results: int = Field(5, ge=1, le=10)  # results requested from the search provider
    max_pages_to_fetch: int = Field(3, ge=0, le=10)  # pages downloaded per research request
    max_content_per_page: int = Field(4000, ge=200, le=50000)  # characters of page text kept per page
    web_timeout_seconds: float = Field(10.0, gt=0, le=60)  # search call and each page download
    web_max_page_bytes: int = Field(2_000_000, ge=10_000)  # download cap per page
    web_rate_limit_per_minute: int = Field(10, ge=1)  # web-using requests per user per minute (in-memory)

    # --- Phase 5: LangGraph research workflow ---------------------------------
    max_research_iterations: int = Field(2, ge=0, le=5)  # extra research rounds after the first retrieval
    max_llm_retries: int = Field(1, ge=0, le=3)  # re-generations of an answer that failed validation / the LLM call
    research_step_timeout_seconds: float = Field(90.0, gt=0)  # one graph step (a node, or parallel nodes)
    research_checkpoint_max_sessions: int = Field(200, ge=1)  # sessions whose latest run is kept in memory

    # --- Phase 6: controlled agentic research ------------------------------------
    # "agent" (default): a tool-using research agent inside LangGraph. "workflow": the fixed Phase 5 graph.
    research_engine: Literal["agent", "workflow"] = "agent"
    max_agent_iterations: int = Field(8, ge=1, le=20)  # agent decision cycles per question
    max_tool_calls: int = Field(12, ge=1, le=50)  # tool executions per question (all tools together)
    max_web_searches: int = Field(4, ge=0, le=20)  # of which web searches
    max_web_fetches: int = Field(5, ge=0, le=20)  # and web pages fetched

    # --- Phase 7: environment profile, limits, logging, caching, rate limiting ----------------
    # development | testing | production. Production turns on extra start-up checks (see _production_checks).
    app_env: Literal["development", "testing", "production"] = "development"
    app_version: str = "1.0.0"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "text"] = "text"  # "json" = one structured JSON object per line (use in production)
    expose_api_docs: bool = True  # /docs and /openapi.json; off by default in production

    max_question_length: int = Field(4000, ge=50, le=20000)
    max_url_length: int = Field(2048, ge=64, le=8192)
    # MAX_DOCUMENT_SIZE_MB is the Phase 7 name; MAX_UPLOAD_MB (Phase 2) still works.
    max_document_size_mb: int | None = Field(None, ge=1, le=100)

    rate_limit_enabled: bool = True
    research_rate_limit_per_minute: int = Field(20, ge=1)  # research questions per user per minute
    upload_rate_limit_per_minute: int = Field(30, ge=1)  # document uploads per user per minute
    auth_rate_limit_per_minute: int = Field(20, ge=1)  # login / register attempts per client address per minute (brute force)

    claim_check_enabled: bool = True  # claim-level citation check in the final validator (deterministic, no LLM call)
    cache_enabled: bool = True
    cache_ttl_seconds: int = Field(900, ge=1)  # web search / page / query-embedding cache lifetime
    cache_max_entries: int = Field(512, ge=1)  # per cache, least-recently-used entries are evicted

    # Where `python -m app.services.evaluation.cli` writes its report and the dashboard reads it (falls back to the bundled baseline).
    evaluation_report_path: str = "evaluation_reports/latest.json"

    # Developer-only: lets /rag/query return retrieval diagnostics when asked.
    rag_debug: bool = False

    @field_validator("jwt_algorithm")
    @classmethod
    def _hmac_only(cls, v: str) -> str:
        if v not in {"HS256", "HS384", "HS512"}:
            raise ValueError("JWT_ALGORITHM must be one of HS256, HS384, HS512")
        return v

    @field_validator("llm_provider", "llm_model", "llm_base_url", "llm_api_key", mode="before")
    @classmethod
    def _blank_is_none(cls, v):
        # `LLM_PROVIDER=` in a .env file means "not configured".
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("web_search_provider", "web_search_api_key", mode="before")
    @classmethod
    def _blank_web_is_none(cls, v):
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("max_search_results", "max_pages_to_fetch", "max_content_per_page", mode="before")
    @classmethod
    def _blank_number_is_default(cls, v, info):
        # `MAX_CONTENT_PER_PAGE=` in a .env file means "use the default".
        if isinstance(v, str) and not v.strip():
            return cls.model_fields[info.field_name].default
        return v

    @field_validator("web_search_provider")
    @classmethod
    def _known_web_provider(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip().lower()
        if v not in {"tavily", "serper"}:
            raise ValueError('WEB_SEARCH_PROVIDER must be "tavily" or "serper" (or left empty)')
        return v

    @field_validator("llm_provider")
    @classmethod
    def _known_provider(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip().lower()
        if v not in {"anthropic", "openai"}:
            raise ValueError('LLM_PROVIDER must be "anthropic" or "openai" (or left empty)')
        return v

    @model_validator(mode="after")
    def _cross_checks(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.llm_provider:
            if not self.llm_model:
                raise ValueError("LLM_MODEL is required when LLM_PROVIDER is set")
            keyless_ok = self.llm_provider == "openai" and self.llm_base_url  # e.g. a local Ollama
            if self.llm_api_key is None and not keyless_ok:
                raise ValueError("LLM_API_KEY is required when LLM_PROVIDER is set")
        if self.web_search_provider and self.web_search_api_key is None:
            raise ValueError("WEB_SEARCH_API_KEY is required when WEB_SEARCH_PROVIDER is set")
        if self.max_document_size_mb is not None:  # the Phase 7 name wins over MAX_UPLOAD_MB
            self.max_upload_mb = self.max_document_size_mb
        if self.app_env == "production":
            self._production_checks()
        return self

    def _production_checks(self) -> None:
        """Refuse to start in production with settings that are only acceptable on a developer machine."""
        if self.jwt_secret.lower().startswith(("change", "secret", "example", "your")) or len(set(self.jwt_secret)) < 8:
            raise ValueError("JWT_SECRET looks like a placeholder. Generate one with: openssl rand -hex 32")
        origins = self.cors_origin_list
        if not origins or "*" in origins:
            raise ValueError('CORS_ORIGINS must list the real frontend origin(s) in production (no "*")')
        if self.rag_debug:
            raise ValueError("RAG_DEBUG must be false in production")
        if not self.rate_limit_enabled:
            raise ValueError("RATE_LIMIT_ENABLED must stay true in production")

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
