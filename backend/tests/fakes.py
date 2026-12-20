"""Test doubles for the external services the sandbox can't reach.

- FakeEmbedder: deterministic hashed bag-of-words vectors (384-d, L2-normalised). NOT a semantic
  model; texts that share words score higher, which is enough to test retrieval plumbing.
- FakeLLM: a scripted LangChain chat model; records every prompt it receives.
- make_pdf / make_docx: build real PDF/DOCX files so the REAL extractors are exercised.
"""
import hashlib
import io
import math
import re
import time
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import ConfigDict, Field

DIM = 384
_STOP = {"the", "a", "an", "of", "and", "to", "in", "is", "it", "that", "for", "on", "with", "as", "by", "are", "be", "this", "what", "how", "does", "do", "about"}


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class FakeEmbedder:
    dimension = DIM

    def __init__(self):
        self.document_calls = 0
        self.query_calls = 0

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * DIM
        for tok in _tokens(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        self.document_calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, query):
        self.query_calls += 1
        return self._vec(query)


class FakeLLM(BaseChatModel):
    """A scripted LangChain chat model (no network). Drop-in for the real provider models.

    * answer prompts: replies `response` (str, or callable(system, user) -> str); by default quotes Source 1 and cites [1]
    * condense prompts (follow-up rewriting): `condense` callable(history_text, question) -> str; default joins the previous
      user question with the new one, which is enough for a bag-of-words embedder to find the right topic
    * `error`: raised instead of answering; `structured=False` mimics a model without tool calling;
      `source_ids` overrides the ids returned through structured output
    * `calls` records (system, user) of every answer call, `condense_calls` the rewrite calls
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    response: Any = None
    error: Any = None
    condense: Any = None
    structured: bool = True
    source_ids: Any = None
    delay: float = 0.0
    calls: list = Field(default_factory=list)
    condense_calls: list = Field(default_factory=list)
    all_messages: list = Field(default_factory=list)
    # Phase 5 (LangGraph) structured calls. `plan`: dict of QueryPlan overrides or callable(question, history_text) -> dict.
    # `assessments`: list consumed in order (last one repeats) or callable(digest) -> dict. Recorded separately from `calls`.
    plan: Any = None
    plan_error: Any = None
    assessments: Any = None
    assess_error: Any = None
    plan_calls: list = Field(default_factory=list)
    # Phase 6 (agent). `actions`: list consumed in order (dict = AgentAction fields; None = follow the suggestion) or
    # callable(prompt_text) -> dict; `claims`: list of {"text","evidence_ids"} or callable(evidence_text) -> list.
    actions: Any = None
    claims: Any = None
    action_calls: list = Field(default_factory=list)
    claim_calls: list = Field(default_factory=list)
    assess_calls: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-llm"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.delay:
            time.sleep(self.delay)
        if self.error:
            raise self.error
        self.all_messages.append(messages)
        system = messages[0].content
        user = messages[-1].content
        if system.startswith("Rewrite the user's latest message"):
            history = "\n".join(f"{m.type}: {m.content}" for m in messages[1:-1])
            self.condense_calls.append((history, user))
            if self.condense:
                text = self.condense(history, user)
            else:
                prev = [m.content for m in messages[1:-1] if m.type == "human"]
                text = f"{prev[-1]} {user}" if prev else user
        else:
            self.calls.append((system, user))
            if callable(self.response):
                text = self.response(system, user)
            elif self.response is not None:
                text = self.response
            else:
                m = re.search(r"\[Source 1\] \([^)]*\)\n(.*?)\n\[End of Source 1\]", user, re.S)
                snippet = (m.group(1)[:90] if m else "").replace("\n", " ")
                text = f"The documents say: {snippet} [1]"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def with_structured_output(self, schema, **kwargs):
        if not self.structured:
            raise NotImplementedError
        name = getattr(schema, "__name__", "")
        if name == "QueryPlan":
            return RunnableLambda(self._fake_plan)
        if name == "EvidenceAssessment":
            return RunnableLambda(self._fake_assessment)
        if name == "ResearchPlan":
            return RunnableLambda(self._fake_research_plan)
        if name == "AgentAction":
            return RunnableLambda(self._fake_action)
        if name == "ClaimList":
            return RunnableLambda(self._fake_claims)
        from app.services.rag.pipeline import RagAnswer

        def parse(message):
            ids = self.source_ids if self.source_ids is not None else [int(n) for n in re.findall(r"\[(\d+)\]", message.content)]
            return RagAnswer(answer=message.content, source_ids=ids)

        return self | RunnableLambda(parse)


def _fake_plan_default(question: str, history_text: str) -> dict:
    """Keyword stand-in for the analyzer LLM. A follow-up inherits the routing words of the previous user message."""
    prev = [l.split(": ", 1)[-1] for l in history_text.splitlines() if l.startswith("human: ")]
    routing = f"{prev[-1]} {question}" if prev else question
    web = bool(re.search(r"\b(latest|current|recent|recently|news|today|now|20[2-9]\d)\b", routing, re.I))
    doc = bool(re.search(r"\b(my|uploaded|document|documents|paper|file|pdf|this)\b", routing, re.I))
    standalone = f"{prev[-1]} {question}" if prev else question
    return {"use_documents": doc or not web, "use_web": web, "time_sensitive": web, "standalone_question": standalone}


def _fake_plan(self, prompt_value):
    msgs = prompt_value.to_messages()
    text = msgs[-1].content
    question = text.split("Latest message:\n", 1)[1].split("\n\nUploaded documents", 1)[0]
    history = "\n".join(f"{m.type}: {m.content}" for m in msgs[1:-1])
    self.plan_calls.append((question, history, text))
    if self.plan_error:
        raise self.plan_error
    from app.services.graph.state import QueryPlan

    data = _fake_plan_default(question, history)
    if callable(self.plan):
        data = {**data, **self.plan(question, history)}
    elif self.plan:
        data = {**data, **self.plan}
    return QueryPlan(**data)


def _fake_assessment(self, prompt_value):
    msgs = prompt_value.to_messages()
    text = msgs[-1].content
    self.assess_calls.append(text)
    if self.assess_error:
        raise self.assess_error
    from app.services.graph.state import EvidenceAssessment

    if callable(self.assessments):
        data = self.assessments(text)
    elif self.assessments:
        data = self.assessments[min(len(self.assess_calls) - 1, len(self.assessments) - 1)]
    else:
        data = {"quality": "GOOD"}
    return EvidenceAssessment(**data)


def _fake_research_plan(self, prompt_value):
    msgs = prompt_value.to_messages()
    text = msgs[-1].content
    question = text.split("Latest message:\n", 1)[1].split("\n\nUploaded documents", 1)[0]
    history = "\n".join(f"{m.type}: {m.content}" for m in msgs[1:-1])
    self.plan_calls.append((question, history, text))
    if self.plan_error:
        raise self.plan_error
    from app.services.agents.state import ResearchPlan

    base = _fake_plan_default(question, history)
    data = {"goal": question[:200], "sub_questions": [], "verification_required": True, "time_sensitive": base["time_sensitive"],
            "standalone_question": base["standalone_question"],
            "preferred_sources": [n for n, on in (("documents", base["use_documents"]), ("web", base["use_web"])) if on]}
    over = self.plan(question, history) if callable(self.plan) else dict(self.plan or {})
    if "use_documents" in over or "use_web" in over:  # the Phase 5 spelling of the same override
        docs, web = over.pop("use_documents", "documents" in data["preferred_sources"]), over.pop("use_web", "web" in data["preferred_sources"])
        data["preferred_sources"] = [n for n, on in (("documents", docs), ("web", web)) if on]
    return ResearchPlan(**{**data, **over})


def _fake_action(self, prompt_value):
    text = prompt_value.to_messages()[-1].content
    self.action_calls.append(text)
    from app.services.agents.state import AgentAction

    if callable(self.actions):
        data = self.actions(text)
    elif self.actions:
        data = self.actions[min(len(self.action_calls) - 1, len(self.actions) - 1)]
    else:
        data = None
    if data is None:  # a cooperative model: follow the suggestion
        data = {"action": text.rsplit("Suggested next action:", 1)[1].strip().split()[0]}
    return AgentAction(**data)


def _fake_claims(self, prompt_value):
    text = prompt_value.to_messages()[-1].content
    self.claim_calls.append(text)
    from app.services.agents.state import ClaimList

    evidence = text.split("Evidence:\n", 1)[1]
    if callable(self.claims):
        return ClaimList(claims=self.claims(evidence))
    if self.claims is not None:
        return ClaimList(claims=self.claims)
    claims = []
    for block in evidence.split("\n\n")[:4]:
        head, _, body = block.partition("\n")
        m = re.match(r"\[([^\]]+)\]", head)
        first = re.split(r"(?<=[.!?])\s+", body.strip())[0]
        if m and len(first) >= 20:
            claims.append({"text": first[:290], "evidence_ids": [m.group(1)]})
    return ClaimList(claims=claims)


FakeLLM._fake_research_plan = _fake_research_plan
FakeLLM._fake_action = _fake_action
FakeLLM._fake_claims = _fake_claims
FakeLLM._fake_plan = _fake_plan
FakeLLM._fake_assessment = _fake_assessment


def make_pdf(pages: list[str]) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def make_docx(paragraphs: list[str], table: list[list[str]] | None = None) -> bytes:
    import docx

    d = docx.Document()
    for p in paragraphs:
        d.add_paragraph(p)
    if table:
        t = d.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, val in enumerate(row):
                t.cell(r, c).text = val
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()
