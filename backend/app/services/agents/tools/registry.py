"""The agent's tool registry: builds the tools for one run and is the ONLY way the graph executes them.

`execute` validates the arguments against the tool's schema, refreshes the read-only context (evidence, allowed URLs),
runs the tool and returns a validated `ToolOutput`. Anything unexpected (unknown tool, bad arguments, malformed output)
becomes a failed `ToolOutput`, so a misbehaving model can never crash the run or reach a tool that isn't registered.
"""
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from app.services.agents.tools import document_search, evidence_compare, source_verify, web_fetch, web_search
from app.services.agents.tools.base import ToolContext, ToolError, ToolOutput

ACTION_TO_TOOL = {
    "document_search": document_search.NAME, "web_search": web_search.NAME, "web_fetch": web_fetch.NAME,
    "compare_evidence": evidence_compare.NAME, "verify_claims": source_verify.NAME,
}


class ToolRegistry:
    def __init__(self, ctx: ToolContext):
        self.ctx = ctx
        modules = (document_search, web_search, web_fetch, evidence_compare, source_verify)
        self.tools: dict[str, BaseTool] = {m.NAME: m.build(ctx) for m in modules}

    def describe(self) -> list[dict]:
        return [{"name": n, "description": t.description} for n, t in self.tools.items()]

    def execute(self, name: str, args: dict, *, evidence: list[dict] | None = None, candidates: dict[str, dict] | None = None,
                sub_questions: list[str] | None = None) -> ToolOutput:
        tool = self.tools.get(name)
        if tool is None:
            return ToolOutput(tool=name, ok=False, summary="Unknown tool.", error=ToolError(message="Unknown tool.", kind="invalid"))
        self.ctx.evidence, self.ctx.candidates, self.ctx.sub_questions = evidence or [], candidates or {}, sub_questions or []
        try:
            raw = tool.invoke(args)
            return ToolOutput.model_validate(raw)
        except ValidationError as exc:
            # either the arguments were invalid (rejected by the tool's schema) or the tool returned something malformed
            return ToolOutput(tool=name, ok=False, summary="The tool call was invalid.", error=ToolError(message="The tool call was invalid.", kind="invalid"))
        except Exception:  # noqa: BLE001
            return ToolOutput(tool=name, ok=False, summary="The tool failed.", error=ToolError(message="The tool failed. Please try again.", kind="upstream"))
