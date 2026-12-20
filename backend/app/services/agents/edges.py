"""Conditional routing of the agentic graph. Pure functions of the state; they never call a tool or a model."""
from app.services.agents.state import AgentState
from app.services.graph.edges import route_after_generation, route_after_validation  # noqa: F401  (reused unchanged)


def route_after_plan(state: AgentState) -> str:
    plan = state.get("research_plan") or {}
    if plan.get("needs_clarification") and not plan.get("preferred_sources"):
        return "clarify"
    if plan.get("preferred_sources"):
        return "agent"
    return "answer_generator"  # nothing to research (a greeting) or a wanted source isn't available: answer / say so directly


def route_after_agent(state: AgentState) -> str:
    return "finalize" if (state.get("next_action") or {}).get("action") == "answer" else "execute_tool"
