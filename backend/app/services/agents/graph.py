"""Assembles the agentic research graph.

    START -> plan -+-> clarify -> END
                   +-> answer_generator                    (no sources needed / available)
                   +-> agent <--------------------------------------------------+
                         |  chooses the next action                              |
                         +-> execute_tool -> evaluate ---------------------------+   (loop, bounded)
                         +-> finalize -> answer_generator -> citation_builder -> final_validator -> END (or back once)
"""
from langgraph.graph import END, START, StateGraph

from app.services.agents.edges import route_after_agent, route_after_generation, route_after_plan, route_after_validation
from app.services.agents.nodes import AgentDeps, build_agent_nodes
from app.services.agents.state import AgentState


def build_agent_graph(deps: AgentDeps, checkpointer=None):
    nodes = build_agent_nodes(deps)
    g = StateGraph(AgentState)
    for name, fn in nodes.items():
        g.add_node(name, fn, input_schema=AgentState)  # the reused Phase 5 nodes are typed with the smaller ResearchState
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route_after_plan, ["clarify", "agent", "answer_generator"])
    g.add_edge("clarify", END)
    g.add_conditional_edges("agent", route_after_agent, ["execute_tool", "finalize"])
    g.add_edge("execute_tool", "evaluate")
    g.add_edge("evaluate", "agent")
    g.add_edge("finalize", "answer_generator")
    g.add_conditional_edges("answer_generator", route_after_generation, ["citation_builder", END])
    g.add_edge("citation_builder", "final_validator")
    g.add_conditional_edges("final_validator", route_after_validation, ["answer_generator", END])
    compiled = g.compile(checkpointer=checkpointer)
    compiled.step_timeout = deps.config.step_timeout_seconds
    return compiled
