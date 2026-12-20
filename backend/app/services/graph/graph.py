"""Assembles the research graph.

    START -> query_analysis -+-> clarify -> END
                             +-> document_retrieval --+
                             +-> web_research --------+--> context_combiner -> evidence_evaluator
                             +-> answer_generator (no source needed)             |
                                                                                 +-> additional_research -> (retrieval again)
                                                                                 +-> answer_generator -> citation_builder
                                                                                        -> final_validator -> END (or back once)
"""
from langgraph.graph import END, START, StateGraph

from app.services.graph.edges import (
    make_route_after_evaluation, route_after_additional, route_after_analysis, route_after_generation, route_after_validation,
)
from app.services.graph.nodes import GraphDeps, build_nodes
from app.services.graph.state import ResearchState


def build_research_graph(deps: GraphDeps, checkpointer=None):
    nodes = build_nodes(deps)
    g = StateGraph(ResearchState)
    for name, fn in nodes.items():
        g.add_node(name, fn)

    g.add_edge(START, "query_analysis")
    g.add_conditional_edges("query_analysis", route_after_analysis,
                            ["document_retrieval", "web_research", "clarify", "answer_generator"])
    g.add_edge("clarify", END)
    # each retrieval node feeds the combiner by its own edge, so the combiner runs once per round
    g.add_edge("document_retrieval", "context_combiner")
    g.add_edge("web_research", "context_combiner")
    g.add_edge("context_combiner", "evidence_evaluator")
    g.add_conditional_edges("evidence_evaluator", make_route_after_evaluation(deps.config), ["additional_research", "answer_generator"])
    g.add_conditional_edges("additional_research", route_after_additional, ["document_retrieval", "web_research", "answer_generator"])
    g.add_conditional_edges("answer_generator", route_after_generation, ["citation_builder", END])
    g.add_edge("citation_builder", "final_validator")
    g.add_conditional_edges("final_validator", route_after_validation, ["answer_generator", END])

    compiled = g.compile(checkpointer=checkpointer)
    compiled.step_timeout = deps.config.step_timeout_seconds
    return compiled
