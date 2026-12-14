"""Graph wiring. Read this file top to bottom alongside the diagram in the README."""
from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.memory import InMemoryStore

from . import nodes
from .jobs_api import search_jobs
from . import schemas
from .state import ScoutState

# The checkpointer serialises state between steps (that is how a pause survives).
# Our Pydantic models must be explicitly allowed to be deserialised from checkpoints.
_ALLOWED = [("scout.schemas", n) for n, o in vars(schemas).items()
            if isinstance(o, type) and issubclass(o, schemas.BaseModel) and o.__module__ == "scout.schemas"]


def make_checkpointer():
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED))


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)

    # ---- nodes --------------------------------------------------------------
    g.add_node("intake", nodes.intake)
    g.add_node("assess_clarity", nodes.assess_clarity)
    g.add_node("clarify", nodes.clarify)                  # interrupt #1 (human-in-the-loop)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("approve_plan", nodes.approve_plan)        # interrupt #2 (optional)
    g.add_node("search_agent", nodes.search_agent)        # LLM with bound @tool
    g.add_node("tools", ToolNode([search_jobs], handle_tool_errors=True))
    g.add_node("collect_postings", nodes.collect_postings)
    g.add_node("broaden_search", nodes.broaden_search)
    g.add_node("analyse_batch", nodes.analyse_batch)      # fanned out with Send
    g.add_node("compute_stats", nodes.compute_stats)
    g.add_node("write_brief", nodes.write_brief)

    # ---- edges --------------------------------------------------------------
    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_clarity")
    # Decision 1: request clear? -> plan, else pause and ask
    g.add_conditional_edges("assess_clarity", nodes.route_after_clarity, ["clarify", "plan_search"])
    g.add_edge("clarify", "assess_clarity")               # re-assess with the answers
    g.add_edge("plan_search", "approve_plan")
    g.add_edge("approve_plan", "search_agent")
    g.add_edge("search_agent", "tools")
    g.add_edge("tools", "collect_postings")
    # Decision 2: enough postings? -> fan out to analysis, else broaden (max 2)
    g.add_conditional_edges(
        "collect_postings", nodes.route_after_collect,
        ["broaden_search", "analyse_batch", "compute_stats"],
    )
    g.add_edge("broaden_search", "search_agent")
    g.add_edge("analyse_batch", "compute_stats")          # fan-in: waits for all batches
    g.add_edge("compute_stats", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(
        checkpointer=checkpointer or make_checkpointer(),     # needed for interrupt/resume
        store=store if store is not None else InMemoryStore(),  # long-term user preferences
    )
