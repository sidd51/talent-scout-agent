"""The typed graph state.

Every node receives the full state and returns a *partial* dict of updates. For most keys
an update overwrites the old value. Keys annotated with a reducer (operator.add,
add_messages) are *merged* instead: that is what lets several parallel analyse_batch
nodes each append their result without overwriting each other, and lets logs grow across
retries.
"""
from __future__ import annotations

import operator
from typing import Annotated, Optional

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from .schemas import (
    BatchAnalysis,
    ClarityAssessment,
    HiringRequest,
    MarketBrief,
    MarketStats,
    QA,
    SearchPlan,
)


class ScoutState(TypedDict, total=False):
    # --- Step 1: intake ------------------------------------------------------------
    request: HiringRequest              # role, location + optional seniority/work mode/currency
    auto_approve_plan: bool             # True = skip the plan-approval pause (CLI/batch runs)

    # --- Step 2: clarification (human-in-the-loop) ---------------------------------
    clarity: ClarityAssessment          # latest LLM judgement: clear? questions? interpretation
    clarify_rounds: int                 # how many times we have paused to ask (capped)
    clarifications: Annotated[list[QA], operator.add]   # every question + the user's answer
    assumptions: Annotated[list[str], operator.add]     # anything we assumed, shown in run notes

    # --- Step 3: plan + fetch ------------------------------------------------------
    plan: SearchPlan                    # title variants, location, date range, target size
    messages: Annotated[list[AnyMessage], add_messages]  # tool-calling turns (AI tool calls + ToolMessages)
    postings: list[dict]                # deduplicated, title-relevant postings so far
    n_fetched: int                      # raw postings returned by the API (before dedupe)
    n_found: int                        # unique on-title postings before the sampling cap
    searches: Annotated[list[dict], operator.add]  # log of every API call: query, count, error
    fetch_retries: int                  # how many times we broadened (max 2)
    errors: Annotated[list[str], operator.add]     # non-fatal errors, surfaced in run notes

    # --- Step 4: analysis ----------------------------------------------------------
    batch_results: Annotated[list[BatchAnalysis], operator.add]  # one per parallel batch
    stats: MarketStats                  # deterministic numbers computed in Python

    # --- Step 5: output ------------------------------------------------------------
    brief: MarketBrief
    brief_markdown: str


class BatchInput(TypedDict):
    """Private input for one analyse_batch worker, sent via Send()."""

    batch_id: int
    postings: list[dict]
    role: str
