"""Graph nodes and routing functions.

Contract: a node takes the current state and returns a dict of *updates* (only the keys it
changes). A router takes the state and returns the name of the next node (or a list of
Send objects for fan-out). Routers never modify state; all decisions live in routers.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_store
from langgraph.types import Send, interrupt
from pydantic import ValidationError

from . import analysis, config, prompts
from .config import structured, tool_llm
from .jobs_api import CURRENCY_BY_COUNTRY, search_jobs
from .render import render_markdown
from .schemas import (
    BatchAnalysis,
    BriefDraft,
    ClarityAssessment,
    HiringRequest,
    Insight,
    InsightDraft,
    MarketBrief,
    PostingExtraction,
    QA,
    Recommendations,
    RunNotes,
    SalaryBand,
    SearchPlan,
)
from .state import BatchInput, ScoutState

log = logging.getLogger("scout")


# =============================================================== Step 1: intake
def intake(state: ScoutState, config: RunnableConfig) -> dict:
    """Validate the request and apply/remember user preferences (long-term memory).

    The LangGraph Store is keyed by user_id, not thread_id, so preferences such as
    currency survive across separate runs (threads).
    """
    req = state["request"]
    if isinstance(req, dict):
        req = HiringRequest(**req)
    req = req.model_copy(update={"role": req.role.strip(), "location": req.location.strip()})

    notes: list[str] = []
    store = get_store()
    user_id = config.get("configurable", {}).get("user_id", "default")
    ns = ("preferences", user_id)
    if store is not None:
        item = store.get(ns, "defaults")
        prefs = item.value if item else {}
        for field in ("currency", "work_mode"):
            if getattr(req, field) is None and prefs.get(field):
                req = req.model_copy(update={field: prefs[field]})
                notes.append(f"Used remembered preference {field}={prefs[field]} for user '{user_id}'.")
        new_prefs = {**prefs, **{f: getattr(req, f) for f in ("currency", "work_mode") if getattr(req, f)}}
        if new_prefs != prefs:
            store.put(ns, "defaults", new_prefs)

    log.info("intake: %s", req.model_dump(exclude_none=True))
    return {"request": req, "clarify_rounds": 0, "fetch_retries": 0, "n_fetched": 0,
            "postings": [], "assumptions": notes}


# =================================================== Step 2: clarity + human pause
def assess_clarity(state: ScoutState) -> dict:
    req = state["request"]
    history = state.get("clarifications", [])
    lines = [
        f"Role: {req.role or '(missing)'}",
        f"Location: {req.location or '(missing)'}",
        f"Seniority: {req.seniority or 'not specified'}",
        f"Work mode: {req.work_mode or 'not specified'}",
        f"Notes: {req.notes or '-'}",
    ]
    if history:
        lines.append("\nPrevious clarifications (authoritative):")
        lines += [f"Q: {qa.question}\nA: {qa.answer}" for qa in history]
    rounds = state.get("clarify_rounds", 0)
    if rounds >= config.MAX_CLARIFY_ROUNDS:
        lines.append("\nNo more questions may be asked: choose the best interpretation and set is_clear=true.")

    result: ClarityAssessment = structured(ClarityAssessment).invoke(
        [SystemMessage(prompts.CLARITY_SYSTEM), HumanMessage("\n".join(lines))]
    )
    log.info("assess_clarity: clear=%s questions=%s", result.is_clear, result.questions)
    return {"clarity": result}


def route_after_clarity(state: ScoutState) -> str:
    """Decision 1: ask the user, or go ahead and plan."""
    c = state["clarity"]
    needs_input = (not c.is_clear) and bool(c.questions)
    if needs_input and state.get("clarify_rounds", 0) < config.MAX_CLARIFY_ROUNDS:
        return "clarify"
    return "plan_search"


def clarify(state: ScoutState) -> dict:
    """Pause the graph and ask the user.

    interrupt() saves the state via the checkpointer and stops. When the caller resumes
    with Command(resume=answers), this node runs again *from the top* and interrupt()
    returns the answers instead of pausing. That is why nothing with side effects
    happens before the interrupt() call.
    """
    c = state["clarity"]
    questions = c.questions[:3]
    answer = interrupt({"kind": "clarify", "questions": questions, "ambiguities": c.ambiguities})

    # Accept a list (one answer per question), a dict {question: answer}, or one free-text
    # string that answers all questions at once.
    if isinstance(answer, dict):
        pairs = [(q, str(answer.get(q, ""))) for q in questions]
    elif isinstance(answer, (list, tuple)):
        padded = [str(a) for a in answer] + [""] * len(questions)
        pairs = list(zip(questions, padded))
    else:
        pairs = [(" | ".join(questions), str(answer or ""))]
    qas = [QA(question=q, answer=(a.strip() or "(no answer)")) for q, a in pairs]
    log.info("clarify: %s", [qa.model_dump() for qa in qas])
    return {"clarifications": qas, "clarify_rounds": state.get("clarify_rounds", 0) + 1}


# ========================================================== Step 3: plan + fetch
def plan_search(state: ScoutState) -> dict:
    req, c = state["request"], state["clarity"]
    assumptions = list(c.assumptions)
    if not c.is_clear:
        assumptions.append(
            f"Request was still ambiguous after {state.get('clarify_rounds', 0)} clarification "
            f"round(s); proceeded with '{c.interpreted_role}' in '{c.interpreted_location or c.country_code.upper()}'."
        )
    msg = (
        f"Role: {c.interpreted_role}\nLocation: {c.interpreted_location}\n"
        f"Country code: {c.country_code}\nSeniority: {req.seniority or 'any'}\n"
        f"Work mode: {req.work_mode or 'any'}"
    )
    try:
        plan: SearchPlan = structured(SearchPlan).invoke(
            [SystemMessage(prompts.PLAN_SYSTEM), HumanMessage(msg)]
        )
    except Exception as e:  # deterministic fallback plan keeps the run alive
        log.warning("plan_search LLM failed: %s", e)
        plan = SearchPlan(
            title_variants=[c.interpreted_role], location=c.interpreted_location,
            broader_location="", country_code=c.country_code, max_days_old=30,
            target_postings=150, rationale="Fallback plan (planner LLM failed).",
        )
        assumptions.append("Planner LLM failed; used a single-title fallback plan.")

    local = CURRENCY_BY_COUNTRY.get(plan.country_code, "UNKNOWN")
    if req.currency and req.currency.upper() != local:
        assumptions.append(
            f"Salaries are reported in {local} as advertised; requested currency "
            f"{req.currency.upper()} is not converted (no reliable FX source)."
        )
    log.info("plan_search: %s", plan.model_dump())
    return {"plan": plan, "assumptions": assumptions}


def approve_plan(state: ScoutState) -> dict:
    """Optional second pause: the user approves or edits the plan before any API call."""
    if state.get("auto_approve_plan", True):
        return {}
    decision = interrupt({"kind": "approve_plan", "plan": state["plan"].model_dump()})
    if isinstance(decision, dict) and decision.get("plan"):
        try:
            edited = SearchPlan.model_validate({**state["plan"].model_dump(), **decision["plan"]})
            return {"plan": edited, "assumptions": ["Search plan edited by the user before fetching."]}
        except ValidationError as e:
            return {"errors": [f"Edited plan was invalid, kept the original: {e.errors()[0]['msg']}"]}
    return {}


def search_agent(state: ScoutState) -> dict:
    """The model decides which search_jobs calls to make (titles, sizes) from the plan."""
    plan, attempt = state["plan"], state.get("fetch_retries", 0)
    msgs = [
        SystemMessage(prompts.SEARCH_SYSTEM),
        HumanMessage(f"Search plan (attempt {attempt + 1}):\n{plan.model_dump_json(indent=2)}"),
    ]
    ai = None
    try:
        ai = tool_llm([search_jobs]).invoke(msgs)
    except Exception as e:
        log.warning("search_agent LLM failed: %s", e)

    calls = []
    for tc in (ai.tool_calls if ai else []):
        if tc["name"] != "search_jobs":
            continue
        args = dict(tc["args"])
        args["country_code"] = plan.country_code  # guardrail: never search the wrong country
        calls.append({**tc, "args": args})

    notes = []
    if not calls:  # deterministic fallback: one call per title variant
        notes.append(f"Search attempt {attempt + 1}: model made no tool calls; used one call per title variant.")
        per = max(50, min(150, plan.target_postings // len(plan.title_variants)))
        calls = [
            {"name": "search_jobs", "id": f"fallback-{attempt}-{i}", "type": "tool_call",
             "args": {"title": t, "country_code": plan.country_code, "location": plan.location,
                      "max_days_old": plan.max_days_old, "max_results": per}}
            for i, t in enumerate(plan.title_variants)
        ]
    log.info("search_agent: %s", [c["args"] for c in calls])
    return {"messages": [AIMessage(content="", tool_calls=calls)], "assumptions": notes}


def collect_postings(state: ScoutState) -> dict:
    """Read the artifacts of the ToolMessages from the latest tool turn, dedupe, filter."""
    msgs = state.get("messages", [])
    new_tool_msgs: list[ToolMessage] = []
    for m in reversed(msgs):
        if not isinstance(m, ToolMessage):
            break
        new_tool_msgs.append(m)
    ai = next((m for m in reversed(msgs) if isinstance(m, AIMessage)), None)
    args_by_id = {tc["id"]: tc["args"] for tc in (ai.tool_calls if ai else [])}

    raw, searches, errors = [], [], []
    attempt = state.get("fetch_retries", 0)
    for m in reversed(new_tool_msgs):
        arts = m.artifact or []
        raw += arts
        searches.append({"attempt": attempt + 1, "args": args_by_id.get(m.tool_call_id, {}),
                         "returned": len(arts), "result": str(m.content)[:200]})
        if str(m.content).startswith(("ERROR", "Error")):
            errors.append(str(m.content)[:300])

    plan = state["plan"]
    tokens = analysis.core_tokens(plan.title_variants)
    merged = analysis.dedupe(state.get("postings", []) + raw)
    relevant = [p for p in merged if analysis.is_title_relevant(p["title"], tokens)]
    relevant.sort(key=lambda p: p.get("created") or "", reverse=True)  # freshest first
    n_found, notes = len(relevant), []
    if n_found > config.MAX_POSTINGS:
        # Evenly spaced sample across the date-sorted list, NOT the freshest N: keeping only
        # the newest postings would inflate the "posted in the last 7 days" share.
        step = n_found / config.MAX_POSTINGS
        relevant = [relevant[int(i * step)] for i in range(config.MAX_POSTINGS)]
        notes.append(f"{n_found} unique on-title postings found; analysed an evenly spaced sample "
                     f"of {config.MAX_POSTINGS} across the date range (cap for API quota and LLM cost).")

    log.info("collect_postings: raw=%d unique+relevant=%d", len(raw), len(relevant))
    return {"postings": relevant, "n_found": n_found, "n_fetched": state.get("n_fetched", 0) + len(raw),
            "searches": searches, "errors": errors, "assumptions": notes}


def route_after_collect(state: ScoutState):
    """Decision 2: enough postings? If not, broaden (max 2 times). If yes, fan out."""
    postings = state.get("postings", [])
    if len(postings) < config.MIN_RELEVANT_POSTINGS and state.get("fetch_retries", 0) < config.MAX_FETCH_RETRIES:
        return "broaden_search"
    if not postings:
        return "compute_stats"
    # Map step: one analyse_batch task per chunk, run in parallel via Send.
    role = state["clarity"].interpreted_role
    size = config.BATCH_SIZE
    return [
        Send("analyse_batch", {"batch_id": i // size, "postings": postings[i: i + size], "role": role})
        for i in range(0, len(postings), size)
    ]


def broaden_search(state: ScoutState) -> dict:
    """Deterministic broadening ladder, so behaviour is predictable and explainable.

    Retry 1: widen the date range and add the plain base title.
    Retry 2: widen the location (city -> region/country) and use the maximum date range.
    """
    retries = state.get("fetch_retries", 0) + 1
    plan = state["plan"]
    n = len(state.get("postings", []))
    if retries == 1:
        titles = list(plan.title_variants)
        base = state["clarity"].interpreted_role
        if base.lower() not in [t.lower() for t in titles]:
            titles = (titles + [base])[-4:] if len(titles) >= 4 else titles + [base]
        new = plan.model_copy(update={"max_days_old": min(90, max(60, plan.max_days_old * 2)),
                                      "title_variants": titles})
        what = f"date range {plan.max_days_old}->{new.max_days_old} days, titles {titles}"
    else:
        wider = plan.broader_location if plan.broader_location != plan.location else ""
        new = plan.model_copy(update={"location": wider, "max_days_old": 90})
        what = f"location '{plan.location}' -> '{wider or plan.country_code.upper() + ' (whole country)'}', 90 days"
    note = f"Only {n} relevant postings; broadened search (retry {retries}/{config.MAX_FETCH_RETRIES}): {what}."
    log.info("broaden_search: %s", note)
    return {"plan": new, "fetch_retries": retries, "assumptions": [note]}


# ================================================================ Step 4: analyse
def analyse_batch(inp: BatchInput) -> dict:
    """Worker: LLM extracts per-posting facts for one batch. Runs in parallel with others."""
    postings = inp["postings"]
    payload = [
        {"posting_id": p["id"], "title": p["title"], "company": p["company"],
         "description": p["description"][:500]}
        for p in postings
    ]
    ids = {p["id"] for p in postings}
    try:
        res: BatchAnalysis = structured(BatchAnalysis, tier="fast").invoke([
            SystemMessage(prompts.ANALYSE_SYSTEM.format(role=inp["role"])),
            HumanMessage(json.dumps(payload, ensure_ascii=False)),
        ])
        res = BatchAnalysis(postings=[e for e in res.postings if e.posting_id in ids])
        errors = []
        missing = len(ids) - len(res.postings)
        if missing:
            errors.append(f"Batch {inp['batch_id']}: LLM skipped {missing} postings; keyword fallback used for them.")
    except Exception as e:
        log.warning("analyse_batch %s failed: %s", inp["batch_id"], e)
        res = BatchAnalysis(postings=[
            PostingExtraction(posting_id=p["id"], relevant=True,
                              skills=analysis.keyword_skills(p["title"] + " " + p["description"]))
            for p in postings
        ])
        errors = [f"Batch {inp['batch_id']}: LLM analysis failed ({type(e).__name__}); used keyword-based skill extraction."]
    log.info("analyse_batch %s: %d postings", inp["batch_id"], len(res.postings))
    return {"batch_results": [res], "errors": errors}


def compute_stats(state: ScoutState) -> dict:
    """Reduce step: merge all batch results and compute every number deterministically."""
    plan = state["plan"]
    currency = CURRENCY_BY_COUNTRY.get(plan.country_code, "UNKNOWN")
    stats, relevant = analysis.compute_stats(
        state.get("postings", []), state.get("batch_results", []),
        state.get("n_fetched", 0), currency, n_found=state.get("n_found", 0),
    )
    log.info("compute_stats: relevant=%d salary_n=%d", stats.n_relevant, stats.salary.n_disclosed)
    return {"stats": stats}


# =================================================================== Step 5: brief
def _fallback_draft(stats, role: str) -> BriefDraft:
    skills = [s.name for s in stats.top_skills[:5]] or [role]
    n = stats.n_relevant
    return BriefDraft(
        summary=f"{n} relevant postings were found for {role}. The writing model was unavailable, "
                "so this brief lists the computed statistics without narrative.",
        insights=[
            InsightDraft(dimension="demand", statement=f"{n} relevant postings from {stats.n_employers} employers.", n_postings=n),
            InsightDraft(dimension="compensation", statement=f"{stats.salary.n_disclosed} postings disclose pay; median {stats.salary.median} {stats.salary.currency}.", n_postings=stats.salary.n_disclosed),
            InsightDraft(dimension="skills", statement="Most requested: " + ", ".join(skills), n_postings=n),
        ],
        recommended_title=role, title_rationale="Fallback: requested role title.",
        top_skills_for_jd=skills, hiring_outlook="Competitive",
        outlook_reason="Default outlook; the writing model was unavailable.",
    )


def write_brief(state: ScoutState) -> dict:
    """Structured output: the LLM writes the narrative; code attaches numbers and confidence."""
    stats, plan, c, req = state["stats"], state["plan"], state["clarity"], state["request"]
    role, where = c.interpreted_role, (c.interpreted_location or plan.country_code.upper())
    assumptions = list(dict.fromkeys(state.get("assumptions", [])))  # de-dup, keep order
    errors = list(state.get("errors", []))

    if stats.n_relevant == 0:
        draft = BriefDraft(
            summary=f"No relevant postings for {role} in {where} were found, even after broadening "
                    "the search. There is not enough evidence for a market view.",
            insights=[InsightDraft(dimension="demand", statement="Zero relevant postings found in the searched window.", n_postings=0)] * 3,
            recommended_title=role, title_rationale="No postings to compare titles against.",
            top_skills_for_jd=[role], hiring_outlook="Hard to fill",
            outlook_reason="No advertised demand found; either a very niche role or a data gap. Verify manually.",
        )
    else:
        context = {
            "role": role, "location": where, "seniority": req.seniority,
            "statistics": stats.model_dump(exclude={"sample_postings"}),
            "search": {"title_variants": plan.title_variants, "days": plan.max_days_old,
                       "broadening_retries_used": state.get("fetch_retries", 0)},
            "assumptions": assumptions,
        }
        try:
            draft = structured(BriefDraft).invoke([
                SystemMessage(prompts.BRIEF_SYSTEM),
                HumanMessage(json.dumps(context, ensure_ascii=False, default=str)),
            ])
        except Exception as e:
            log.warning("write_brief LLM failed: %s", e)
            errors.append(f"Brief writer failed ({type(e).__name__}); used template brief.")
            draft = _fallback_draft(stats, role)

    # ---- post-process: code, not the model, decides confidence and numbers ----
    total = stats.n_relevant
    insights = []
    for d in draft.insights[:7]:
        n = max(0, min(d.n_postings, total))
        # A claim can never rest on more postings than hold evidence for its dimension.
        if d.dimension == "compensation":
            n = min(n, stats.salary.n_disclosed)
        elif d.dimension == "skills":
            # Evidence for "Java appears in 26 postings" is 26, not the denominator. Models
            # sometimes report the denominator, so take the count of the strongest skill the
            # statement actually names.
            named = [k.count for k in stats.top_skills
                     if re.search(rf"(?<![\w]){re.escape(k.name.lower())}(?![\w])", d.statement.lower())]
            n = min(max(named), stats.n_with_skills) if named else min(n, stats.n_with_skills)
        conf, why = analysis.confidence_for(n, total)
        insights.append(Insight(dimension=d.dimension, statement=d.statement, n_postings=n,
                                confidence=conf, confidence_reason=why))
    if total == 0:
        insights = insights[:1]

    known = {s.name.lower(): s.name for s in stats.top_skills}
    top_skills = [known[s.lower()] for s in draft.top_skills_for_jd if s.lower() in known]
    if not top_skills:
        top_skills = [s.name for s in stats.top_skills[:5]]

    sal = stats.salary
    band = SalaryBand(
        currency=sal.currency, period="annual", low=sal.p25, mid=sal.median, high=sal.p75,
        basis=(f"Middle 50% of {sal.n_disclosed} postings with employer-disclosed pay"
               if sal.n_disclosed >= 4 else
               f"Range of only {sal.n_disclosed} postings with disclosed pay; directional only"
               if sal.n_disclosed else "No employer-disclosed salaries found"),
    )

    summary = draft.summary
    if 0 < total < config.MIN_RELEVANT_POSTINGS:
        summary = (f"Caveat: only {total} relevant postings were found even after "
                   f"{state.get('fetch_retries', 0)} broadened search(es); treat this as directional. ") + summary

    brief = MarketBrief(
        role=role, location=where,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        summary=summary, insights=insights,
        recommendations=Recommendations(job_title=draft.recommended_title,
                                        title_rationale=draft.title_rationale,
                                        salary_band=band, top_skills=top_skills),
        hiring_outlook=draft.hiring_outlook, outlook_reason=draft.outlook_reason,
        stats=stats,
        run_notes=RunNotes(
            clarifications=state.get("clarifications", []), plan=plan,
            searches=state.get("searches", []),
            fetch_retries_used=state.get("fetch_retries", 0),
            postings_fetched=state.get("n_fetched", 0), postings_analysed=total,
            assumptions=assumptions, errors=errors,
        ),
    )
    return {"brief": brief, "brief_markdown": render_markdown(brief)}
