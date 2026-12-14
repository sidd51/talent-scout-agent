"""End-to-end graph tests with a fake LLM and fake jobs API: checks routing, the
interrupt/resume cycle, the broaden-and-retry loop and Send fan-out. No keys needed."""
import itertools

import pytest
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout import config, jobs_api, nodes
from scout.graph import build_graph
from scout.schemas import (BatchAnalysis, BriefDraft, ClarityAssessment, InsightDraft,
                           PostingExtraction, SearchPlan)

_ids = itertools.count()


class FakeStructured:
    def __init__(self, schema, tier="smart"):
        self.schema = schema

    def invoke(self, msgs):
        text = msgs[-1].content
        if self.schema is ClarityAssessment:
            vague = "Role: Engineer" in text and "Previous clarifications" not in text
            return ClarityAssessment(
                is_clear=not vague,
                questions=["Which kind of engineer: software, civil or mechanical?",
                           "Whole state of Texas or one city?"] if vague else [],
                interpreted_role="Software Engineer" if "Engineer" in text else "Data Analyst",
                interpreted_location="Texas" if "Texas" in text else "Bangalore",
                country_code="us" if "Texas" in text else "in",
            )
        if self.schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], location="Bangalore", broader_location="Karnataka",
                              country_code="in", max_days_old=30, target_postings=100, rationale="test")
        if self.schema is BatchAnalysis:
            import json
            items = json.loads(text)
            return BatchAnalysis(postings=[PostingExtraction(posting_id=i["posting_id"], relevant=True,
                                                             skills=["SQL", "Postgres"]) for i in items])
        if self.schema is BriefDraft:
            return BriefDraft(summary="s", insights=[InsightDraft(dimension="demand", statement="x", n_postings=999)] * 2
                              + [InsightDraft(dimension="skills", statement="SQL appears in most postings", n_postings=999)],
                              recommended_title="Data Analyst", title_rationale="r",
                              top_skills_for_jd=["SQL", "Made-up Skill"], hiring_outlook="Competitive",
                              outlook_reason="r")
        raise AssertionError(self.schema)


class NoToolCallsLLM:
    """Simulates a model that ignores tools -> exercises the deterministic fallback."""
    def invoke(self, msgs):
        from langchain_core.messages import AIMessage
        return AIMessage(content="I will not call tools")


def make_page(n):
    def fetch_page(country, page, params, max_attempts=4):
        if page > 1:
            return {"count": n, "results": []}
        return {"count": n, "results": [
            {"id": next(_ids), "title": "Data Analyst", "company": {"display_name": f"Co{i}"},
             "location": {"display_name": "Bangalore"}, "created": "2026-12-10T00:00:00Z",
             "description": "SQL and Postgres", "salary_min": 600000 + i * 10000, "salary_max": 800000,
             "salary_is_predicted": "0"} for i in range(n)]}
    return fetch_page


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(nodes, "structured", FakeStructured)
    monkeypatch.setattr(nodes, "tool_llm", lambda tools: NoToolCallsLLM())

    def use(n):
        monkeypatch.setattr(jobs_api, "fetch_page", make_page(n))
    return use


def cfg(t):
    return {"configurable": {"thread_id": t, "user_id": "u1"}}


def test_clear_request_goes_straight_through(fake):
    fake(80)
    app = build_graph()
    out = app.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg("a"))
    assert "__interrupt__" not in out
    b = out["brief"]
    assert b.stats.n_relevant == 80
    assert len(out["batch_results"]) == 2                    # 80 postings / 50 = 2 parallel batches
    assert all(i.n_postings <= 80 for i in b.insights)       # LLM's 999 clamped to real count
    assert b.recommendations.top_skills == ["SQL"]           # hallucinated skill dropped
    assert {s.name for s in b.stats.top_skills} == {"SQL", "PostgreSQL"}  # Postgres merged
    assert b.run_notes.clarifications == []
    assert b.insights[2].n_postings == 80                     # skills claim -> SQL's own count


def test_ambiguous_request_pauses_and_resumes(fake):
    fake(80)
    app = build_graph()
    out = app.invoke({"request": {"role": "Engineer", "location": "Texas"}}, cfg("b"))
    assert "__interrupt__" in out                            # paused
    payload = out["__interrupt__"][0].value
    assert payload["kind"] == "clarify" and len(payload["questions"]) == 2
    assert app.get_state(cfg("b")).next == ("clarify",)     # paused inside clarify

    out = app.invoke(Command(resume=["Software", "Whole state"]), cfg("b"))
    assert "brief" in out
    qa = out["brief"].run_notes.clarifications
    assert [x.answer for x in qa] == ["Software", "Whole state"]


def test_too_few_postings_broadens_at_most_twice(fake):
    fake(5)
    app = build_graph()
    out = app.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg("c"))
    assert out["fetch_retries"] == config.MAX_FETCH_RETRIES
    assert out["brief"].summary.startswith("Caveat")
    assert out["brief"].insights[0].confidence in ("Low", "Medium")


def test_zero_postings_does_not_crash(fake):
    fake(0)
    app = build_graph()
    out = app.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg("d"))
    assert out["brief"].stats.n_relevant == 0
    assert out["brief"].recommendations.salary_band.mid is None


def test_plan_approval_pause_and_edit(fake):
    fake(80)
    app = build_graph()
    out = app.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}, "auto_approve_plan": False}, cfg("e"))
    assert out["__interrupt__"][0].value["kind"] == "approve_plan"
    out = app.invoke(Command(resume={"plan": {"title_variants": ["BI Analyst", "Data Analyst"]}}), cfg("e"))
    assert out["plan"].title_variants == ["BI Analyst", "Data Analyst"]


def test_store_remembers_currency_across_runs(fake):
    fake(80)
    store = InMemoryStore()
    app = build_graph(store=store)
    app.invoke({"request": {"role": "Data Analyst", "location": "Bangalore", "currency": "INR"}}, cfg("f1"))
    out = app.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg("f2"))  # new thread
    assert out["request"].currency == "INR"
