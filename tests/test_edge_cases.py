"""Edge cases from the spec (Step 6), each proven without network or LLM."""
import httpx
import pytest
from langgraph.types import Command

from scout import analysis, config, jobs_api, nodes
from scout.graph import build_graph
from scout.schemas import ClarityAssessment
from tests.test_graph import FakeStructured, NoToolCallsLLM, make_page


# ---- 1. More than 200 postings -> capped, batched, fanned out with Send --------
def test_more_than_200_postings_are_batched():
    postings = [{"id": str(i), "title": "Data Analyst", "created": "2026-12-10"} for i in range(260)]
    state = {"postings": postings, "fetch_retries": 0,
             "clarity": ClarityAssessment(is_clear=True, interpreted_role="Data Analyst",
                                          interpreted_location="Bangalore", country_code="in")}
    sends = nodes.route_after_collect(state)
    assert len(sends) == 6                                   # 260 / 50 -> 6 parallel batches
    assert all(len(s.arg["postings"]) <= config.BATCH_SIZE for s in sends)
    assert sum(len(s.arg["postings"]) for s in sends) == 260  # nothing lost


def test_postings_capped_at_max(monkeypatch):
    raw = [{"id": str(i), "title": "Data Analyst", "company": f"C{i}", "location": "X",
            "created": f"2026-12-{i % 28 + 1:02d}"} for i in range(400)]
    from langchain_core.messages import AIMessage, ToolMessage
    from scout.schemas import SearchPlan
    state = {"messages": [AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {}, "id": "1"}]),
                          ToolMessage(content="ok", tool_call_id="1", artifact=raw)],
             "plan": SearchPlan(title_variants=["Data Analyst"], location="", broader_location="",
                                country_code="in", max_days_old=30, target_postings=300, rationale="")}
    out = nodes.collect_postings(state)
    assert len(out["postings"]) == config.MAX_POSTINGS and out["n_fetched"] == 400


# ---- 2. Vague answer to a clarifying question -> bounded, proceeds with assumption -
class AlwaysVague(FakeStructured):
    def invoke(self, msgs):
        if self.schema is ClarityAssessment:
            return ClarityAssessment(is_clear=False, questions=["Which engineer?"],
                                     interpreted_role="Software Engineer", interpreted_location="Texas",
                                     country_code="us", assumptions=["Assumed software engineering."])
        return super().invoke(msgs)


def test_vague_answers_do_not_loop_forever(monkeypatch):
    monkeypatch.setattr(nodes, "structured", AlwaysVague)
    monkeypatch.setattr(nodes, "tool_llm", lambda t: NoToolCallsLLM())
    monkeypatch.setattr(jobs_api, "fetch_page", make_page(60))
    app, cfg = build_graph(), {"configurable": {"thread_id": "v"}}
    out = app.invoke({"request": {"role": "Engineer", "location": "Texas"}}, cfg)
    rounds = 0
    while "__interrupt__" in out:
        rounds += 1
        out = app.invoke(Command(resume=["idk"]), cfg)     # user keeps being vague
    assert rounds == config.MAX_CLARIFY_ROUNDS
    notes = out["brief"].run_notes
    assert any("still ambiguous" in a for a in notes.assumptions)
    assert [qa.answer for qa in notes.clarifications] == ["idk", "idk"]



# ---- 3. Missing / inconsistent salary -----------------------------------------
def test_mixed_salary_periods_and_missing():
    ps = [{"salary_min": 30, "salary_max": 40},           # hourly USD -> 72,800/yr
          {"salary_min": 90000, "salary_max": 110000},    # annual
          {"salary_min": None, "salary_max": 80000},      # only max given
          {"salary_min": None, "salary_max": None},       # no salary at all
          {"salary_min": 5, "salary_max": 5}]             # hourly 5 -> 10,400 -> implausible, dropped
    s = analysis.salary_stats(ps, "USD")
    assert s.n_disclosed == 3 and s.n_hourly_converted == 1 and s.n_outliers_dropped == 1
    assert s.median == 80000


def test_no_salary_anywhere():
    s = analysis.salary_stats([{"salary_min": None, "salary_max": None}] * 5, "INR")
    assert s.n_disclosed == 0 and s.median is None and s.disclosure_share == 0


# ---- 4. Jobs API rate limits, timeouts, errors --------------------------------
@pytest.fixture
def creds(monkeypatch):
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "x")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "y")
    monkeypatch.setattr(config, "USE_CACHE", False)
    monkeypatch.setattr(jobs_api.time, "sleep", lambda s: None)  # skip real backoff waits


def test_rate_limit_is_retried_then_succeeds(creds, monkeypatch):
    calls = []

    def fake_get(url, params, timeout):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(429, text="Too many requests")
        return httpx.Response(200, json={"count": 1, "results": [{"id": 1, "title": "Data Analyst"}]})
    monkeypatch.setattr(jobs_api.httpx, "get", fake_get)
    msg = jobs_api.search_jobs.invoke({"type": "tool_call", "id": "1", "name": "search_jobs",
                                       "args": {"title": "Data Analyst", "country_code": "in"}})
    assert len(calls) == 3 and len(msg.artifact) == 1


def test_timeout_returns_error_not_exception(creds, monkeypatch):
    def boom(*a, **k):
        raise httpx.ReadTimeout("slow")
    monkeypatch.setattr(jobs_api.httpx, "get", boom)
    msg = jobs_api.search_jobs.invoke({"type": "tool_call", "id": "1", "name": "search_jobs",
                                       "args": {"title": "Data Analyst", "country_code": "in"}})
    assert msg.content.startswith("ERROR") and msg.artifact == []


def test_auth_error_fails_fast(creds, monkeypatch):
    calls = []
    monkeypatch.setattr(jobs_api.httpx, "get",
                        lambda *a, **k: calls.append(1) or httpx.Response(401, text="bad key"))
    msg = jobs_api.search_jobs.invoke({"type": "tool_call", "id": "1", "name": "search_jobs",
                                       "args": {"title": "x", "country_code": "in"}})
    assert len(calls) == 1 and "401" in msg.content         # no pointless retries on 4xx


def test_api_down_whole_run_still_produces_brief(monkeypatch):
    monkeypatch.setattr(nodes, "structured", FakeStructured)
    monkeypatch.setattr(nodes, "tool_llm", lambda t: NoToolCallsLLM())

    def down(*a, **k):
        raise jobs_api.JobsAPIError("HTTP 503")
    monkeypatch.setattr(jobs_api, "fetch_page", down)
    out = build_graph().invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}},
                               {"configurable": {"thread_id": "down"}})
    b = out["brief"]
    assert b.stats.n_relevant == 0 and any("503" in e for e in b.run_notes.errors)


# ---- 5. LLM failure in a batch -> keyword fallback --------------------------------
def test_batch_llm_failure_uses_keyword_fallback(monkeypatch):
    class Broken:
        def __init__(self, s): pass
        def invoke(self, m): raise ValueError("malformed JSON")
    monkeypatch.setattr(nodes, "structured", lambda s, tier="smart": Broken(s))
    out = nodes.analyse_batch({"batch_id": 0, "role": "Data Analyst", "postings": [
        {"id": "1", "title": "Data Analyst", "company": "A", "description": "Need SQL and Power BI"}]})
    assert out["batch_results"][0].postings[0].skills == ["Power BI", "SQL"]
    assert "keyword" in out["errors"][0]


# ---- 6. Persistent Store really persists across separate app instances ---------
def test_sqlite_store_persists_preferences(monkeypatch, tmp_path):
    from scout import runner
    from tests.test_graph import FakeStructured, NoToolCallsLLM, make_page
    monkeypatch.setattr(runner, "MEMORY_DB", tmp_path / "mem.sqlite")
    monkeypatch.setattr(nodes, "structured", FakeStructured)
    monkeypatch.setattr(nodes, "tool_llm", lambda t: NoToolCallsLLM())
    monkeypatch.setattr(jobs_api, "fetch_page", make_page(40))
    req = {"role": "Data Analyst", "location": "Bangalore"}
    app1 = runner.make_app()
    runner.start(app1, runner.new_config("alice"), {**req, "currency": "INR"})
    app2 = runner.make_app()                                 # simulates a fresh process
    out = runner.start(app2, runner.new_config("alice"), req)
    assert out["request"].currency == "INR"


def test_cap_samples_evenly_not_freshest():
    from langchain_core.messages import AIMessage, ToolMessage
    from scout.schemas import SearchPlan
    raw = [{"id": str(i), "title": "Data Analyst", "company": f"C{i}", "location": "X",
            "created": f"2026-{i // 28 % 12 + 1:02d}-{i % 28 + 1:02d}"} for i in range(600)]
    state = {"messages": [AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {}, "id": "1"}]),
                          ToolMessage(content="ok", tool_call_id="1", artifact=raw)],
             "plan": SearchPlan(title_variants=["Data Analyst"], location="", broader_location="",
                                country_code="in", max_days_old=30, target_postings=300, rationale="")}
    out = nodes.collect_postings(state)
    dates = sorted(p["created"] for p in out["postings"])
    assert out["n_found"] == 600 and len(out["postings"]) == 300
    assert dates[0][:7] == "2026-01" and dates[-1][:7] == "2026-12"   # spans the whole range


def test_posting_urls_have_no_account_identifiers():
    job = {"id": 1, "title": "x", "redirect_url": "https://www.adzuna.in/details/1?utm_medium=api&utm_source=abc123"}
    assert jobs_api._slim(job, "in")["url"] == "https://www.adzuna.in/details/1"
    us = "https://www.adzuna.com/land/ad/9?se=abc&utm_medium=api&utm_source=abc123&v=XYZ"
    assert jobs_api._clean_url(us) == "https://www.adzuna.com/land/ad/9?se=abc&v=XYZ"
