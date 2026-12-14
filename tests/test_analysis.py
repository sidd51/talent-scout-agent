"""Unit tests for the deterministic layer (no network, no LLM)."""
from scout import analysis
from scout.schemas import BatchAnalysis, PostingExtraction


def P(i, title="Data Analyst", company="Acme", loc="Bangalore", lo=None, hi=None, pred=False, desc=""):
    return {"id": str(i), "title": title, "company": company, "location": loc, "created": "2026-12-10T00:00:00Z",
            "description": desc, "salary_min": lo, "salary_max": hi, "salary_is_predicted": pred, "url": "u"}


def test_dedupe_by_id_and_by_content():
    ps = [P(1), P(1), P(2), P(3, company="Other")]  # 2 is a syndicated copy of 1
    assert [p["id"] for p in analysis.dedupe(ps)] == ["1", "3"]


def test_skill_synonyms_merge():
    assert analysis.canonical_skill("Postgres") == analysis.canonical_skill("postgresql") == "PostgreSQL"
    assert analysis.canonical_skill("PowerBI") == "Power BI"
    assert analysis.canonical_skill("MS Excel") == "Excel"
    assert analysis.canonical_skill("business intelligence") == analysis.canonical_skill("Business Intelligence")
    assert analysis.canonical_skill("SAS") == "SAS"


def test_skills_counted_once_per_posting():
    ps = [P(1), P(2, company="B")]
    b = BatchAnalysis(postings=[
        PostingExtraction(posting_id="1", relevant=True, skills=["SQL", "sql", "Postgres", "PostgreSQL"]),
        PostingExtraction(posting_id="2", relevant=True, skills=["SQL"]),
    ])
    stats, _ = analysis.compute_stats(ps, [b], 2, "INR")
    counts = {s.name: s.count for s in stats.top_skills}
    assert counts == {"SQL": 2, "PostgreSQL": 1}


def test_salary_excludes_predicted_and_normalises_periods():
    ps = [
        P(1, lo=600000, hi=800000),          # annual INR
        P(2, lo=50000, hi=70000),            # monthly INR -> x12 = 720000
        P(3, lo=900000, hi=900000, pred=True),  # Adzuna estimate -> excluded
        P(4),                                # no salary
    ]
    s = analysis.salary_stats(ps, "INR")
    assert s.n_disclosed == 2 and s.n_predicted_excluded == 1 and s.n_monthly_converted == 1
    assert s.median == 710000
    assert s.disclosure_share == 0.5


def test_hourly_usd_annualised():
    annual, period = analysis.annualise(40, "USD")
    assert period == "hourly" and annual == 40 * 2080


def test_irrelevant_postings_excluded_from_stats():
    ps = [P(1), P(2, title="Data Entry Operator", company="B")]
    b = BatchAnalysis(postings=[PostingExtraction(posting_id="1", relevant=True),
                                PostingExtraction(posting_id="2", relevant=False)])
    stats, rel = analysis.compute_stats(ps, [b], 2, "INR")
    assert stats.n_relevant == 1 and [p["id"] for p in rel] == ["1"]


def test_confidence_thresholds():
    assert analysis.confidence_for(30, 100)[0] == "High"
    assert analysis.confidence_for(12, 100)[0] == "Medium"
    assert analysis.confidence_for(3, 100)[0] == "Low"


def test_title_relevance_filter():
    toks = analysis.core_tokens(["Senior Data Analyst", "Business Intelligence Analyst"])
    assert analysis.is_title_relevant("Data Analyst II", toks)
    assert not analysis.is_title_relevant("Senior Accountant", toks)
