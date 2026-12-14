"""Deterministic analysis: everything that produces a number lives here, not in the LLM.

The LLM is good at reading messy text (which skills does this ad ask for?) and bad at
arithmetic. So the LLM extracts per-posting facts and this module computes every count,
share, median and percentile from them. These functions are pure, so they are easy to test.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Iterable, Optional

from . import config
from .schemas import (
    BatchAnalysis,
    CountItem,
    MarketStats,
    PostingExtraction,
    SalaryStats,
)

# --------------------------------------------------------------------------- dedupe
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def dedupe(postings: Iterable[dict]) -> list[dict]:
    """Remove duplicates by Adzuna id AND by (title, company, location).

    The same job is often syndicated by several boards under different ids, so id alone
    is not enough.
    """
    seen_ids, seen_keys, out = set(), set(), []
    for p in postings:
        key = (_norm(p["title"]), _norm(p["company"]), _norm(p["location"]))
        if p["id"] in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p["id"])
        seen_keys.add(key)
        out.append(p)
    return out


# ----------------------------------------------------------------------- relevance
_GENERIC = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "head", "associate",
    "assistant", "i", "ii", "iii", "iv", "of", "and", "the", "a", "an", "for", "in",
    "remote", "hybrid", "trainee", "intern", "entry", "level", "mid", "level",
}


def core_tokens(titles: Iterable[str]) -> set[str]:
    toks = set()
    for t in titles:
        toks |= {w for w in _norm(t).split() if w not in _GENERIC and len(w) > 1}
    return toks


def is_title_relevant(title: str, tokens: set[str]) -> bool:
    """Cheap pre-filter: posting title must share a meaningful word with a target title.

    The LLM makes the finer relevance call later; this just stops obviously off-target
    results counting towards the "enough postings?" decision.
    """
    return bool(set(_norm(title).split()) & tokens)


# ------------------------------------------------------------------------- salary
# Per-currency thresholds to detect the pay period of a figure.
# (below hourly_max -> hourly; below monthly_max -> monthly; else annual)
_PERIOD_RULES = {
    "INR": (1_000, 100_000),
    "USD": (300, 0), "GBP": (300, 0), "EUR": (300, 0), "CAD": (300, 0),
    "AUD": (300, 0), "NZD": (300, 0), "SGD": (300, 12_000), "CHF": (300, 0),
}
_HOURS_PER_YEAR = 2080
# Plausible annual band per currency; anything outside is dropped as a data error.
_PLAUSIBLE = {"INR": (100_000, 50_000_000), "USD": (15_000, 1_000_000)}


def annualise(value: float, currency: str) -> tuple[Optional[float], str]:
    hourly_max, monthly_max = _PERIOD_RULES.get(currency, (300, 0))
    if value <= 0:
        return None, "invalid"
    if value < hourly_max:
        if currency == "INR":  # sub-1000 INR is not a plausible hourly/monthly/annual pay
            return None, "invalid"
        return value * _HOURS_PER_YEAR, "hourly"
    if monthly_max and value < monthly_max:
        return value * 12, "monthly"
    return value, "annual"


def salary_stats(postings: list[dict], currency: str) -> SalaryStats:
    """Median and middle 50% of *disclosed* annual salaries.

    - Adzuna's predicted salaries are excluded: they are Adzuna's model, not the employer.
    - A posting contributes one value: midpoint of min/max (or whichever exists).
    - Hourly/monthly figures are converted to annual (assumption, reported in run notes).
    """
    values, hourly, monthly, predicted, outliers = [], 0, 0, 0, 0
    for p in postings:
        lo, hi = p.get("salary_min"), p.get("salary_max")
        if lo is None and hi is None:
            continue
        if p.get("salary_is_predicted"):
            predicted += 1
            continue
        mid = ((lo or hi) + (hi or lo)) / 2
        annual, period = annualise(float(mid), currency)
        if annual is None:
            outliers += 1
            continue
        lo_ok, hi_ok = _PLAUSIBLE.get(currency, (0, float("inf")))
        if not lo_ok <= annual <= hi_ok:
            outliers += 1
            continue
        hourly += period == "hourly"
        monthly += period == "monthly"
        values.append(annual)

    n = len(postings) or 1
    s = SalaryStats(
        currency=currency,
        n_disclosed=len(values),
        disclosure_share=round(len(values) / n, 3),
        n_hourly_converted=hourly,
        n_monthly_converted=monthly,
        n_predicted_excluded=predicted,
        n_outliers_dropped=outliers,
    )
    if values:
        s.median = round(statistics.median(values), -2)
        if len(values) >= 4:
            q = statistics.quantiles(values, n=4, method="inclusive")
            s.p25, s.p75 = round(q[0], -2), round(q[2], -2)
        else:  # too few points for quartiles; report the range instead
            s.p25, s.p75 = round(min(values), -2), round(max(values), -2)
    return s


# -------------------------------------------------------------------------- skills
# Spelling variants -> canonical name. Lookup key is the normalised string.
SKILL_SYNONYMS = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "ms sql": "SQL Server", "mssql": "SQL Server", "sql server": "SQL Server",
    "mysql": "MySQL", "sql": "SQL", "nosql": "NoSQL", "mongo": "MongoDB", "mongodb": "MongoDB",
    "excel": "Excel", "ms excel": "Excel", "microsoft excel": "Excel", "advanced excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "ms power bi": "Power BI",
    "tableau": "Tableau", "looker": "Looker", "looker studio": "Looker Studio",
    "python": "Python", "python3": "Python", "r": "R", "r programming": "R",
    "js": "JavaScript", "javascript": "JavaScript", "typescript": "TypeScript", "ts": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "node js": "Node.js",
    "react": "React", "reactjs": "React", "react js": "React",
    "aws": "AWS", "amazon web services": "AWS", "gcp": "GCP", "google cloud": "GCP",
    "google cloud platform": "GCP", "azure": "Azure", "microsoft azure": "Azure",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "ai": "AI", "artificial intelligence": "AI", "genai": "Generative AI",
    "generative ai": "Generative AI", "llm": "LLMs", "llms": "LLMs",
    "large language models": "LLMs", "nlp": "NLP", "natural language processing": "NLP",
    "statistics": "Statistics", "statistical analysis": "Statistics",
    "etl": "ETL", "data visualization": "Data Visualization",
    "data visualisation": "Data Visualization", "spark": "Apache Spark",
    "apache spark": "Apache Spark", "pyspark": "PySpark", "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow", "git": "Git", "github": "Git", "ci cd": "CI/CD",
    "cicd": "CI/CD", "autocad": "AutoCAD", "auto cad": "AutoCAD",
    "solidworks": "SolidWorks", "solid works": "SolidWorks", "java": "Java",
    "c#": "C#", "c sharp": "C#", "c++": "C++", "cpp": "C++", "golang": "Go", "go": "Go",
    "pandas": "pandas", "numpy": "NumPy", "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn", "tensorflow": "TensorFlow", "pytorch": "PyTorch",
    "snowflake": "Snowflake", "dbt": "dbt", "bigquery": "BigQuery", "big query": "BigQuery",
    "salesforce": "Salesforce", "sap": "SAP", "jira": "Jira", "agile": "Agile", "scrum": "Scrum",
}


def canonical_skill(raw: str) -> Optional[str]:
    raw = (raw or "").strip()
    if not raw or len(raw) > 40:
        return None
    key = re.sub(r"[^a-z0-9#+]+", " ", raw.lower()).strip()
    if key in SKILL_SYNONYMS:
        return SKILL_SYNONYMS[key]
    key2 = key.replace(" ", "")
    for k, v in SKILL_SYNONYMS.items():
        if k.replace(" ", "") == key2:
            return v
    # Unknown skill: normalise case so "business intelligence" == "Business Intelligence",
    # while keeping acronyms and mixed-case tokens ("SQL", "dbt", "C++") as written.
    return " ".join(w if (w.isupper() or not w.isalpha() or not w.islower()) else w.capitalize()
                    for w in raw.split())


def keyword_skills(text: str) -> list[str]:
    """Fallback extractor used only if the LLM fails on a batch: dictionary matching."""
    t = " " + re.sub(r"[^a-z0-9#+]+", " ", (text or "").lower()) + " "
    found = {v for k, v in SKILL_SYNONYMS.items() if len(k) > 2 and f" {k} " in t}
    return sorted(found)


# ---------------------------------------------------------------------- aggregation
def _counts(items: list[str], denom: int, top: int) -> list[CountItem]:
    c = Counter(items)
    return [
        CountItem(name=k, count=v, share=round(v / (denom or 1), 3))
        for k, v in c.most_common(top)
    ]


def _age_days(created: Optional[str], now: datetime) -> Optional[float]:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        return max(0.0, (now - dt).total_seconds() / 86400)
    except ValueError:
        return None


def compute_stats(
    postings: list[dict],
    batches: list[BatchAnalysis],
    n_fetched: int,
    currency: str,
    n_found: int = 0,
) -> tuple[MarketStats, list[dict]]:
    """Merge batch extractions with raw postings and compute every number in the brief.

    Returns the stats and the final list of relevant postings.
    """
    by_id: dict[str, PostingExtraction] = {}
    for b in batches:
        for e in b.postings:
            by_id[e.posting_id] = e

    relevant, extractions = [], []
    for p in postings:
        e = by_id.get(p["id"])
        if e is None:  # batch failed and returned nothing for this id: keyword fallback
            e = PostingExtraction(
                posting_id=p["id"], relevant=True, skills=keyword_skills(p["description"])
            )
        if e.relevant:
            relevant.append(p)
            extractions.append(e)

    n = len(relevant)
    now = datetime.now(timezone.utc)
    ages = [a for a in (_age_days(p.get("created"), now) for p in relevant) if a is not None]

    # Skills: count each canonical skill at most ONCE per posting.
    skill_items: list[str] = []
    n_with_skills = 0
    for e in extractions:
        per_posting = {s for s in (canonical_skill(x) for x in e.skills) if s}
        n_with_skills += bool(per_posting)
        skill_items += sorted(per_posting)

    employers = [p["company"] for p in relevant if p["company"] and p["company"] != "Unknown"]
    emp_counts = Counter(employers)
    top5 = sum(v for _, v in emp_counts.most_common(5))

    stats = MarketStats(
        n_fetched=n_fetched,
        n_found=max(n_found, len(postings)),
        n_unique=len(postings),
        n_relevant=n,
        n_llm_analysed=sum(len(b.postings) for b in batches),
        recency_last_7d_share=round(sum(a <= 7 for a in ages) / (len(ages) or 1), 3),
        recency_last_30d_share=round(sum(a <= 30 for a in ages) / (len(ages) or 1), 3),
        median_age_days=round(statistics.median(ages), 1) if ages else None,
        top_employers=_counts(employers, n, 10),
        top5_employer_share=round(top5 / (n or 1), 3),
        n_employers=len(emp_counts),
        salary=salary_stats(relevant, currency),
        top_skills=_counts(skill_items, n, 15),
        n_with_skills=n_with_skills,
        work_mode=_counts([e.work_mode for e in extractions], n, 4),
        seniority=_counts([e.seniority for e in extractions], n, 5),
        sample_postings=[
            {"title": p["title"], "company": p["company"], "location": p["location"], "url": p["url"]}
            for p in relevant[:8]
        ],
    )
    return stats, relevant


# ---------------------------------------------------------------------- confidence
def confidence_for(n_postings: int, total: int) -> tuple[str, str]:
    """Confidence is set by code from the evidence count, never by the LLM.

    High   : >= 30 postings. Around 30 samples, a median or share is reasonably stable,
             and it is a meaningful slice of the market.
    Medium : 10-29 postings. A real pattern, but one employer could skew it.
    Low    : < 10 postings. Directional only.
    """
    if n_postings >= config.HIGH_CONFIDENCE_MIN:
        return "High", f"based on {n_postings} of {total} postings (>= {config.HIGH_CONFIDENCE_MIN})"
    if n_postings >= config.MEDIUM_CONFIDENCE_MIN:
        return "Medium", f"based on {n_postings} postings ({config.MEDIUM_CONFIDENCE_MIN}-{config.HIGH_CONFIDENCE_MIN - 1}); share with a caveat"
    return "Low", f"only {n_postings} postings (< {config.MEDIUM_CONFIDENCE_MIN}); directional only"
