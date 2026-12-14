"""Pydantic models.

Two families:
1. LLM output schemas (ClarityAssessment, SearchPlan, BatchAnalysis, BriefDraft): what we
   ask the model to fill in via `with_structured_output`. Field descriptions are part of
   the prompt: the model sees them as the JSON schema.
2. Final output (MarketStats, MarketBrief): assembled in Python. Every number in these
   comes from code over real postings, never from the model.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

ADZUNA_COUNTRIES = Literal[
    "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es", "fr",
    "in", "it", "mx", "nl", "nz", "pl", "sg", "za",
]


# ----------------------------------------------------------------------------- intake
class HiringRequest(BaseModel):
    role: str
    location: str
    seniority: Optional[str] = None
    work_mode: Optional[Literal["remote", "hybrid", "onsite", "any"]] = None
    currency: Optional[str] = None
    notes: Optional[str] = None


# ----------------------------------------------------------------------- clarification
class ClarityAssessment(BaseModel):
    """The model's judgement of whether the request is specific enough to search."""

    is_clear: bool = Field(
        description="True only if the role maps to ONE job family and the location maps to "
        "ONE searchable area in a supported country."
    )
    ambiguities: list[str] = Field(
        default_factory=list, description="What exactly is ambiguous, one item per issue."
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1-3 short, targeted questions, ideally offering concrete options. "
        "Empty if is_clear is true.",
    )
    interpreted_role: str = Field(description="Best current interpretation of the role.")
    interpreted_location: str = Field(
        description="Best current interpretation of the location, as Adzuna's 'where' "
        "parameter (a city, state or region name; empty string = whole country)."
    )
    country_code: ADZUNA_COUNTRIES = Field(description="Adzuna country code for the location.")
    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions you would make if the user gave no further answer.",
    )


class QA(BaseModel):
    question: str
    answer: str


# --------------------------------------------------------------------------- planning
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(
        min_length=1,
        max_length=4,
        description="2-4 job titles employers actually use for this role, most common first.",
    )
    location: str = Field(description="Adzuna 'where' value. Empty string = whole country.")
    broader_location: str = Field(
        description="A wider area to fall back to if too few postings (e.g. the state for a "
        "city, or empty string for the whole country)."
    )
    country_code: ADZUNA_COUNTRIES
    max_days_old: int = Field(ge=7, le=90, description="Date range in days, usually 30.")
    target_postings: int = Field(ge=30, le=300, description="How many postings to aim for.")
    rationale: str = Field(description="One sentence explaining the plan.")


# --------------------------------------------------------------------------- analysis
class PostingExtraction(BaseModel):
    posting_id: str
    relevant: bool = Field(
        description="False if the posting is clearly a different job family from the target role."
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Concrete skills/tools/technologies explicitly required or preferred. "
        "Canonical names (e.g. 'PostgreSQL' not 'Postgres', 'Power BI' not 'PowerBI'). "
        "No soft skills like 'communication'. Max 12.",
    )
    seniority: Literal["entry", "mid", "senior", "lead", "unknown"] = "unknown"
    work_mode: Literal["remote", "hybrid", "onsite", "unknown"] = "unknown"


class BatchAnalysis(BaseModel):
    postings: list[PostingExtraction]


# ----------------------------------------------------------------------------- stats
class SalaryStats(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    n_disclosed: int
    disclosure_share: float
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    n_hourly_converted: int = 0
    n_monthly_converted: int = 0
    n_predicted_excluded: int = 0
    n_outliers_dropped: int = 0


class CountItem(BaseModel):
    name: str
    count: int
    share: float


class MarketStats(BaseModel):
    n_fetched: int
    n_found: int = 0          # unique on-title postings found (before sampling cap)
    n_unique: int             # postings sent to analysis (after cap)
    n_relevant: int
    n_llm_analysed: int
    recency_last_7d_share: float
    recency_last_30d_share: float
    median_age_days: Optional[float]
    top_employers: list[CountItem]
    top5_employer_share: float
    n_employers: int
    salary: SalaryStats
    top_skills: list[CountItem]
    n_with_skills: int = 0
    work_mode: list[CountItem]
    seniority: list[CountItem]
    sample_postings: list[dict]


# ----------------------------------------------------------------------------- brief
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class InsightDraft(BaseModel):
    dimension: Literal["demand", "compensation", "skills", "other"]
    statement: str = Field(description="One specific finding using numbers from the stats.")
    n_postings: int = Field(description="How many postings this finding is based on (from the stats).")


class BriefDraft(BaseModel):
    """What the LLM writes. Numbers it may quote come only from the provided stats."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft] = Field(min_length=3, max_length=7)
    recommended_title: str
    title_rationale: str
    top_skills_for_jd: list[str] = Field(
        min_length=1, max_length=6, description="Chosen ONLY from the top_skills list in the stats."
    )
    hiring_outlook: Outlook
    outlook_reason: str = Field(description="One line justifying the outlook with evidence.")


class Insight(BaseModel):
    dimension: str
    statement: str
    n_postings: int
    confidence: Confidence
    confidence_reason: str


class SalaryBand(BaseModel):
    currency: str
    period: str
    low: Optional[float]
    mid: Optional[float]
    high: Optional[float]
    basis: str


class Recommendations(BaseModel):
    job_title: str
    title_rationale: str
    salary_band: SalaryBand
    top_skills: list[str]


class RunNotes(BaseModel):
    clarifications: list[QA]
    plan: Optional[SearchPlan]
    searches: list[dict]
    fetch_retries_used: int
    postings_fetched: int
    postings_analysed: int
    assumptions: list[str]
    errors: list[str]
    data_source: str = "Adzuna Jobs API"


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Outlook
    outlook_reason: str
    stats: MarketStats
    run_notes: RunNotes
