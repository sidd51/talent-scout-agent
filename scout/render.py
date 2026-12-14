"""Render a MarketBrief as Markdown. Pure formatting: no LLM involved."""
from __future__ import annotations

from .schemas import MarketBrief

BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "⚪ Low"}
OUTLOOK = {"Favourable": "🟢 Favourable", "Competitive": "🟠 Competitive", "Hard to fill": "🔴 Hard to fill"}


def money(v, cur: str) -> str:
    if v is None:
        return "n/a"
    if cur == "INR":
        return f"₹{v / 100_000:.1f} LPA"
    sym = {"USD": "$", "GBP": "£", "EUR": "€"}.get(cur, "")
    return f"{sym}{v:,.0f}" + ("" if sym else f" {cur}")


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def render_markdown(b: MarketBrief) -> str:
    s, r, n = b.stats, b.recommendations, b.run_notes
    cur = r.salary_band.currency
    out = [
        f"# Talent Market Brief: {b.role}, {b.location}",
        f"_Generated {b.generated_at} · {s.n_relevant} relevant postings analysed · source: {n.data_source}_",
        "",
        "## Summary",
        b.summary,
        "",
        f"## Hiring outlook: {OUTLOOK[b.hiring_outlook]}",
        b.outlook_reason,
        "",
        "## Insights",
        "| Confidence | Dimension | Finding | Postings |",
        "|---|---|---|---|",
    ]
    for i in b.insights:
        out.append(f"| {BADGE[i.confidence]} | {i.dimension} | {i.statement} | {i.n_postings} |")
    out += [
        "",
        "_Confidence is set from the evidence count: High ≥ 30 postings, Medium 10–29, Low < 10._",
        "",
        "## Recommendations",
        f"- **Job title:** {r.job_title} ({r.title_rationale})",
        f"- **Salary band ({cur}, annual):** {money(r.salary_band.low, cur)} to {money(r.salary_band.high, cur)}, "
        f"median {money(r.salary_band.mid, cur)}. _{r.salary_band.basis}._",
        f"- **Lead the JD with:** {', '.join(r.top_skills)}",
        "",
        "## Key numbers",
        f"- Postings: {s.n_fetched} fetched → {s.n_found} unique & on-title"
        + (f" → {s.n_unique} sampled for analysis" if s.n_unique < s.n_found else "")
        + f" → **{s.n_relevant} relevant**",
        f"- Recency: {pct(s.recency_last_7d_share)} posted in the last 7 days, {pct(s.recency_last_30d_share)} in the last 30"
        + (f" (median age {s.median_age_days} days)" if s.median_age_days is not None else ""),
        f"- Employers: {s.n_employers} distinct; top 5 account for {pct(s.top5_employer_share)} of postings",
        f"- Pay disclosed by employer: {s.salary.n_disclosed} postings ({pct(s.salary.disclosure_share)}); "
        f"{s.salary.n_predicted_excluded} Adzuna-estimated salaries excluded",
        "",
        "**Top hiring employers**",
        "",
    ]
    out += [f"{k}. {e.name} ({e.count})" for k, e in enumerate(s.top_employers[:8], 1)] or ["n/a"]
    out += ["", f"**Most-requested skills** (counted once per posting; {s.n_with_skills} of {s.n_relevant} "
                "description snippets named at least one skill)", "", "| Skill | Postings | Share |", "|---|---|---|"]
    out += [f"| {k.name} | {k.count} | {pct(k.share)} |" for k in s.top_skills[:12]]
    if s.sample_postings:
        out += ["", "**Sample postings (evidence)**", ""]
        out += [f"- [{p['title']} · {p['company']}]({p['url']}) ({p['location']})" for p in s.sample_postings]

    out += ["", "## Run notes", ""]
    if n.clarifications:
        out.append("**Clarifying questions asked**")
        out += [f"- Q: {qa.question}\n  - A: {qa.answer}" for qa in n.clarifications]
    else:
        out.append("**Clarifying questions asked:** none (request was clear)")
    if n.plan:
        out += ["", f"**Search plan:** titles {n.plan.title_variants}; location '{n.plan.location or 'whole country'}' "
                    f"({n.plan.country_code.upper()}); last {n.plan.max_days_old} days. {n.plan.rationale}"]
    out += ["", f"**Searches run:** {len(n.searches)} · broadening retries used: {n.fetch_retries_used}/2 · "
                f"postings fetched: {n.postings_fetched} · analysed: {n.postings_analysed}"]
    for q in n.searches:
        a = q.get("args", {})
        out.append(f"- attempt {q['attempt']}: “{a.get('title')}” in '{a.get('location') or 'whole country'}', "
                   f"{a.get('max_days_old')}d → {q['returned']} postings")
    if n.assumptions:
        out += ["", "**Assumptions**"] + [f"- {x}" for x in n.assumptions]
    out += ["", "**Method notes**",
            "- Salaries: midpoint of each posting's min/max, annualised (hourly × 2080, monthly × 12); "
            "Adzuna's own estimated salaries excluded; median and middle 50% (P25–P75) computed in code.",
            "- Skills: extracted per posting by the LLM, merged across spelling variants, counted once per posting."]
    if n.errors:
        out += ["", "**Errors (non-fatal)**"] + [f"- {x}" for x in n.errors]
    return "\n".join(out) + "\n"
