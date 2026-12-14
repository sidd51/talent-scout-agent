# Talent Market Scout Agent: Write-up

## Architecture
One LangGraph `StateGraph` over a typed `ScoutState`: **intake → assess_clarity → (clarify) → plan_search → approve_plan → search_agent → tools → collect_postings → (broaden_search) → analyse_batch ×N → compute_stats → write_brief**. Nodes return only the keys they change. List fields use reducers (`operator.add`, `add_messages`), so parallel workers and retries append rather than overwrite. All routing lives in two routers on conditional edges:
- `route_after_clarity`: if the request is unclear and fewer than 2 question rounds are used, go to `clarify`; otherwise go to `plan_search`.
- `route_after_collect`: with fewer than 30 postings and fewer than 2 retries, go to `broaden_search`. Otherwise send one `Send("analyse_batch")` per 50 postings, run in parallel.

**The LLM reads, Python counts.** The LLM judges ambiguity, plans title variants, chooses `search_jobs` tool calls, extracts skills and relevance from each posting, and writes the narrative. Every number is computed in code: dedupe, salary annualisation, the median and P25–P75, skill-variant merging, recency, and employer spread. Confidence comes from the number of postings directly supporting each insight (High ≥ 30, Medium 10–29, Low < 10), because a median from about 30 points is stable and fewer than 10 can be swung by one employer. After the writer returns its Pydantic `BriefDraft`, code clamps every count to the evidence, drops unmeasured skills, and fills the salary band from computed percentiles.

The tool returns `content_and_artifact`: the model sees a one-line summary and the postings travel as the artifact. The tool never raises: HTTP 429/5xx errors are retried with backoff and 4xx errors fail fast. LLM calls use fallback chains (Gemini → Gemini → Groq), retrying the same model only on malformed output.

## Human-in-the-loop
`clarify` calls `interrupt({"questions": ...})`. The checkpointer saves state under the `thread_id`, and the caller resumes with `Command(resume=answers)` on the same thread. LangGraph re-runs `clarify` from the top, and this time `interrupt()` returns the answers, so nothing with side effects happens before it. The graph then loops back to `assess_clarity`, which catches vague answers. After 2 rounds it proceeds with the most common interpretation and records it as an assumption. An optional second pause, `approve_plan`, lets the user edit the plan before any API call. A `SqliteStore` keyed by `user_id` remembers preferences such as currency across runs.

## Failure modes (honest)
- **Thin skill evidence.** Adzuna returns 500-character snippets. Only 34% (Bangalore) and 38% (Texas) of postings name any skill, so the Bangalore top skill rests on 6 postings, tagged Low.
- **Thin pay data.** 4 of 58 Bangalore postings disclose pay. In Texas, 254 of 299 salaries were Adzuna estimates, which I excluded.
- **The outlook is weakly grounded.** Postings measure demand, not supply. Both samples came out "Competitive".
- **Fallback changes behaviour.** When the free quota ran out, the weaker planner added "Business Analyst" as a Data Analyst variant, which brought in 141 off-target postings. The relevance check rejected them, and a prompt fix stopped it recurring. The relevant count varied from 55 to 63 across runs on the same data.
- **Bugs I found in my own design.** Capping at the *freshest* 300 postings inflated the "last 7 days" share (57–67%). Even sampling corrected it to 44%. Confidence was first computed from the total (so "SQL in 5 postings" came out High) and is now enforced in code, because the model ignored the prompt rule.
- **Heuristics.** Pay period is inferred from per-currency thresholds, and dedupe can merge genuinely separate openings at the same company.

## What's next
Full job descriptions from a licensed source; supply-side data for the outlook; a Postgres checkpointer and a deployment; a labelled evaluation set to measure extraction precision per model; FX conversion.
