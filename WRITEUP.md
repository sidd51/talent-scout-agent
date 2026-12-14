# Talent Market Scout Agent: Write-up

## Architecture

The agent is one LangGraph `StateGraph` with 12 nodes over a typed `ScoutState` (a TypedDict). Each node returns only the keys it changes. Fields that many steps add to use reducers: `operator.add` for clarifications, assumptions, the search log and batch results, and `add_messages` for tool-calling messages. The reducers are what let parallel workers write to the same field safely.

The flow is: **intake → assess_clarity → (clarify) → plan_search → approve_plan → search_agent → tools → collect_postings → (broaden_search) → analyse_batch ×N → compute_stats → write_brief.** Every routing decision is made in a router function on a conditional edge, never inside a node:

- `route_after_clarity`: if the request is unclear and fewer than 2 question rounds have been used, go to `clarify`; otherwise go to `plan_search`.
- `route_after_collect`: with fewer than 30 relevant postings and fewer than 2 retries, go to `broaden_search`. With zero postings, go straight to stats. Otherwise return one `Send("analyse_batch", chunk)` per 50 postings, which runs the batches in parallel (at most 4 at a time).

**Core decision: the LLM reads, Python counts.** The LLM does language work: judging ambiguity, writing questions, planning title variants, choosing `search_jobs` tool calls, extracting skills and relevance from each posting, and writing the narrative. Every number is computed in `analysis.py`: dedupe, salary annualisation, the median and middle 50%, skill-variant merging, recency and employer spread. Confidence tags also come from code, using the number of postings that directly support each insight (High ≥ 30, Medium 10–29, Low < 10). The thresholds reflect that a median from about 30 points is reasonably stable, while fewer than 10 points can be swung by one employer.

After the writer LLM returns its `BriefDraft`, code clamps every insight's posting count to the evidence available, drops recommended skills that weren't measured, and fills the salary band from computed percentiles. So every number in the brief traces back to real postings.

**Tool design.** `search_jobs` is a `@tool` with `response_format="content_and_artifact"`. The model sees a one-line summary; the posting list travels as the `ToolMessage.artifact`. The tool never raises: timeouts and HTTP 429/5xx errors are retried with backoff, 4xx errors fail fast, and failures come back as text.

**Model routing.** Two fallback chains, each built with `with_structured_output → with_retry → with_fallbacks`. The *smart* chain handles the reasoning steps (gemini-3.5-flash → gemini-2.5-flash → Groq). The *fast* chain handles bulk extraction (gemini-flash-lite → Groq). The same model is retried only on malformed output. A quota error goes straight to the next model, since retrying it is pointless.

## Human-in-the-loop

`clarify` calls `interrupt({"questions": [...]})`. The `InMemorySaver` checkpointer saves the state under the `thread_id` and `invoke()` returns with the pause. The caller (CLI or Streamlit) resumes with `Command(resume=answers)` on the same thread. LangGraph then **re-runs `clarify` from its first line**, and this time `interrupt()` returns the answers. For that reason no side effects happen before the interrupt.

The answers are appended to state, and the graph goes **back to `assess_clarity`**, so a vague answer ("idk") can be detected. After 2 rounds the agent stops asking, uses the most common interpretation, and records that as an assumption in the run notes, so the loop can't run forever. An optional second pause, `approve_plan`, lets the user edit the title variants, location and date range before any API call. User preferences such as currency are kept in a `SqliteStore` keyed by `user_id`, so they persist across runs. That is separate from the per-run checkpointer.

## Failure modes (honest)

- **Thin skill evidence.** Adzuna returns only 500-character snippets. In the samples, only 34% (Bangalore) and 38% (Texas) of postings named any skill, so the Bangalore top skill, SQL, rests on 6 postings. The brief says so and tags it Low, but the skill ranking is the weakest part of the output.
- **Thin pay data.** 4 of 58 Bangalore postings disclose pay, so the ₹12.4–16.9 LPA band is directional. In Texas, 254 of 299 salaries were Adzuna *estimates*, which I excluded. That is correct, but it leaves 45 data points.
- **The hiring outlook is weakly grounded.** Both samples came out "Competitive". Postings measure demand, not supply, so the outlook is an LLM judgement over demand signals, not a measurement.
- **Model fallback changes behaviour.** When the free quota ran out, the weaker fallback planner added "Business Analyst" as a Data Analyst variant, which pulled in 141 off-target postings. The LLM relevance check rejected them, but the "found" count was inflated until I tightened the prompt. Relevance and skill recall also vary by model: 55–63 relevant postings across runs on the same data.
- **Bugs I found in my own design.** Capping at the *freshest* 300 postings inflated the "last 7 days" share (57–67%). Even sampling across the date range corrected it to 44%. Confidence was first computed from the denominator, so "SQL in 5 postings" was tagged High. It is now computed from the supporting count and enforced in code, because the model did not reliably follow the prompt rule.
- **Heuristics.** Pay period is inferred from per-currency thresholds; for example, an INR figure under ₹1 lakh is read as monthly. Dedupe by title, company and location can merge genuinely separate openings.

## What's next

1. Fetch the full job description (with permission, or from a licensed source) to make skill extraction meaningful.
2. Ground the outlook in supply data (profile counts or applicant volumes) and trends against previous runs.
3. Persistent checkpointer (Postgres) and a LangGraph Platform deployment, so pauses survive restarts.
4. An evaluation set of hand-labelled postings to measure relevance and skill-extraction precision per model.
5. FX conversion and a per-currency calibrated detector for the pay period.
