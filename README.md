# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph** and **LangChain**. It turns a hiring request ("Data Analyst, Bangalore") into an evidence-backed talent market brief covering how many jobs are open, what they pay, which skills employers want, and how hard the role will be to hire. The data comes from live postings on the [Adzuna Jobs API](https://developer.adzuna.com/).

If the request is ambiguous ("Engineer, Texas"), the graph **pauses**, asks 1–3 targeted questions, and **resumes from the same point** with the answers.

## The graph

```mermaid
graph TD
    START([start]) --> intake
    intake --> assess_clarity
    assess_clarity -. "clear" .-> plan_search
    assess_clarity -. "ambiguous (max 2 rounds)" .-> clarify["clarify ⏸ interrupt()"]
    clarify -- "Command(resume=answers)" --> assess_clarity
    plan_search --> approve_plan["approve_plan ⏸ optional"]
    approve_plan --> search_agent["search_agent (LLM + @tool)"]
    search_agent --> tools["tools (ToolNode: search_jobs)"]
    tools --> collect_postings["collect_postings (dedupe + filter)"]
    collect_postings -. "too few & retries < 2" .-> broaden_search
    broaden_search --> search_agent
    collect_postings -. "enough: Send() per batch of 50" .-> analyse_batch["analyse_batch ×N (parallel)"]
    collect_postings -. "zero postings" .-> compute_stats
    analyse_batch --> compute_stats["compute_stats (Python, no LLM)"]
    compute_stats --> write_brief["write_brief (structured output)"]
    write_brief --> END([end])
```

Dotted arrows are **conditional edges**: the two routing decisions in the spec, plus an empty-result guard.

### Core design principle: the LLM reads, Python counts

| The LLM does (language) | Python does (numbers) |
|---|---|
| Judge whether the request is clear and write the questions | Dedupe postings (by id **and** title+company+location) |
| Plan title variants and a fallback location | Salary normalisation (hourly ×2080, monthly ×12), median, P25–P75 |
| Decide the `search_jobs` tool calls | Exclude Adzuna's *predicted* salaries (they are not employer data) |
| Extract skills, seniority, work mode, relevance per posting | Skill-variant merging and once-per-posting counts |
| Write the summary, insights, title and outlook | Recency, top employers, concentration, **confidence tags** |

The brief writer only sees the computed statistics. Afterwards, code clamps every insight's posting count to the real total, assigns confidence from that count, drops any recommended skill that is not in the measured skill list, and fills the salary band from the computed percentiles. That is how every number in the brief traces back to real postings.

### State (see `scout/state.py`)

| Field | Purpose |
|---|---|
| `request` | Typed `HiringRequest`: role, location, seniority, work mode, currency |
| `clarity` | Latest LLM judgement: clear?, questions, interpreted role/location/country |
| `clarify_rounds`, `clarifications` | Pause counter (capped at 2) and every Q&A (append reducer) |
| `plan` | `SearchPlan`: title variants, location, broader location, date range, target |
| `messages` | AI tool-call message + `ToolMessage`s (`add_messages` reducer) |
| `postings`, `n_fetched`, `searches` | Deduped relevant postings, raw count, log of every API call |
| `fetch_retries` | Number of times the search was broadened (max 2) |
| `batch_results` | One `BatchAnalysis` per parallel worker (`operator.add` reducer merges them) |
| `stats` | `MarketStats`: every number, computed in Python |
| `brief`, `brief_markdown` | Final `MarketBrief` (Pydantic → JSON) and its Markdown rendering |
| `assumptions`, `errors` | Surfaced in the brief's run notes |

### Requirement checklist

| Requirement | Where |
|---|---|
| `StateGraph` + typed state | `scout/graph.py`, `scout/state.py` |
| `interrupt()` + `Command(resume=...)` | `nodes.clarify`, `nodes.approve_plan`, `runner.resume` |
| Checkpointer | `InMemorySaver` in `graph.build_graph` / `runner.make_app` |
| Conditional edges (clarify/skip, enough/fetch again) | `route_after_clarity`, `route_after_collect` |
| `@tool` bound to the model | `jobs_api.search_jobs`, `config.tool_llm` (`bind_tools`), `ToolNode` |
| Structured output via Pydantic | `config.structured` → `with_structured_output(BriefDraft / BatchAnalysis / ...)` |
| Web UI handling the pause | `app.py` (Streamlit) |
| Second pause: approve/edit the plan | `nodes.approve_plan` (`--review-plan` / UI checkbox) |
| Parallel batch analysis with `Send` | `route_after_collect` → `analyse_batch` |
| Retries + fallback model | `.with_retry()` + `.with_fallbacks([Groq])` in `scout/config.py` |
| Long-term memory `Store` | `SqliteStore` keyed by `("preferences", user_id)` in `nodes.intake` |

## Setup

Requires Python 3.10+.

```bash
git clone <this repo> && cd talent-scout-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in the keys
```

Keys (all have free tiers):
- `GEMINI_API_KEY`: https://aistudio.google.com/apikey (primary LLM)
- `GROQ_API_KEY`: https://console.groq.com/keys (fallback LLM; optional but recommended)
- `ADZUNA_APP_ID` / `ADZUNA_APP_KEY`: https://developer.adzuna.com/

## Run

```bash
# Web UI (handles the pauses)
streamlit run app.py

# CLI: clear request, goes straight through
python run.py --role "Data Analyst" --location "Bangalore"

# CLI: ambiguous request, the agent asks and waits for your answers
python run.py --role "Engineer" --location "Texas"

# Optional second pause to approve/edit the search plan, and save output
python run.py --role "Data Analyst" --location "Pune" --review-plan --save samples/pune

# Offline tests (fake LLM + fake API, no keys needed)
python -m pytest -q
```

## Samples

`samples/` contains two real runs, each with `brief.json`, `brief.md` and `transcript.json` (the questions the agent asked and the answers given):
- `samples/data-analyst-bangalore/`: clear request, no pause
- `samples/engineer-texas/`: ambiguous request, triggers the clarifying pause

## Edge cases handled

| Case | Handling |
|---|---|
| More than 200 postings | Capped at 300 (freshest first), split into batches of 50, analysed in parallel with `Send`, then merged |
| Niche role / small location | Broadening ladder: (1) widen dates and add the base title, (2) widen the location. At most 2 retries, then continue; the brief carries a caveat and lower confidence tags |
| Zero postings | Skips analysis and returns a valid "insufficient evidence" brief |
| Vague request / vague answer | Re-assessed after each answer; at most 2 rounds, then proceeds with the most common interpretation and records it as an assumption |
| Missing or inconsistent salary | Hourly/monthly annualised; Adzuna-estimated salaries excluded; implausible values dropped; disclosure share reported; the band says "directional" when fewer than 4 data points |
| API rate limits, timeouts, errors | 20s timeout, exponential backoff on 429/5xx, fail fast on 4xx. The tool returns an error string instead of raising, so partial results are kept; errors appear in run notes; 24h cache |
| Malformed LLM output | `with_retry` then a Groq fallback. Each node also has a deterministic fallback (single-title plan, keyword skill extraction, template brief) |
| Model makes no tool calls | `search_agent` falls back to one call per planned title |

## Known limitations

- **Adzuna coverage**: 19 countries only, and descriptions are truncated (~500 chars), so skill extraction sees snippets, not full job ads.
- **Salary period detection is heuristic** (thresholds per currency). An unusual INR annual figure under ₹1 lakh would be read as monthly.
- **No currency conversion**: pay is reported in the country's currency. A different requested currency is noted, not converted.
- **"Hiring outlook" is demand-side only**: postings show demand, not talent supply, so the outlook is the LLM's judgement over demand signals, not a measured supply/demand ratio.
- **The checkpointer is in memory**: a paused run survives while the process runs, not across restarts (swap in `SqliteSaver`/`PostgresSaver` for that).
- **Title-based relevance pre-filter** can miss postings with unusual titles. The search uses `title_only`, which trades recall for precision.

## Project layout

```
scout/
  state.py      typed graph state (TypedDict + reducers)
  schemas.py    Pydantic models: LLM outputs and the final brief
  prompts.py    all prompts
  config.py     thresholds + LLM factory (retry + fallback)
  jobs_api.py   Adzuna client + @tool search_jobs
  analysis.py   deterministic stats: dedupe, salary, skills, confidence
  nodes.py      graph nodes and routers
  graph.py      graph wiring
  render.py     Markdown rendering
  runner.py     start / pause inspection / resume helpers
run.py          CLI
app.py          Streamlit UI
tests/          unit tests + offline end-to-end graph tests
```
