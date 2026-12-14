# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph** and **LangChain**. It turns a hiring request such as *"Data Analyst, Bangalore"* into an evidence-backed market brief covering posting volume, pay, in-demand skills and a hiring outlook. The data comes from live postings on the [Adzuna API](https://developer.adzuna.com/).

If the request is ambiguous (*"Engineer, Texas"*), the agent **pauses**, asks 1–3 questions, and **resumes** with your answers.

Design rationale and honest failure modes: **[WRITEUP.md](WRITEUP.md)**

**Live demo:** https://talent-scout-agent-s.streamlit.app/ (protected by an access code to save API quota; the code is shared with reviewers. If the app is asleep, click "wake up" and wait about 30 seconds.)

## How it works

```mermaid
graph TD
    intake --> assess_clarity
    assess_clarity -. clear .-> plan_search
    assess_clarity -. ambiguous .-> clarify["clarify ⏸ interrupt()"]
    clarify -- "Command(resume=answers)" --> assess_clarity
    plan_search --> approve_plan["approve_plan ⏸ optional"]
    approve_plan --> search_agent["search_agent: LLM + @tool"]
    search_agent --> tools["ToolNode: search_jobs"]
    tools --> collect_postings["collect_postings: dedupe"]
    collect_postings -. "too few, retries < 2" .-> broaden_search --> search_agent
    collect_postings -. "enough: Send() per 50" .-> analyse_batch["analyse_batch ×N, parallel"]
    analyse_batch --> compute_stats["compute_stats: Python"]
    compute_stats --> write_brief["write_brief: Pydantic output"]
```

**The LLM reads, Python counts.** The LLM judges clarity, plans the search, chooses the tool calls, extracts skills from each posting and writes the narrative. Every number in the brief (counts, median and P25–P75 pay, shares, confidence tags) is computed in code from the postings.

## Setup

Python 3.10+.

```bash
git clone https://github.com/sidd51/talent-scout-agent.git && cd talent-scout-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env` (all free):

| Key | Where to get it |
|---|---|
| `GEMINI_API_KEY` | https://aistudio.google.com/apikey (primary LLM) |
| `GROQ_API_KEY` | https://console.groq.com/keys (fallback LLM) |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | https://developer.adzuna.com/ |

## Run

```bash
streamlit run app.py                                         # web UI, handles the pauses

python run.py --role "Data Analyst" --location "Bangalore"   # clear: goes straight through
python run.py --role "Engineer" --location "Texas"           # ambiguous: asks you questions
python run.py --role "Data Analyst" --location "Pune" --review-plan --save samples/pune

python -m pytest -q                                          # 28 offline tests, no keys needed
```

Options: `--seniority`, `--work-mode`, `--currency`, `--user` (preferences such as currency are remembered per user across runs), `--review-plan` (a second pause to approve or edit the search plan).

## Samples

| Folder | Request | Pause? |
|---|---|---|
| [`samples/data-analyst-bangalore`](samples/data-analyst-bangalore/brief.md) | Data Analyst, Bangalore | No, it goes straight through |
| [`samples/engineer-texas`](samples/engineer-texas/brief.md) | Engineer, Texas | Yes, it asks for the engineering type and the area of Texas |

Each folder has `brief.md`, `brief.json`, and `transcript.json` (the questions asked and the answers given).

## Requirements map

| Requirement | Where |
|---|---|
| `StateGraph` with typed state | `scout/graph.py`, `scout/state.py` |
| `interrupt()` / `Command(resume=...)` + checkpointer | `nodes.clarify`, `runner.resume`, `InMemorySaver` |
| Conditional edges (clarify? enough postings?) | `route_after_clarity`, `route_after_collect` |
| `@tool` bound to the model | `jobs_api.search_jobs`, `config.tool_llm` |
| Structured output with Pydantic | `scout/schemas.py`, `config.structured` |
| Web UI, plan-approval pause, `Send` batches, retry and fallback models | `app.py`, `nodes.approve_plan`, `route_after_collect`, `config.py` |
| Long-term memory `Store` | `SqliteStore`, used in `nodes.intake` |

## Known limitations

- **Adzuna returns only a 500-character description snippet.** Only 34–38% of snippets name any skill in the samples, so skill rankings are thin. The brief states how many snippets the counts come from.
- **Salary disclosure is often low** (7% of the Bangalore postings, 15% in Texas). The band is tagged Low confidence when few postings disclose pay. Adzuna's *estimated* salaries are deliberately excluded.
- **The hiring outlook reflects demand only.** Postings measure employer demand, not talent supply.
- **The Gemini free tier allows about 20 requests per day per model.** The agent falls back across models automatically, so the model writing a brief can change between runs.
- **Adzuna covers 19 countries.** Pay is reported in local currency with no FX conversion. The checkpointer is in memory, so a paused run does not survive a restart.
