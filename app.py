"""Minimal web UI: streamlit run app.py

Streamlit reruns this script top to bottom on every click, so anything that must survive
between clicks (the compiled graph, the thread config, the latest result) lives in
st.session_state or st.cache_resource. The graph itself keeps the paused run in its
checkpointer, keyed by thread_id; the UI only has to remember the thread_id.
"""
from __future__ import annotations

import hmac
import json
import os

import streamlit as st

from scout import runner

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")
runner.setup_logging()


@st.cache_resource
def get_app():
    return runner.make_app()  # one compiled graph (+ checkpointer + store) per server


app = get_app()
ss = st.session_state
ss.setdefault("cfg", None)
ss.setdefault("result", None)
ss.setdefault("log", [])

st.title("🔎 Talent Market Scout")
st.caption("Hiring request → clarifying questions (if needed) → live Adzuna postings → evidence-backed market brief")

# Optional access code for the public deployment: the agent spends the owner's API quota,
# so strangers with the link should not be able to run it. Unset locally = no gate.
# (On Streamlit Cloud, root-level secrets are also exposed as environment variables.)
_code = os.getenv("APP_PASSCODE")
if _code and not ss.get("authed"):
    entered = st.text_input("Access code", type="password", help="Ask the owner for the access code.")
    if entered and hmac.compare_digest(entered, _code):
        ss.authed = True
        st.rerun()
    if entered:
        st.error("Wrong access code.")
    st.stop()

with st.sidebar:
    st.subheader("New request")
    with st.form("request"):
        role = st.text_input("Role", placeholder="e.g. Data Analyst")
        location = st.text_input("Location", placeholder="e.g. Bangalore")
        seniority = st.selectbox("Seniority (optional)", ["", "entry", "mid", "senior", "lead"])
        work_mode = st.selectbox("Work mode (optional)", ["", "remote", "hybrid", "onsite", "any"])
        currency = st.text_input("Currency (optional)", placeholder="remembered per user")
        user_id = st.text_input("User id", value="default", help="Preferences are remembered per user id")
        review = st.checkbox("Let me review the search plan before fetching")
        go = st.form_submit_button("Run agent", type="primary")
    with st.expander("Agent graph"):
        st.code(app.get_graph().draw_mermaid(), language="text")


def run(fn, *args):
    with st.spinner("Agent working: this calls the jobs API and the LLM, ~30-90s..."):
        try:
            ss.result = fn(*args)
        except Exception as e:  # last-resort guard so the UI never shows a traceback
            st.error(f"Run failed: {type(e).__name__}: {e}")
            ss.result = None


if go:
    if not role.strip() or not location.strip():
        st.sidebar.error("Role and location are required.")
    else:
        ss.cfg = runner.new_config(user_id=user_id or "default")
        ss.log = []
        req = {k: v for k, v in dict(role=role, location=location, seniority=seniority or None,
                                     work_mode=work_mode or None, currency=currency or None).items() if v}
        run(runner.start, app, ss.cfg, req, not review)

if ss.cfg is None:
    st.info("Enter a role and location in the sidebar. Try a clear one (Data Analyst, Bangalore) "
            "and an ambiguous one (Engineer, Texas).")
    st.stop()

payload = runner.pending_interrupt(app, ss.cfg)

# ----------------------------------------------------------- paused: ask the user
if payload and payload["kind"] == "clarify":
    st.warning("⏸ The agent paused: your request needs clarification.")
    if payload.get("ambiguities"):
        st.caption("Why: " + "; ".join(payload["ambiguities"]))
    with st.form("clarify"):
        answers = [st.text_input(q, key=f"q{i}-{len(ss.log)}") for i, q in enumerate(payload["questions"])]
        if st.form_submit_button("Answer and resume", type="primary"):
            ss.log.append({"questions": payload["questions"], "answers": answers})
            run(runner.resume, app, ss.cfg, answers)
            st.rerun()

elif payload and payload["kind"] == "approve_plan":
    st.warning("⏸ The agent paused: review the search plan before it calls the jobs API.")
    plan = payload["plan"]
    with st.form("plan"):
        titles = st.text_input("Title variants (comma-separated)", ", ".join(plan["title_variants"]))
        loc = st.text_input("Location ('' = whole country)", plan["location"])
        days = st.slider("Max days old", 7, 90, plan["max_days_old"])
        st.caption(f"Country: {plan['country_code'].upper()} · {plan['rationale']}")
        if st.form_submit_button("Approve and fetch", type="primary"):
            edit = {"title_variants": [t.strip() for t in titles.split(",") if t.strip()],
                    "location": loc, "max_days_old": days}
            run(runner.resume, app, ss.cfg, {"plan": edit})
            st.rerun()

# ------------------------------------------------------------------ finished
elif ss.result and "brief" in ss.result:
    brief, md = ss.result["brief"], ss.result["brief_markdown"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Relevant postings", brief.stats.n_relevant)
    c2.metric("Hiring outlook", brief.hiring_outlook)
    sb = brief.recommendations.salary_band
    c3.metric(f"Median pay ({sb.currency}/yr)", f"{sb.mid:,.0f}" if sb.mid else "n/a")
    c4.metric("Pay disclosed", f"{brief.stats.salary.disclosure_share:.0%}")
    tab1, tab2 = st.tabs(["Brief", "JSON"])
    tab1.markdown(md)
    tab2.json(json.loads(brief.model_dump_json()))
    d1, d2 = st.columns(2)
    d1.download_button("Download Markdown", md, "brief.md")
    d2.download_button("Download JSON", brief.model_dump_json(indent=2), "brief.json")
