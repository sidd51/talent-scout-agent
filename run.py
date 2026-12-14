"""Command-line runner.

  python run.py --role "Data Analyst" --location "Bangalore"
  python run.py --role "Engineer" --location "Texas"            # will ask questions
  python run.py --role "Engineer" --location "Texas" --answers "Software engineer" "Whole state"
  python run.py --role "Data Analyst" --location "Pune" --review-plan --save samples/x
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scout import runner


def ask(payload: dict, scripted: list[str]) -> object:
    if payload["kind"] == "clarify":
        print("\n🤔 The agent needs clarification:")
        answers = []
        for q in payload["questions"]:
            print(f"   ? {q}")
            a = scripted.pop(0) if scripted else input("   > ")
            if scripted is not None and a:
                print(f"   > {a}")
            answers.append(a)
        return answers
    if payload["kind"] == "approve_plan":
        print("\n📝 Proposed search plan:\n" + json.dumps(payload["plan"], indent=2))
        a = input("Approve? [Enter = yes, or type new comma-separated titles] > ").strip()
        return {"plan": {"title_variants": [t.strip() for t in a.split(",") if t.strip()]}} if a else "approve"
    raise ValueError(payload)


def main():
    p = argparse.ArgumentParser(description="Talent Market Scout Agent")
    p.add_argument("--role", required=True)
    p.add_argument("--location", required=True)
    p.add_argument("--seniority")
    p.add_argument("--work-mode", choices=["remote", "hybrid", "onsite", "any"])
    p.add_argument("--currency")
    p.add_argument("--user", default="default", help="user id for remembered preferences")
    p.add_argument("--review-plan", action="store_true", help="pause to approve/edit the search plan")
    p.add_argument("--answers", nargs="*", default=None, help="scripted answers to clarifying questions")
    p.add_argument("--save", help="folder to write brief.json, brief.md, transcript.json")
    a = p.parse_args()

    runner.setup_logging()
    app = runner.make_app()
    cfg = runner.new_config(user_id=a.user)
    request = {k: v for k, v in {"role": a.role, "location": a.location, "seniority": a.seniority,
                                 "work_mode": a.work_mode, "currency": a.currency}.items() if v}
    print(f"▶ thread {cfg['configurable']['thread_id']} · request {request}\n")

    transcript = []
    state = runner.start(app, cfg, request, auto_approve_plan=not a.review_plan)
    scripted = list(a.answers) if a.answers is not None else []
    while (payload := runner.pending_interrupt(app, cfg)) is not None:
        answer = ask(payload, scripted)
        transcript.append({"paused_for": payload, "user_response": answer})
        state = runner.resume(app, cfg, answer)

    print("\n" + state["brief_markdown"])
    if a.save:
        out = Path(a.save)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(state["brief"].model_dump_json(indent=2))
        (out / "brief.md").write_text(state["brief_markdown"])
        (out / "transcript.json").write_text(json.dumps(
            {"request": request, "interrupts": transcript}, indent=2, default=str))
        print(f"💾 saved to {out}/")


if __name__ == "__main__":
    main()
