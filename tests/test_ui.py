"""Drive the Streamlit UI headlessly through a full pause -> answer -> resume cycle."""
from streamlit.testing.v1 import AppTest

from scout import jobs_api, nodes
from tests.test_graph import FakeStructured, NoToolCallsLLM, make_page


def test_ui_handles_clarify_pause(monkeypatch):
    monkeypatch.setattr(nodes, "structured", FakeStructured)
    monkeypatch.setattr(nodes, "tool_llm", lambda t: NoToolCallsLLM())
    monkeypatch.setattr(jobs_api, "fetch_page", make_page(80))

    at = AppTest.from_file(str(__import__("pathlib").Path(__file__).parent.parent / "app.py"), default_timeout=30).run()
    assert not at.exception
    at.sidebar.text_input[0].input("Engineer")
    at.sidebar.text_input[1].input("Texas")
    at.sidebar.button[0].click().run()

    assert any("paused" in w.value for w in at.warning)          # pause is shown
    assert len(at.main.text_input) == 2                          # one box per question
    at.main.text_input[0].input("Software")
    at.main.text_input[1].input("Whole state")
    at.main.button[0].click().run()

    assert not at.exception
    assert any(m.label == "Relevant postings" for m in at.metric)  # brief rendered
    assert "Talent Market Brief" in at.markdown[-1].value or any("Talent Market Brief" in m.value for m in at.markdown)


def test_ui_access_code_gate(monkeypatch):
    monkeypatch.setenv("APP_PASSCODE", "secret123")
    path = str(__import__("pathlib").Path(__file__).parent.parent / "app.py")
    at = AppTest.from_file(path, default_timeout=30).run()
    assert len(at.sidebar.text_input) == 0                     # app hidden behind the gate
    at.text_input[0].input("wrong").run()
    assert any("Wrong" in e.value for e in at.error)
    at.text_input[0].input("secret123").run()
    assert len(at.sidebar.text_input) > 0                      # unlocked
