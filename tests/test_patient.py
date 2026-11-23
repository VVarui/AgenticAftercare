"""Tests for the patient page (patient.py): helpers and page logic against a fake Streamlit. No network, no GPU.

Run:  python -m pytest -q tests/test_patient.py
"""
import contextlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

import patient
from triage_scorer import TriageScorer


# ---------------------------------------------------------------- helpers
def test_every_patient_symptom_maps_to_a_rule_the_scorer_knows():
    known = TriageScorer().known_symptom_names()
    names = [rule for _, rule in patient.PATIENT_SYMPTOMS]
    assert len(names) == len(set(names)) >= 10
    assert [n for n in names if n not in known] == []


def test_every_triage_rule_symptom_is_offered_to_patients():
    scorer = TriageScorer()
    rules = set(scorer.red_flags_emergency) | set(scorer.red_flags_urgent) | set(scorer.yellow_flags)
    offered = {rule for _, rule in patient.PATIENT_SYMPTOMS}
    assert rules - offered == set()


def test_payload_maps_labels_and_conditions():
    body = patient.build_patient_payload(
        " P7 ", 70, ["Heart disease", "COPD (lung disease)", "nonsense"],
        {"Chest pain": 9, "Cough": 4, patient.OTHER_LABEL: 3}, 5,
        {"temp": 0.0, "heart_rate": 118, "oxygen_sat": 0}, "  it hurts ")
    assert body["patient"]["patient_id"] == "P7" and body["patient"]["comorbidities"] == ["CAD", "COPD"]
    assert {s["name"]: s["severity"] for s in body["symptoms"]} == {"chest_pain": 9, "cough": 4, patient.OTHER_NAME: 3}
    assert all(s["duration_hours"] == 5 for s in body["symptoms"])
    assert body["vitals"] == {"heart_rate": 118}          # zero means "not measured"
    assert body["message"] == "it hurts"


@pytest.mark.parametrize("level,kind", [("EMERGENCY", "error"), ("URGENT", "warning"),
                                         ("MONITOR", "info"), ("ROUTINE", "success"), (None, "success")])
def test_guidance_kind(level, kind):
    assert patient.guidance(level)[0] == kind


def test_guidance_never_leaks_scores_or_rule_details():
    for level in ("EMERGENCY", "URGENT", "MONITOR", "ROUTINE"):
        text = patient.guidance(level)[1].lower()
        for leak in ("score", "red flag", "confidence", "triage", "rule", "severity"):
            assert leak not in text, (level, leak)
    assert "911" in patient.guidance("EMERGENCY")[1] and "911" in patient.EMERGENCY_BANNER


def test_clinic_phone_is_used_when_set(monkeypatch):
    monkeypatch.setattr(patient, "CLINIC_PHONE", "555-0100")
    assert "555-0100" in patient.guidance("URGENT")[1]


# ---------------------------------------------------------------- page logic with a fake Streamlit
class Fake:
    submit = True

    def __init__(self, log, state=None, chat=None, fields=None):
        self.log, self.session_state = log, state if state is not None else {}
        self._chat, self.fields = chat, fields or {}

    def __getattr__(self, name):
        if name in ("error", "warning", "info", "success", "write", "caption", "markdown", "subheader", "title",
                    "set_page_config"):
            return lambda *a, **k: self.log.append((name, a[0] if a else ""))
        raise AttributeError(name)

    def columns(self, n, *a, **k):
        return [Fake(self.log, self.session_state, self._chat, self.fields) for _ in range(n if isinstance(n, int) else len(n))]

    def form(self, key):
        return contextlib.nullcontext()

    def spinner(self, *a):
        return contextlib.nullcontext()

    def expander(self, *a, **k):
        return contextlib.nullcontext()

    def chat_message(self, *a):
        return contextlib.nullcontext()

    def text_input(self, label, value="", **k):
        if k.get("key") in self.fields:
            return self.fields[k["key"]]
        if "access code" in label.lower():
            return self.fields.get("access_code", "")
        return self.fields.get("patient_id", value)

    def text_area(self, label, value="", **k):
        return self.fields.get("message", value)

    def number_input(self, label, mn=0, mx=0, value=0, **k):
        return value

    def multiselect(self, label, options, default=None, **k):
        return self.fields.get("symptoms", []) if "symptoms" in label else []

    def slider(self, label, mn, mx, value, **k):
        return self.fields.get("severity", value)

    def chat_input(self, *a, **k):
        return self._chat

    def form_submit_button(self, *a, **k):
        return Fake.submit

    def rerun(self):
        raise RuntimeError("rerun")


@pytest.fixture()
def api(monkeypatch):
    """A fake API with a working in-memory chat thread."""
    calls, thread = [], []
    state = {"checkin": (True, {"urgency_level": "URGENT", "urgency_score": 3, "confidence": .85,
                                "reasoning": "secret reasoning", "red_flags": ["chest_pain"], "nurse_alert": True,
                                "recommended_action": "x", "llm_response": "AI WORDS THE PATIENT MUST NOT SEE"}, 200),
             "chat_post": None}

    def fake(method, path, timeout=0, **kw):
        calls.append((method, path, kw))
        if path == "/check-in":
            return state["checkin"]
        if path.startswith("/chat/") and path.endswith("/messages"):
            if method == "POST":
                if state["chat_post"]:
                    return state["chat_post"]
                msg = {"seq": len(thread) + 1, "sender": kw["json"]["sender"], "sender_name": kw["json"].get("sender_name"),
                       "content": kw["json"]["content"], "created_at": "2026-11-17T10:00:00"}
                thread.append(msg)
                return True, msg, 200
            return True, {"patient_id": "P001", "count": len(thread), "messages": list(thread)}, 200
        raise AssertionError(path)
    monkeypatch.setattr(patient, "api_call", fake)
    fake.calls, fake.thread, fake.state = calls, thread, state
    return fake


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    monkeypatch.setattr(patient, "PATIENT_API_KEY", "patient-key")


def run_check_in(fields, state=None):
    log = []
    st = Fake(log, state, fields=fields)
    patient.section_check_in(st)
    return st, log


def posts(api, path):
    return [c for c in api.calls if c[1] == path and c[0] == "POST"]


def test_check_in_shows_only_plain_guidance(api):
    st, _ = run_check_in({"symptoms": ["Chest pain"], "severity": 7})
    sent = posts(api, "/check-in")[0][2]["json"]
    assert sent["symptoms"][0]["name"] == "chest_pain"
    kind, text = st.session_state["patient_guidance"]
    assert kind == "warning" and "secret reasoning" not in text
    shown = Fake([], st.session_state)
    patient.section_result(shown)
    flat = " ".join(str(v) for _, v in shown.log)
    assert "AI WORDS THE PATIENT MUST NOT SEE" not in flat and "secret reasoning" not in flat and "chest_pain" not in flat
    assert "message your nurse" in flat.lower()
    assert "patient_reply" not in st.session_state


def test_check_in_message_becomes_the_first_chat_message(api):
    st, _ = run_check_in({"symptoms": ["Cough"], "message": "  my wound smells bad  "})
    chat = posts(api, "/chat/P001/messages")
    assert len(chat) == 1 and chat[0][2]["json"] == {"sender": "patient", "content": "my wound smells bad"}
    assert api.thread[0]["sender"] == "patient"


def test_check_in_without_message_posts_no_chat(api):
    run_check_in({"symptoms": ["Cough"], "message": " "})
    assert posts(api, "/chat/P001/messages") == []


def test_check_in_still_succeeds_if_the_chat_post_fails(api):
    api.state["chat_post"] = (False, "boom", 500)
    st, log = run_check_in({"symptoms": ["Cough"], "message": "hello"})
    assert st.session_state["patient_id"] == "P001" and "patient_guidance" in st.session_state


def test_check_in_requires_patient_id_and_a_symptom(api):
    _, log = run_check_in({"patient_id": "  ", "symptoms": ["Cough"]})
    assert any("patient ID" in v for k, v in log if k == "warning")
    _, log = run_check_in({"symptoms": []})
    assert any("at least one symptom" in v for k, v in log if k == "warning")
    assert not posts(api, "/check-in")


def test_check_in_failure_is_plain_language(api):
    api.state["checkin"] = (False, "Traceback blah 500", 500)
    st, log = run_check_in({"symptoms": ["Cough"]})
    errors = " ".join(v for k, v in log if k == "error")
    assert "could not send" in errors and "Traceback" not in errors
    assert "patient_guidance" not in st.session_state


def test_other_symptom_is_sent_as_unscored_name(api):
    run_check_in({"symptoms": [patient.OTHER_LABEL], "message": "my wound smells bad"})
    sent = posts(api, "/check-in")[0][2]["json"]
    assert sent["symptoms"][0]["name"] == patient.OTHER_NAME and sent["message"] == "my wound smells bad"


# ---- chat with the nurse
def test_chat_is_hidden_until_a_check_in_exists(api):
    log = []
    patient.section_chat(Fake(log, {}, chat="hi"))
    assert log == [] and api.calls == []


def test_chat_shows_the_notice_and_both_sides_of_the_thread(api):
    api.thread += [
        {"seq": 1, "sender": "patient", "sender_name": None, "content": "my knee hurts", "created_at": "t"},
        {"seq": 2, "sender": "nurse", "sender_name": "Kim", "content": "How bad is the pain?", "created_at": "t"},
    ]
    log = []
    patient.section_chat(Fake(log, {"patient_id": "P001"}))
    flat = " ".join(str(v) for _, v in log)
    assert "Nobody watches this chat" in flat and "911" in flat
    assert "my knee hurts" in flat and "How bad is the pain?" in flat and "Nurse Kim" in flat


def test_chat_empty_thread_has_a_prompt(api):
    log = []
    patient.section_chat(Fake(log, {"patient_id": "P001"}))
    assert any("No messages yet" in str(v) for _, v in log)


def test_chat_send_posts_as_patient_then_reruns(api):
    with pytest.raises(RuntimeError):                       # st.rerun() after a successful send
        patient.section_chat(Fake([], {"patient_id": "P001"}, chat="it is getting worse"))
    sent = posts(api, "/chat/P001/messages")[0][2]["json"]
    assert sent == {"sender": "patient", "content": "it is getting worse"}


def test_chat_message_too_long_is_not_sent(api):
    log = []
    patient.section_chat(Fake(log, {"patient_id": "P001"}, chat="x" * (patient.CHAT_MAX_CHARS + 1)))
    assert any("too long" in str(v) for k, v in log if k == "warning") and posts(api, "/chat/P001/messages") == []


def test_chat_send_failure_is_plain_language(api):
    api.state["chat_post"] = (False, "Traceback 500", 500)
    log = []
    patient.section_chat(Fake(log, {"patient_id": "P001"}, chat="hello"))
    errors = " ".join(v for k, v in log if k == "error")
    assert "could not send" in errors and "Traceback" not in errors


def test_chat_load_failure_does_not_crash(monkeypatch):
    monkeypatch.setattr(patient, "api_call", lambda *a, **k: (False, "down", 0))
    log = []
    patient.section_chat(Fake(log, {"patient_id": "P001"}))
    assert any("could not load" in str(v) for k, v in log if k == "warning")


# ---- auto refresh helper
def test_run_live_without_fragment_runs_once():
    ran = []
    patient.run_live(Fake([]), lambda: ran.append(1))
    assert ran == [1]


def test_run_live_uses_fragment_with_interval_when_available():
    seen = {}

    class WithFragment(Fake):
        def fragment(self, run_every=None):
            seen["run_every"] = run_every
            return lambda fn: (lambda: fn())

    ran = []
    patient.run_live(WithFragment([]), lambda: ran.append(1), seconds=7)
    assert ran == [1] and seen["run_every"] == 7


def test_run_live_survives_a_streamlit_whose_fragment_has_no_interval():
    class OldFragment(Fake):
        def fragment(self, fn=None):          # no run_every parameter
            return fn

    ran = []
    patient.run_live(OldFragment([]), lambda: ran.append(1))
    assert ran == [1]


# ---- access codes and the patient API key
def test_patient_page_identifies_itself_with_the_patient_key_only(monkeypatch):
    seen = {}

    def fake_staff(method, path, timeout=0, **kw):
        seen.update(kw)
        return True, {}, 200
    monkeypatch.setattr(patient, "_staff_api_call", fake_staff)
    patient.api_call("GET", "/chat/P1/messages", headers={"X-Patient-Code": "ABC"})
    assert seen["headers"] == {"X-Patient-Code": "ABC", "X-API-Key": "patient-key"}


def test_first_check_in_shows_the_new_code_once_and_keeps_it_for_the_chat(api):
    api.state["checkin"] = (True, {**api.state["checkin"][1], "access_code": "ABCDE-FGHJK"}, 200)
    st, _ = run_check_in({"symptoms": ["Cough"], "message": "hello"})
    assert st.session_state["patient_new_code"] == "ABCDE-FGHJK" and st.session_state["patient_code"] == "ABCDE-FGHJK"
    assert "access_code" not in posts(api, "/check-in")[0][2]["json"]            # nothing typed, nothing sent
    first_chat = posts(api, "/chat/P001/messages")[0]
    assert first_chat[2]["headers"] == {"X-Patient-Code": "ABCDE-FGHJK"}          # the check-in note is sent with the code
    shown = Fake([], st.session_state)
    patient.section_result(shown)
    flat = " ".join(str(v) for _, v in shown.log)
    assert "ABCDE-FGHJK" in flat and "cannot show it again" in flat


def test_returning_check_in_sends_the_typed_code(api):
    st, _ = run_check_in({"symptoms": ["Cough"], "access_code": "  ABCDE-FGHJK "})
    assert posts(api, "/check-in")[0][2]["json"]["access_code"] == "ABCDE-FGHJK"
    assert st.session_state["patient_code"] == "ABCDE-FGHJK" and st.session_state["patient_new_code"] == ""


@pytest.mark.parametrize("status,words", [(403, "do not match"), (429, "Too many wrong codes"), (500, "could not send")])
def test_refused_check_in_is_explained_in_plain_words(api, status, words):
    api.state["checkin"] = (False, "Traceback secret detail", status)
    st, log = run_check_in({"symptoms": ["Cough"]})
    errors = " ".join(v for k, v in log if k == "error")
    assert words in errors and "Traceback" not in errors and "patient_id" not in st.session_state


def test_chat_requests_carry_the_code(api):
    patient.section_chat(Fake([], {"patient_id": "P001", "patient_code": "CODE1"}))
    get = [c for c in api.calls if c[0] == "GET"][0]
    assert get[2]["headers"] == {"X-Patient-Code": "CODE1"}
    with pytest.raises(RuntimeError):
        patient.section_chat(Fake([], {"patient_id": "P001", "patient_code": "CODE1"}, chat="hi"))
    assert posts(api, "/chat/P001/messages")[-1][2]["headers"] == {"X-Patient-Code": "CODE1"}


def test_chat_with_a_wrong_code_says_so_without_details(api, monkeypatch):
    monkeypatch.setattr(patient, "api_call", lambda *a, **k: (False, "403 secret", 403))
    log = []
    patient.section_chat(Fake(log, {"patient_id": "P001", "patient_code": "BAD"}))
    text = " ".join(str(v) for _, v in log)
    assert "access code is wrong" in text and "secret" not in text


def test_return_form_opens_the_chat_with_a_valid_code(api):
    Fake.submit = True
    try:
        st = Fake([], {}, fields={"return_pid": " P001 ", "return_code": " CODE1 "})
        with pytest.raises(RuntimeError):               # st.rerun() once the code is accepted
            patient.section_return(st)
    finally:
        Fake.submit = True
    assert st.session_state["patient_id"] == "P001" and st.session_state["patient_code"] == "CODE1"
    get = [c for c in api.calls if c[0] == "GET"][0]
    assert get[1] == "/chat/P001/messages" and get[2]["headers"] == {"X-Patient-Code": "CODE1"}


def test_return_form_rejects_a_wrong_code_and_blank_fields(api, monkeypatch):
    log = []
    st = Fake(log, {}, fields={"return_pid": "P001", "return_code": ""})
    Fake.submit = True
    patient.section_return(st)
    assert any("both your patient ID" in str(v) for k, v in log if k == "warning")
    monkeypatch.setattr(patient, "api_call", lambda *a, **k: (False, "nope", 403))
    log = []
    st = Fake(log, {}, fields={"return_pid": "P001", "return_code": "BAD"})
    patient.section_return(st)
    assert any("do not match" in v for k, v in log if k == "error") and "patient_id" not in st.session_state


def test_return_form_is_hidden_once_a_chat_is_open(api):
    log = []
    patient.section_return(Fake(log, {"patient_id": "P001"}))
    assert log == [] and api.calls == []
