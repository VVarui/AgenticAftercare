"""API tests through FastAPI's TestClient. No GPU, no Docker, no Ollama (LLM and note model are faked).

Needs:  pip install fastapi httpx pytest      Run:  pytest tests/test_api.py
History: first run in GitHub Actions (Nov 15): 11 passed, 1 failed because the test did not swap in the fake
note generator. Fixed. If a test fails because of the test itself, fix the test, not the app.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.pop("POSTGRES_URL", None)   # tests use in-memory SQLite, never your real database
os.environ.pop("DATABASE_URL", None)

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402
import note_generator_aftercare as ng  # noqa: E402
from db import Store  # noqa: E402


class FakeNotes:
    adapter_path = "/app/models/llama-2-aftercare-v4"
    model_version = "llama-2-aftercare-v4"
    enabled = True
    demo_mode = False

    def __init__(self, text="Knee incision redness since yesterday.", flags=None):
        self.text, self.flags = text, flags or []

    def disabled_reason(self):
        return None

    def generate_with_flags(self, turns):
        return self.text, list(self.flags)


@pytest.fixture()
def client(monkeypatch):
    fresh = Store("")
    fresh.init_schema()
    monkeypatch.setattr(api, "store", fresh)

    async def fake_llm(*args, **kwargs):
        return "Thank you, a nurse will review this."
    monkeypatch.setattr(api, "generate_llm_response", fake_llm)
    monkeypatch.setattr(api, "note_generator", ng.NoteGenerator(adapter_path=""))  # disabled by default
    with TestClient(api.app) as c:
        yield c


def _check_in(symptoms, vitals=None, pid="P001", comorbidities=None):
    return {"patient": {"patient_id": pid, "age": 68, "comorbidities": comorbidities or []},
            "symptoms": symptoms, "vitals": vitals or {}, "message": "help"}


def test_health_reports_database_and_note_status(client):
    r = client.get("/health").json()
    assert r["status"] == "healthy" and "sqlite" in r["database"] and r["note_generation"].startswith("disabled")


def test_emergency_check_in_creates_alert_and_is_stored(client):
    body = _check_in([{"name": "chest_pain", "severity": 9}, {"name": "dyspnea", "severity": 8}])
    r = client.post("/check-in", json=body).json()
    assert r["urgency_level"] == "EMERGENCY" and r["nurse_alert"] is True
    assert client.get(f"/check-in/{r['check_in_id']}").json()["llm_response"] == "Thank you, a nurse will review this."
    assert client.get("/alerts/pending").json()["count"] == 1
    assert client.get("/stats").json()["total_alerts"] == 1


def test_routine_check_in_has_no_alert(client):
    r = client.post("/check-in", json=_check_in([{"name": "mild_headache", "severity": 2}], {"temp": 98.6})).json()
    assert r["nurse_alert"] is False
    assert client.get("/alerts/pending").json()["count"] == 0


def test_free_text_symptom_name_is_normalised(client):
    r = client.post("/check-in", json=_check_in([{"name": "chest pain", "severity": 9}])).json()
    assert r["urgency_level"] == "EMERGENCY"


def test_unknown_symptom_name_is_not_silently_routine(client):
    r = client.post("/check-in", json=_check_in([{"name": "toe tingling", "severity": 9}])).json()
    assert r["urgency_level"] == "MONITOR" and "toe tingling" in r["reasoning"]


def test_acknowledge_alert(client):
    body = _check_in([{"name": "dyspnea", "severity": 8}])
    client.post("/check-in", json=body)
    aid = client.get("/alerts/pending").json()["alerts"][0]["alert_id"]
    assert client.post(f"/alerts/{aid}/acknowledge", params={"reviewed_by": "Nurse Kim"}).status_code == 200
    assert client.get("/alerts/pending").json()["count"] == 0
    assert client.post("/alerts/nope/acknowledge", params={"reviewed_by": "x"}).status_code == 404


def _conversation(client):
    sid = client.post("/conversation/start", json={"patient_id": "P001", "message": "My knee incision is red."}).json()["session_id"]
    client.post(f"/conversation/{sid}/message", json={"patient_id": "P001", "message": "It started yesterday."})
    return sid


def test_conversation_keeps_history(client):
    sid = _conversation(client)
    h = client.get(f"/conversation/{sid}").json()
    assert h["message_count"] == 4 and [m["role"] for m in h["history"]] == ["patient", "assistant", "patient", "assistant"]
    assert client.get("/conversation/nope").status_code == 404


def test_note_returns_503_when_model_unavailable(client):
    sid = _conversation(client)
    r = client.post(f"/conversation/{sid}/note")
    assert r.status_code == 503 and "NOTE_ADAPTER_PATH" in r.json()["detail"]


def test_note_draft_review_and_feedback_flow(client, monkeypatch):
    monkeypatch.setattr(api, "note_generator", FakeNotes())
    sid = _conversation(client)
    note = client.post(f"/conversation/{sid}/note").json()
    assert note["status"] == "draft" and note["model_version"] == "llama-2-aftercare-v4" and note["low_confidence"] is False
    assert client.get("/notes/pending").json()["count"] == 1
    r = client.post(f"/notes/{note['note_id']}/review",
                    json={"reviewed_by": "Nurse Kim", "final_text": "Knee incision redness for one day.", "approved": True})
    assert r.json()["status"] == "approved"
    assert client.post(f"/notes/{note['note_id']}/review",
                       json={"reviewed_by": "x", "final_text": "y"}).status_code == 409
    fb = client.get("/feedback/notes").json()
    assert fb["count"] == 1 and fb["records"][0]["edited"] is True and len(fb["records"][0]["dialogue_history"]) == 4


def test_guard_flags_mark_draft_low_confidence(client, monkeypatch):
    monkeypatch.setattr(api, "note_generator", FakeNotes("Lisinopril.", ["very_short"]))
    sid = _conversation(client)
    note = client.post(f"/conversation/{sid}/note").json()
    assert note["low_confidence"] is True and note["quality_flags"] == ["very_short"]


def test_unknown_note_is_404(client):
    assert client.get("/notes/nope").status_code == 404
    assert client.post("/notes/nope/review", json={"reviewed_by": "x", "final_text": "y"}).status_code == 404


def test_import_conversation_then_note(client, monkeypatch):
    monkeypatch.setattr(api, "note_generator", FakeNotes(text="Knee improving."))   # the fixture disables notes
    r = client.post("/conversation/import", json={"patient_id": "P9", "turns": [
        {"role": "doctor", "content": "How is the knee?"}, {"role": "patient", "content": "Better."}, {"role": "doctor", "content": " "}]})
    assert r.status_code == 200
    body = r.json()
    assert body["message_count"] == 2
    assert [t["role"] for t in body["conversation_history"]] == ["assistant", "patient"]
    note = client.post(f"/conversation/{body['session_id']}/note")
    assert note.status_code == 200 and note.json()["draft_text"] == "Knee improving."
    assert client.post("/conversation/import", json={"patient_id": "P9", "turns": []}).status_code == 422


# ---------------------------------------------------------------- nurse <-> patient chat
def _signed_up(client, pid="P001"):
    client.post("/check-in", json=_check_in([{"name": "mild_cough", "severity": 3}], pid=pid))


def _say(client, pid, sender, text, name=None):
    body = {"sender": sender, "content": text}
    if name:
        body["sender_name"] = name
    return client.post(f"/chat/{pid}/messages", json=body)


def test_chat_needs_a_check_in_first(client):
    assert _say(client, "NOBODY", "patient", "hi").status_code == 404
    assert client.get("/chat/NOBODY/messages").status_code == 404
    assert client.post("/chat/NOBODY/read", params={"reviewed_by": "Kim"}).status_code == 404


def test_patient_and_nurse_can_talk(client):
    _signed_up(client)
    a = _say(client, "P001", "patient", "  my knee hurts  ")
    b = _say(client, "P001", "nurse", "How bad is the pain?", name="Kim")
    assert a.status_code == 200 and a.json()["content"] == "my knee hurts" and a.json()["seq"] == 1
    assert b.json()["sender_name"] == "Kim" and b.json()["seq"] == 2
    thread = client.get("/chat/P001/messages").json()
    assert [(m["sender"], m["content"]) for m in thread["messages"]] == [("patient", "my knee hurts"),
                                                                        ("nurse", "How bad is the pain?")]
    assert [m["seq"] for m in client.get("/chat/P001/messages", params={"after_seq": 1}).json()["messages"]] == [2]


def test_chat_validation(client):
    _signed_up(client)
    assert _say(client, "P001", "robot", "hi").status_code == 422
    assert _say(client, "P001", "patient", "   ").status_code == 422
    assert _say(client, "P001", "patient", "x" * 2001).status_code == 422
    assert _say(client, "P001", "patient", "x" * 2000).status_code == 200
    assert _say(client, "P001", "nurse", "hello").status_code == 422        # a nurse must give a name
    assert _say(client, "P001", "Patient", "case is ignored").status_code == 200


def test_threads_unread_and_mark_read(client):
    _signed_up(client, "P001")
    _signed_up(client, "P002")
    _say(client, "P001", "patient", "one")
    _say(client, "P001", "patient", "two")
    _say(client, "P002", "patient", "hello")
    _say(client, "P002", "nurse", "hi", name="Kim")
    t = client.get("/chat/threads").json()
    assert t["count"] == 2 and t["unread_total"] == 3
    by_id = {x["patient_id"]: x for x in t["threads"]}
    assert by_id["P001"]["unread"] == 2 and by_id["P002"]["unread"] == 1
    assert client.get("/stats").json()["chat_unread"] == 3
    assert client.post("/chat/P001/read", params={"reviewed_by": " "}).status_code == 422
    assert client.post("/chat/P001/read", params={"reviewed_by": "Kim"}).json()["marked_read"] == 2
    assert client.get("/chat/threads").json()["unread_total"] == 1


def test_chat_threads_are_separate_per_patient(client):
    _signed_up(client, "P001")
    _signed_up(client, "P002")
    _say(client, "P001", "patient", "private to P001")
    assert client.get("/chat/P002/messages").json()["messages"] == []


# ---------------------------------------------------------------- API key and patient access codes
STAFF, PATIENT = {"X-API-Key": "staff-key"}, {"X-API-Key": "patient-key"}


@pytest.fixture()
def secure(client, monkeypatch):
    """The same client, with security switched on (as in docker-compose.aws.yml)."""
    monkeypatch.setattr(api, "API_KEY", "staff-key")
    monkeypatch.setattr(api, "PATIENT_API_KEY", "patient-key")
    api._code_failures.clear()
    return client


def _patient_check_in(client, pid, code=None):
    body = _check_in([{"name": "mild_cough", "severity": 3}], pid=pid)
    if code:
        body["access_code"] = code
    return client.post("/check-in", json=body, headers=PATIENT)


def _pcode(code):
    return {**PATIENT, "X-Patient-Code": code}


def test_security_off_by_default_keeps_everything_open(client):
    assert client.get("/stats").status_code == 200
    assert client.post("/check-in", json=_check_in([{"name": "cough", "severity": 3}])).json()["access_code"] is None
    assert client.get("/health").json()["security"].startswith("OFF")


def test_api_key_is_required_for_everything_but_health(secure):
    assert secure.get("/health").status_code == 200 and "API key" in secure.get("/health").json()["security"]
    for path in ("/stats", "/alerts/pending", "/chat/threads", "/notes/pending"):
        assert secure.get(path).status_code == 401
        assert secure.get(path, headers={"X-API-Key": "nope"}).status_code == 401
        assert secure.get(path, headers=STAFF).status_code == 200


def test_patient_key_cannot_reach_staff_endpoints(secure):
    for path in ("/stats", "/alerts/pending", "/chat/threads", "/notes/pending", "/patient/P001/history"):
        assert secure.get(path, headers=PATIENT).status_code == 403
    assert secure.post("/patients/P001/access-code", params={"issued_by": "x"}, headers=PATIENT).status_code == 403
    assert secure.post("/chat/P001/read", params={"reviewed_by": "x"}, headers=PATIENT).status_code == 403


def test_new_patient_gets_a_code_once_and_needs_it_afterwards(secure):
    first = _patient_check_in(secure, "NEW1").json()
    code = first["access_code"]
    assert code and len(code) == 11 and code[5] == "-"
    assert _patient_check_in(secure, "NEW1").status_code == 403                       # no code
    assert _patient_check_in(secure, "NEW1", "AAAAA-AAAAA").status_code == 403         # wrong code
    again = _patient_check_in(secure, "NEW1", code.lower())                            # case and hyphen do not matter
    assert again.status_code == 200 and again.json()["access_code"] is None


def test_id_created_by_staff_cannot_be_claimed_by_a_patient(secure):
    secure.post("/check-in", json=_check_in([{"name": "cough", "severity": 3}], pid="STAFF1"), headers=STAFF)
    r = _patient_check_in(secure, "STAFF1")
    assert r.status_code == 403 and "care team" in r.json()["detail"]
    issued = secure.post("/patients/STAFF1/access-code", params={"issued_by": "Kim"}, headers=STAFF).json()["access_code"]
    assert _patient_check_in(secure, "STAFF1", issued).status_code == 200


def test_issuing_a_new_code_replaces_the_old_one(secure):
    old = _patient_check_in(secure, "NEW1").json()["access_code"]
    new = secure.post("/patients/NEW1/access-code", params={"issued_by": "Kim"}, headers=STAFF).json()["access_code"]
    assert new != old
    assert secure.get("/chat/NEW1/messages", headers=_pcode(old)).status_code == 403
    assert secure.get("/chat/NEW1/messages", headers=_pcode(new)).status_code == 200
    assert secure.post("/patients/NOPE/access-code", params={"issued_by": "Kim"}, headers=STAFF).status_code == 404
    assert secure.post("/patients/NEW1/access-code", params={"issued_by": " "}, headers=STAFF).status_code == 422


def test_patient_chat_needs_the_patients_own_code(secure):
    c1 = _patient_check_in(secure, "NEW1").json()["access_code"]
    c2 = _patient_check_in(secure, "NEW2").json()["access_code"]
    body = {"sender": "patient", "content": "hello"}
    assert secure.post("/chat/NEW1/messages", json=body, headers=PATIENT).status_code == 403
    assert secure.post("/chat/NEW1/messages", json=body, headers=_pcode(c2)).status_code == 403   # someone else's code
    assert secure.post("/chat/NEW1/messages", json=body, headers=_pcode(c1)).status_code == 200
    assert secure.get("/chat/NEW1/messages", headers=PATIENT).status_code == 403
    assert secure.get("/chat/NEW1/messages", headers=_pcode(c2)).status_code == 403
    assert secure.get("/chat/NEW1/messages", headers=_pcode(c1)).json()["count"] == 1
    nurse_as_patient = {"sender": "nurse", "sender_name": "Kim", "content": "x"}
    assert secure.post("/chat/NEW1/messages", json=nurse_as_patient, headers=_pcode(c1)).status_code == 403


def test_staff_can_chat_without_a_code(secure):
    code = _patient_check_in(secure, "NEW1").json()["access_code"]
    secure.post("/chat/NEW1/messages", json={"sender": "nurse", "sender_name": "Kim", "content": "hi"}, headers=STAFF)
    assert secure.get("/chat/NEW1/messages", headers=STAFF).json()["count"] == 1
    assert secure.get("/chat/NEW1/messages", headers=_pcode(code)).json()["messages"][0]["sender"] == "nurse"


def test_too_many_wrong_codes_lock_the_id_for_a_while(secure):
    code = _patient_check_in(secure, "NEW1").json()["access_code"]
    for _ in range(api.CODE_MAX_FAILURES):
        assert secure.get("/chat/NEW1/messages", headers=_pcode("WRONGCODE1")).status_code == 403
    assert secure.get("/chat/NEW1/messages", headers=_pcode("WRONGCODE1")).status_code == 429
    assert secure.get("/chat/NEW1/messages", headers=_pcode(code)).status_code == 429     # even the right one, for now
    api._code_failures["NEW1"] = [t - api.CODE_LOCK_SECONDS - 1 for t in api._code_failures["NEW1"]]
    assert secure.get("/chat/NEW1/messages", headers=_pcode(code)).status_code == 200


def test_websockets_need_the_staff_key(secure):
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect):
        with secure.websocket_connect("/ws/alerts"):
            pass
    with pytest.raises(WebSocketDisconnect):
        with secure.websocket_connect("/ws/alerts", headers=PATIENT):
            pass
