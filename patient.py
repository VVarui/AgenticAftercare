"""
AI Aftercare: patient check-in page (a separate Streamlit app from the nurse dashboard).

Run locally:   streamlit run patient.py --server.port 8502      (docker compose starts it on port 8502)

What the patient does: fills in a plain-language check-in (this is the "sign-up": it creates the patient record), reads one
clear safety message, then chats with a nurse.
What the patient does NOT see: triage scores, red flags, the rules' reasoning, other patients, nurse alerts or notes.
Those stay on the nurse dashboard (demo.py). No AI writes anything the patient reads on this page.

Access: a patient who checks in with a NEW ID is given a one-time access code on screen. Checking in again or opening
the chat for that ID needs the code (the API enforces this when it runs with API_KEY / PATIENT_API_KEY set; this page
uses PATIENT_API_KEY, never the staff key). An ID created by staff gets its code from a nurse.

Prototype limits: the code is the only sign-in (no passwords, no identity check, an ID can be claimed by whoever types it
first), no text-message or phone channel, the chat is not watched in real time, no privacy review. Use synthetic data only.
"""
import os
from typing import Dict, List, Tuple

from demo import api_call as _staff_api_call, build_check_in_payload, run_live  # same helpers as the nurse dashboard

# Key for the PATIENT role of the API (can only check in and use one patient's chat, each with the patient's code).
PATIENT_API_KEY = os.getenv("PATIENT_API_KEY", "").strip()

# Optional: shown in the safety messages when set (for example CLINIC_PHONE="555-0100").
CLINIC_PHONE = os.getenv("CLINIC_PHONE", "").strip()

# How often the chat box looks for a new nurse reply, in seconds (needs a Streamlit with st.fragment).
CHAT_REFRESH_SECONDS = 4
CHAT_MAX_CHARS = 2000   # same limit as the API

# Plain-language label -> the symptom name the triage rules understand. Order is the order shown.
PATIENT_SYMPTOMS: List[Tuple[str, str]] = [
    ("Chest pain", "chest_pain"),
    ("Shortness of breath", "dyspnea"),
    ("Struggling to breathe", "difficulty_breathing"),
    ("Fainting or passing out", "loss_of_consciousness"),
    ("Heavy bleeding that will not stop", "severe_bleeding"),
    ("Allergic reaction (swelling, hives, trouble breathing)", "severe_allergic_reaction"),
    ("Confusion or unusual drowsiness", "altered_mental_status"),
    ("Severe headache", "severe_headache"),
    ("Belly pain", "abdominal_pain"),
    ("Fever", "fever"),
    ("Slight fever", "mild_fever"),
    ("Cough", "cough"),
    ("Mild cough", "mild_cough"),
    ("Mild headache", "mild_headache"),
    ("Nausea or vomiting", "nausea_vomiting"),
]

# Anything the rules cannot score is sent under this name. The API holds such check-ins at MONITOR and tells the
# nurse to read the patient's message, so "something else" is never reported as stable.
OTHER_LABEL = "Something else (describe it below)"
OTHER_NAME = "other_see_message"

CONDITION_CHOICES: Dict[str, str] = {
    "High blood pressure": "HTN",
    "Heart disease": "CAD",
    "COPD (lung disease)": "COPD",
    "Diabetes": "diabetes",
    "Asthma": "asthma",
}

EMERGENCY_BANNER = ("If you think this is an emergency, call 911 now. "
                    "This page is not monitored in real time and cannot send help.")
CHAT_NOTICE = ("A nurse will reply when one is available. Nobody watches this chat all the time, "
               "so do not wait for an answer if you feel worse: call 911 or your clinic.")


def api_call(method: str, path: str, timeout: float = 120.0, **kwargs):
    """demo.api_call, but identified as the patient page (and never as staff)."""
    headers = dict(kwargs.pop("headers", None) or {})
    headers["X-API-Key"] = PATIENT_API_KEY      # empty when not configured: the API then decides (open or 401)
    return _staff_api_call(method, path, timeout=timeout, headers=headers, **kwargs)


def _phone_hint() -> str:
    return f" Or call your clinic at {CLINIC_PHONE}." if CLINIC_PHONE else " Or call your clinic."


def guidance(urgency_level: str) -> Tuple[str, str]:
    """-> (box kind, message for the patient). Plain advice only: no score, no rule names, no medical reasoning."""
    level = (urgency_level or "").upper()
    if level == "EMERGENCY":
        return ("error", "Please call 911 or go to the nearest emergency room now. Do not wait for a call back. "
                         "Your care team has also been told.")
    if level == "URGENT":
        return ("warning", "A nurse should look at your check-in today and will contact you. "
                           "If you feel worse, or have trouble breathing, call 911." + _phone_hint())
    if level == "MONITOR":
        return ("info", "Thank you. Your care team has your check-in and will follow up within a day or two. "
                        "If you feel worse, send another check-in." + _phone_hint())
    return ("success", "Thank you. Your check-in was received. If anything changes, send another check-in.")


def build_patient_payload(patient_id: str, age: int, condition_labels: List[str], symptom_severity: Dict[str, int],
                          duration_hours: int, vitals: Dict[str, object], message: str) -> Dict:
    """Patient-form answers -> body for POST /check-in. `symptom_severity` is keyed by the plain-language label."""
    to_rule = dict(PATIENT_SYMPTOMS)
    to_rule[OTHER_LABEL] = OTHER_NAME
    symptoms = {to_rule[label]: sev for label, sev in symptom_severity.items() if label in to_rule}
    conditions = [CONDITION_CHOICES[c] for c in condition_labels if c in CONDITION_CHOICES]
    return build_check_in_payload(patient_id, age, conditions, [], symptoms, duration_hours or None, vitals, message)


def _box(st, kind: str, text: str):
    {"error": st.error, "warning": st.warning, "info": st.info, "success": st.success}[kind](text)


def code_headers(code: str) -> Dict[str, str]:
    return {"X-Patient-Code": code} if code else {}


def send_chat(pid: str, text: str, code: str = "") -> Tuple[bool, object]:
    """POST one patient message. -> (ok, message dict or error text)."""
    ok, data, status = api_call("POST", f"/chat/{pid}/messages", json={"sender": "patient", "content": text},
                                headers=code_headers(code))
    return ok, data


def failure_text(status: int) -> str:
    """Plain words for a refused check-in or chat call. Never shows server details."""
    if status == 403:
        return ("That patient ID and access code do not match. If this is your first time, choose an ID nobody has used. "
                "If you lost your code, ask your care team for a new one." + _phone_hint())
    if status == 429:
        return "Too many wrong codes. Please wait a few minutes and try again." + _phone_hint()
    return "We could not send your check-in. Please try again in a moment." + _phone_hint()


def section_check_in(st):
    st.subheader("How are you feeling today?")
    with st.form("patient_check_in"):
        c1, c2 = st.columns(2)
        patient_id = c1.text_input("Your patient ID (from your discharge papers)", "P001")
        age = c2.number_input("Your age", 0, 120, 62)
        access_code = st.text_input("Your access code (leave empty on your very first check-in; we will give you one)", "",
                                    type="password")
        conditions = st.multiselect("Do you have any of these? (optional)", list(CONDITION_CHOICES))
        chosen = st.multiselect("What symptoms are you having?", [label for label, _ in PATIENT_SYMPTOMS] + [OTHER_LABEL])
        sev_cols = st.columns(max(len(chosen), 1))
        severities = {label: sev_cols[i].slider(f"How bad is: {label}? (1 = very mild, 10 = the worst)", 1, 10, 3)
                      for i, label in enumerate(chosen)}
        duration = st.number_input("For how many hours have you had these symptoms?", 0, 500, 6)
        st.markdown("**If you measured any of these at home (optional, leave 0 if not):**")
        v1, v2, v3 = st.columns(3)
        vitals = {
            "temp": v1.number_input("Temperature (F)", 0.0, 110.0, 0.0, step=0.1),
            "heart_rate": v2.number_input("Pulse (beats per minute)", 0, 250, 0),
            "oxygen_sat": v3.number_input("Oxygen level (%)", 0, 100, 0),
        }
        message = st.text_area("Anything else you want your care team to know?", "")
        submitted = st.form_submit_button("Send my check-in")
    if not submitted:
        return
    if not patient_id.strip():
        st.warning("Please enter your patient ID.")
        return
    if not chosen:
        st.warning("Please choose at least one symptom. If none fit, choose 'Something else' and describe it.")
        return

    payload = build_patient_payload(patient_id, int(age), conditions, severities, int(duration), vitals, message)
    if access_code.strip():
        payload["access_code"] = access_code.strip()
    with st.spinner("Sending..."):
        ok, data, status = api_call("POST", "/check-in", json=payload)
    if not ok:
        st.error(failure_text(status))
        return

    pid = patient_id.strip()
    if st.session_state.get("patient_id") != pid:   # a different patient: forget the previous chat view
        st.session_state.pop("patient_last_seq", None)
    new_code = data.get("access_code") or ""
    st.session_state["patient_id"] = pid
    st.session_state["patient_code"] = new_code or access_code.strip()
    st.session_state["patient_new_code"] = new_code     # shown once, below the safety message
    st.session_state["patient_guidance"] = guidance(data.get("urgency_level"))
    if message.strip():   # the check-in note is also the first chat message, so the nurse sees it in the thread
        send_chat(pid, message.strip()[:CHAT_MAX_CHARS], st.session_state["patient_code"])


def section_result(st):
    shown = st.session_state.get("patient_guidance")
    if not shown:
        return
    _box(st, *shown)
    new_code = st.session_state.get("patient_new_code")
    if new_code:
        st.success(f"Your access code is **{new_code}**. Write it down now: you need it together with your patient ID to "
                   "check in again or to read your messages, and we cannot show it again. "
                   "If you lose it, ask your care team for a new one.")
    st.caption("Your care team has your check-in. You can message your nurse below.")


def _render_messages(st, pid: str, code: str = ""):
    ok, data, status = api_call("GET", f"/chat/{pid}/messages", headers=code_headers(code))
    if not ok:
        if status in (403, 429):
            st.warning("We could not open this chat: the access code is wrong or was replaced. "
                       "Enter your patient ID and code under 'Already checked in?'.")
        else:
            st.warning("We could not load your messages right now. They will appear when the connection is back.")
        return
    messages = data["messages"]
    if not messages:
        st.caption("No messages yet. Write to your nurse below.")
    for m in messages:
        mine = m["sender"] == "patient"
        with st.chat_message("user" if mine else "assistant"):
            if not mine:
                name = (m.get("sender_name") or "").strip()
                st.markdown(f"**Nurse {name}**" if name else "**Nurse**")
            st.write(m["content"])


def section_return(st):
    """Open the chat again without a new check-in (after closing the page): patient ID + access code."""
    if st.session_state.get("patient_id"):
        return
    with st.expander("Already checked in? Open your chat"):
        with st.form("patient_return"):
            pid = st.text_input("Your patient ID", "", key="return_pid")
            code = st.text_input("Your access code", "", type="password", key="return_code")
            opened = st.form_submit_button("Open my chat")
        if not opened:
            return
        if not pid.strip() or not code.strip():
            st.warning("Please enter both your patient ID and your access code.")
            return
        ok, data, status = api_call("GET", f"/chat/{pid.strip()}/messages", headers=code_headers(code.strip()))
        if not ok:
            st.error("That patient ID and access code do not match." if status in (403, 404) else failure_text(status))
            return
        st.session_state["patient_id"] = pid.strip()
        st.session_state["patient_code"] = code.strip()
        st.rerun()


def section_chat(st):
    pid = st.session_state.get("patient_id")
    if not pid:
        return
    code = st.session_state.get("patient_code", "")
    st.subheader("Message your nurse")
    st.caption(CHAT_NOTICE)
    run_live(st, lambda: _render_messages(st, pid, code), seconds=CHAT_REFRESH_SECONDS)
    text = st.chat_input("Type a message to your nurse")
    if not text:
        return
    if len(text) > CHAT_MAX_CHARS:
        st.warning(f"That message is too long (the limit is {CHAT_MAX_CHARS} characters). Please shorten it.")
        return
    ok, data = send_chat(pid, text, code)
    if ok:
        st.rerun()
    else:
        st.error("We could not send your message. Please try again." + _phone_hint())


def main():
    import streamlit as st

    st.set_page_config(page_title="AI Aftercare: check-in", page_icon="🩺", layout="centered")
    st.title("AI Aftercare: patient check-in")
    st.error(EMERGENCY_BANNER)
    st.caption("Prototype for a course project. Use made-up information only.")
    section_check_in(st)
    section_result(st)
    section_return(st)
    section_chat(st)


if __name__ == "__main__":
    main()
