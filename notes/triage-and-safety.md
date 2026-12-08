# Notes: triage rules, alerts and safety design

## Rules decide urgency, not the language model
`triage_scorer.py` scores symptoms and vitals with fixed, explainable rules. Every score comes with its reasoning, a confidence value, red flags and a recommended action. Reasons for not using an LLM here:
- Results are repeatable and can be audited.
- A nurse can see exactly why a case was flagged.
- A model that hallucinates should never be the thing deciding urgency.

## Flow of a check-in
1. Patient submits symptoms (with severity, duration), optional vitals and a message.
2. The scorer returns a level, score, reasoning and whether a nurse alert is needed.
3. The check-in and any alert are saved **before** the slow LLM call, so an urgent alert is never lost if the model hangs or fails.
4. The LLM writes a friendly reply for the patient. It does not change the triage result.
5. Unknown symptom names are reported back and held at MONITOR instead of silently scoring as stable.

## Vitals left blank
A vital left at 0 in the form means "not measured" and is sent as missing, so a 0 SpO2 is never scored as a real reading.

## Nurse side
- Nurse alerts tab lists pending alerts; a nurse acknowledges them (recorded with name and time).
- Check-in tab can load a patient's submitted check-in, prefill the form and re-score without creating a duplicate record or alert (`POST /check-in/preview` scores without saving).

## Patient AI chat with nurse monitoring
- Each patient has one ongoing conversation with the AI assistant; the nurse watches it read-only and can generate a draft note from it.
- The patient is told the care team can see the conversation and to call 911 in an emergency.
- Fixed keyword rules (not the LLM) raise a nurse alert for red-flag wording such as chest pain, trouble breathing, self-harm, fainting, stroke signs and heavy bleeding. Only one pending chat alert per patient at a time, to avoid spam.
- Known limit: keyword matching misses paraphrases and can fire on negations. It is a safety net on top of check-in triage, not a replacement.
- Nurse advice to the patient goes through the separate Patient messages tab.

## Access control
- Two API keys: staff and patient. The patient key can reach only the check-in and the patient's own chat routes.
- Patients prove their ID with an access code; repeated wrong codes are rate limited.
- Generic conversation endpoints stay closed to the patient key so one patient cannot read another's session.

## Limits (be honest in a portfolio)
Prototype on synthetic data. No clinician validation. Real patient data would bring HIPAA obligations (agreements with every host, access control, audit review) that this project does not meet.
