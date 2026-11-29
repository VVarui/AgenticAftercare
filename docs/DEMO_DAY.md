# Demo day checklist (20 minutes, live demo on the AWS GPU server)

## The day before
- [ ] EC2: start the instance (`AgenticAftercare`), wait for "Running", give the containers 3 minutes. The address does not change (Elastic IP).
- [ ] Open the dashboard (`https://<your-site>`, user `nurse` and your password) and the patient page (`https://patient.<your-site>`). If one does not load, see "If something breaks".
- [ ] Generate one real note (Conversation and note tab, a sample from `docs/sample_conversations.txt`). The first note after a start takes a couple of minutes while the model loads onto the GPU. Write down how long it took.
- [ ] In the Draft note review tab, reject the warm-up draft so it does not clutter the demo.
- [ ] Rehearse the demo below twice. Take screenshots of a good run (alert, a note with flags, the System tab). They are your fallback.
- [ ] Decide what you will say about the metrics (see "Say these out loud"): the slides still list ROUGE/BLEU/section coverage as pending.
- [ ] Put the repo link, the user guide and the experiment log in the final package.

## One hour before
- [ ] **Start the instance at least an hour before you present** (or leave it running overnight: about $1 an hour). The first request after a start is slow.
- [ ] The dashboard System tab must say note generation is `enabled`.
- [ ] You do not need SSH on demo day: the site works from any network. (If you want SSH from school, set the security group's SSH rule to that network's IPv4 `/32` first.)
- [ ] Open the patient page and the nurse dashboard in two windows, side by side. Type your name in the dashboard sidebar. Set the browser zoom for the back row.

## Server facts (read once)
- The security keys are ON here, so a patient checking in with a **new ID gets a one-time access code on screen**. Write it down: the same ID needs it for the next check-in or to reopen the chat. Use a new ID for each rehearsal, or reuse the same ID and type its code in the check-in form.
- The database is on the server's disk and **survives a stop and start**: rehearsal patients stay in it. Use fresh IDs on the day.
- Both pages sit behind one shared login (user `nurse`). Synthetic data only.
- **Stop the instance after the demo** (see "After the demo").

## Suggested running order (20 minutes)
| Min | What | Notes |
|---|---|---|
| 0-2 | The problem: nurses re-type notes and triage by hand; what this prototype is and is not | Say "prototype, synthetic data, not a medical device" once, early |
| 2-5 | Architecture: patient page, nurse dashboard, API, database, models | One diagram (README) |
| 5-8 | The model: Llama-2-7B + LoRA, the v4 stop-token fix, honest results | See "Say these out loud" |
| 8-15 | **Live demo** (below) | |
| 15-17 | Limits and next steps: clinician validation, staff accounts and patient identity checks, HIPAA, notifications | Mention the production gaps in the README |
| 17-20 | Questions | |

## The live demo (about 8 minutes)
1. **Patient page:** a new Patient ID (for example `DEMO1`), symptom *Chest pain*, severity 9. Send. The patient sees "Call 911 or go to the emergency room now", no scores, and a **one-time access code**. Write it down.
2. **Nurse dashboard, Nurse alerts:** the emergency appears with the reasons. Click Acknowledge (your name must be in the sidebar). Point out that the triage is fixed rules, not AI.
3. **Patient page again:** same ID, type the access code, *Mild cough*, severity 3, 24 hours. The patient gets "check-in received". No alert is created.
4. **Something else:** same ID and code, choose *Something else*, type "my wound smells bad". The check-in is held at MONITOR and the nurse is told to read it. This shows why free text is never reported as stable. The text also arrives as the first chat message.
5. **Live chat:** on the patient page, scroll to *Message your nurse* and write "It is getting worse". On the dashboard, the **Patient messages** tab title shows an unread count; open it, read the thread, write a reply. Within a few seconds the reply appears on the patient page. Point out the "nobody watches this chat all the time" notice. Optional: show **Already checked in? Open your chat** in a private window with the ID and code, and the nurse's **Give a patient an access code** for a lost code.
6. **Conversation and note tab:** paste a sample conversation from `docs/sample_conversations.txt`, Load conversation, **Generate draft note**.
7. **Draft note review:** read the draft next to the conversation. Show a quality flag if one fired. Find one unsupported detail and delete it. Approve.
8. **System tab:** show the feedback record (draft versus final text). This is how model quality would be measured later.

## Say these out loud
- v4 did **not** beat the unmodified base model on the standard text-overlap score (ROUGE-1, about 0.44 for v4). It wrote the expected note sections more often, and it invented more numbers than the base model (the invented-number proxy: v4 0.51-0.68 versus base 0.26-0.39, on 18-19 conversations, one run each).
- The "flags fell from 15 of 16 to 1 of 16" result counts stop failures (runaway text, cut-off notes, repeats), **not** hallucinations.
- A v5 model trained on grounded notes was tested and did worse, so v4 stayed. The retrained v4 adapter was not re-measured.
- The triage rules have not been reviewed by a clinician. Vitals alone (for example oxygen 88) do not trigger a rule yet.
- Security is demo level: API keys, a shared login and per-patient access codes, but no staff accounts, no patient identity checks and no HIPAA review.

## If something breaks
| Problem | Do this |
|---|---|
| Site does not load | EC2: is the instance Running? Wait 3 minutes after a start. Over SSH: `cd ~/AgenticAftercare && docker compose -f docker-compose.aws.yml ps`, then `up -d` if something is down. Show your screenshots meanwhile |
| Certificate or login problem | `docker logs ai-aftercare-caddy --tail 30`. Check you use `https://` and the `nurse` login |
| Note generation fails or is too slow | Set `NOTE_DEMO_MODE=1` in `.env` and run `docker compose -f docker-compose.aws.yml up -d api`: recorded v4 notes, clearly labelled DEMO. Say so |
| Instance will not start (no capacity) | Try again in a few minutes; use the screenshots or run locally in demo mode |
| Wi-Fi is bad | Run the stack on your own PC in demo mode (`docker compose -p ai-aftercare up -d`), same screens, recorded notes |

## After the demo
- [ ] **Stop the instance** (EC2, Instance state, Stop). The GPU bills until you do. A stopped instance still costs about $15 a month for the disk and the Elastic IP.
- [ ] When the project is truly finished: terminate the instance, release the Elastic IP, delete leftover volumes, and check Billing the next day.
