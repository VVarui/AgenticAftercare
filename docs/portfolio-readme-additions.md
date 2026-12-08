<!-- Paste these sections into README.md (edit as needed). -->

## My role
Team project. I was responsible for coding, building, fine-tuning and AWS engineering.

## Notes and resources
- [`notes/lora-fine-tuning.md`](notes/lora-fine-tuning.md)
- [`notes/triage-and-safety.md`](notes/triage-and-safety.md)
- [`notes/aws-deployment.md`](notes/aws-deployment.md)
- [`resources.md`](resources.md)

## Patient AI chat and alerts
Patients can chat with an AI care assistant (one ongoing conversation per patient). Nurses monitor it from the dashboard's **Conversation & note** tab and can generate a draft note from it. Red-flag wording raises a nurse alert using fixed keyword rules. Nurse replies go through the separate Patient messages tab.

## Check-in to nurse
Submitted check-ins appear in the nurse **Check-in** tab, which prefills the form and re-scores without saving a duplicate.

## Draft note backends
- Default: the fine-tuned Llama-2-7B + LoRA v4 model (needs about 13 GB of GPU memory).
- `NOTE_BACKEND=ollama`: summarizes the live conversation with the Ollama chat model. This fits a 15 GB T4 but is a stock model, not the fine-tuned one.
- `NOTE_DEMO_MODE=1`: returns recorded v4 notes labelled DEMO.

## Deployment status
Tested on an AWS EC2 GPU instance (see [`notes/aws-deployment.md`](notes/aws-deployment.md)). Replace the older "not yet tested on a real AWS account" line with this.
