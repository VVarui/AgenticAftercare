# Notes: LoRA fine-tuning for clinical note drafting

## The task
Turn a finished doctor-patient conversation into a structured draft clinical note that a nurse reviews, edits and approves.

## Setup used in this project
- Base model: Llama-2-7B-chat (`NousResearch/Llama-2-7b-chat-hf`, a mirror of Meta's Llama 2).
- Method: LoRA (low-rank adapters), r=16, alpha=32. Only the small adapter weights are trained; the 7B base stays frozen.
- Data: MTS-Dialog and ACI-Bench (not redistributed in this repo; check each licence).
- Training script: `training/train_v4.py`.

## Key ideas
- **Why LoRA:** full fine-tuning of 7B parameters needs far more GPU memory. LoRA adds small low-rank matrices to selected layers, so training fits on a single GPU and the result is a small adapter file instead of a new 13 GB model.
- **Adapter, not a new model:** at inference the adapter is loaded on top of the base model (`note_generator_aftercare.py`).
- **Output guards:** generated notes are checked for repetition, truncation, runaway dialogue and very short output. Any flag marks the draft low-confidence for the nurse.

## What went wrong and what I learned
- **Stop-token bug (v3):** the end-of-sequence token was masked out of the training loss, so the model never learned to stop and notes ran on. v4 fixed it: 15 of 16 test notes with stop failures dropped to 1 of 16.
- **Fine-tuning taught structure, not facts.** On ACI-Bench (3 test sets, one run each) v4 did not beat the untouched base model on ROUGE-1 (0.42-0.46 vs 0.46-0.50). It did win on section coverage (0.25-0.26 vs 0.04 on two sets), but it wrote more unsupported numbers than the base model.
- **A cleaner-data experiment (v5) was worse.** Training on notes with unsupported sentences removed scored lower, so it was not adopted.
- **Evaluation caveats:** small test sets, a single run, and no clinician validation. The retrained adapter used in the deployed project has not been re-measured.

## Practical lessons
- Check the loss mask (especially the stop token) before blaming the model.
- ROUGE alone hides what matters in clinical text; check section coverage and unsupported facts too.
- Always keep a human reviewer in the loop for generated clinical text.

See `docs/EXPERIMENTS.md` for the full experiment log.
