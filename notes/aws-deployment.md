# Notes: deploying a GPU LLM stack on AWS EC2

## Architecture
One GPU EC2 instance running Docker Compose (`docker-compose.aws.yml`): API (FastAPI), nurse dashboard and patient app (Streamlit), PostgreSQL, Redis, Ollama (patient chat model), and Caddy for HTTPS. An Elastic IP gives a stable address.

## Problems hit and what fixed them
| Problem | Cause | Fix |
|---|---|---|
| `InsufficientInstanceCapacity` on start | AWS had no free instance of that type in the Availability Zone | Retry, try another instance type, or launch from an AMI in another AZ |
| `VcpuLimitExceeded` | New accounts have a small G-instance vCPU quota (4) | Use a 4-vCPU type or request a quota increase early |
| `nvidia-container-cli: driver/library version mismatch` | OS updated the NVIDIA libraries while an older kernel module was loaded | `sudo reboot`, then check `nvidia-smi` |
| API unreachable ("cannot resolve `api`") | Containers did not come back after stop/start, or the API waited on an unhealthy Ollama | Start the stack with the AWS compose file and check `docker ps` |
| Ollama on CPU only | Stack recreated with the wrong compose file, which had no GPU access | Always use `docker compose -f docker-compose.aws.yml` |
| Ollama had no models | Models were never pulled into the volume | `docker exec ai-aftercare-ollama ollama pull llama2` |
| Note generation out-of-memory (`offload_dir` error) | The 13 GB note model and the Ollama chat model cannot share a 15 GB T4 | Use a 24 GB GPU (g5), or serve notes with the chat model on the T4 |

## Lessons
- Size models against GPU memory first: Llama-2-7B in fp16 is about 13 GB before any other process uses the GPU.
- Request quota increases and test capacity before a deadline, not during it.
- Stopped instances keep their disk and Elastic IP; terminating deletes the volume.
- Persist model files in a named Docker volume, and verify with `ollama list` after every restart.
- Keep a documented fallback (a recorded-output demo mode labelled DEMO) so a demo never depends on one GPU starting.
- Take a database backup (`pg_dump`) before any cleanup, and never use `TRUNCATE ... CASCADE` blindly; list the tables first.
- Never commit `.env`, `.pem` files, database backups or access codes.
