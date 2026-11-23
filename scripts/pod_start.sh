#!/usr/bin/env bash
# One command to bring everything up on a RunPod GPU pod. Safe to run twice (it skips what is already running).
#
#   bash scripts/pod_start.sh                 # API + nurse dashboard + patient page + warm-up note
#   WITH_CHAT=1 bash scripts/pod_start.sh     # also install/start Ollama (only for the dashboard's optional AI chat)
#   bash scripts/pod_start.sh check           # only show what is running (use this before you leave the pod)
#
# Run it from the project folder on the pod (for example /workspace/ai-aftercare).
# Untested on a fresh pod at the time of writing: read the output and send me anything that fails.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Everything big goes on the persistent /workspace volume, so a stopped-and-restarted pod does not re-download it.
export HF_HOME=/workspace/hf
export NOTE_ADAPTER_PATH="$ROOT/models/llama-2-aftercare-v4"
export NOTE_BASE_MODEL=NousResearch/Llama-2-7b-chat-hf
export OLLAMA_MODELS=/workspace/ollama
unset POSTGRES_URL
LOGS=/workspace/logs
mkdir -p "$HF_HOME" "$LOGS"

STREAMLIT_FLAGS="--server.address 0.0.0.0 --server.headless true --server.enableCORS false --server.enableXsrfProtection false"

show_status() {
  echo "---- tmux sessions"; tmux ls 2>/dev/null || echo "NONE RUNNING"
  echo "---- API health"; curl -s --max-time 5 localhost:8000/health || echo "API NOT ANSWERING"
  echo; echo "---- GPU memory"; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU visible"
  echo "---- pages"
  for p in 8501 8502; do
    curl -s -o /dev/null --max-time 5 -w "port $p -> HTTP %{http_code}\n" "localhost:$p/_stcore/health" || echo "port $p NOT ANSWERING"
  done
}

if [ "${1:-}" = "check" ]; then show_status; exit 0; fi

start_session() {   # name, command
  if tmux has-session -t "$1" 2>/dev/null; then echo "  $1: already running"; else
    tmux new-session -d -s "$1" "$2" && echo "  $1: started"; fi
}

echo "== 0/6 checks"
[ -f "$NOTE_ADAPTER_PATH/adapter_model.safetensors" ] || { echo "ADAPTER MISSING at $NOTE_ADAPTER_PATH"; exit 1; }
command -v tmux >/dev/null || { apt-get update -qq && apt-get install -y -qq tmux; }
python - <<'PY' || { echo "GPU CHECK FAILED"; exit 1; }
import torch
assert torch.cuda.is_available(), "no CUDA GPU visible"
x = torch.ones(2, 2, device="cuda"); assert (x @ x).sum().item() == 8.0
print("  GPU OK:", torch.cuda.get_device_name(0))
PY

echo "== 1/6 python packages (fast if already installed; a few minutes on a fresh pod)"
pip install -q "transformers==4.44.2" "peft==0.12.0" "accelerate==0.33.0" sentencepiece protobuf "numpy<2" \
    fastapi "uvicorn[standard]" pydantic requests httpx psutil streamlit "pyarrow==17.0.0" || { echo "PIP FAILED"; exit 1; }

if [ "${WITH_CHAT:-0}" = "1" ]; then
  echo "== 2/6 Ollama (dashboard AI chat)"
  command -v ollama >/dev/null || { apt-get install -y -qq zstd curl >/dev/null 2>&1; curl -fsSL https://ollama.com/install.sh | sh; }
  start_session ollama "OLLAMA_MODELS=$OLLAMA_MODELS ollama serve 2>&1 | tee $LOGS/ollama.log"
  sleep 6
  ollama pull llama2 || echo "  WARNING: could not pull llama2; the dashboard AI chat will use canned replies"
else
  echo "== 2/6 Ollama skipped (the patient-nurse chat does not need it; set WITH_CHAT=1 for the dashboard AI chat)"
fi

echo "== 3/6 API"
start_session api "cd $ROOT && HF_HOME=$HF_HOME NOTE_ADAPTER_PATH=$NOTE_ADAPTER_PATH NOTE_BASE_MODEL=$NOTE_BASE_MODEL python -m uvicorn api:app --host 0.0.0.0 --port 8000 2>&1 | tee $LOGS/api.log"
for i in $(seq 1 60); do curl -sf --max-time 3 localhost:8000/health >/dev/null && break; sleep 2; done
curl -s localhost:8000/health || { echo "API DID NOT START: see $LOGS/api.log"; exit 1; }; echo

echo "== 4/6 pages"
start_session ui      "cd $ROOT && API_URL=http://localhost:8000 streamlit run demo.py --server.port 8501 $STREAMLIT_FLAGS 2>&1 | tee $LOGS/ui.log"
start_session patient "cd $ROOT && API_URL=http://localhost:8000 env -u API_KEY streamlit run patient.py --server.port 8502 $STREAMLIT_FLAGS 2>&1 | tee $LOGS/patient.log"
sleep 8

echo "== 5/6 warm-up note (loads the model onto the GPU; first time after a fresh pod takes minutes)"
python - <<'PY'
import json, time, requests
base = "http://localhost:8000"
turns = [
    {"role": "doctor", "content": "How is your recovery going after the knee replacement?"},
    {"role": "patient", "content": "Pretty good. The pain is about a four out of ten."},
    {"role": "doctor", "content": "Any swelling, redness or drainage at the incision?"},
    {"role": "patient", "content": "A little swelling but no redness and no drainage."},
]
t0 = time.time()
r = requests.post(f"{base}/conversation/import", json={"patient_id": "WARMUP", "turns": turns}, timeout=60)
r.raise_for_status()
sid = r.json()["session_id"]
n = requests.post(f"{base}/conversation/{sid}/note", timeout=1800)
print(f"  status {n.status_code} after {time.time() - t0:.0f} s")
if n.ok:
    d = n.json()
    print("  flags:", d.get("quality_flags"))
    print("  draft:", (d.get("draft_text") or "")[:300].replace("\n", " "))
else:
    print("  FAILED:", n.text[:400])
PY

echo "== 6/6 status"
show_status
echo
echo "Open the links from the pod's Connect panel (ports 8000, 8501, 8502)."
echo "A draft for patient WARMUP now sits in the Draft note review tab: reject it before the demo."
