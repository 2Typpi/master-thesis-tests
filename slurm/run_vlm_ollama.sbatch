#!/bin/bash
# Run the VLM evaluation (minimal prompts P1-P6) against a local Ollama server on one GPU node of bwUniCluster.
#
#   sbatch slurm/run_vlm_ollama.sbatch                      # defaults: scenes 0-4 = 30 requests, qwen2.5vl:3b
#   SCENES="0 1 2 3 4 5 6 7 8 9" sbatch slurm/run_vlm_ollama.sbatch
#   MODEL=qwen2.5vl:7b sbatch slurm/run_vlm_ollama.sbatch
#   sbatch --partition=gpu_a100_il slurm/run_vlm_ollama.sbatch   # command-line options override the #SBATCH lines
#
# Submit from the repo root (sbatch copies the script, so the repo is found via $SLURM_SUBMIT_DIR).
# Re-submitting resumes: run_vlm skips (scene, prompt) rows already in the output JSONL.
#
# Partition/GPU names: check `sinfo_t_idle` / the bwUniCluster wiki for your cluster generation and adjust.
# dev_gpu_h100 is the short development queue (<= 30 min); for a longer run use gpu_h100 and raise --time.

#SBATCH --job-name=vlm-ollama
#SBATCH --partition=dev_gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -euo pipefail

# ---- settings (override via environment at submit time) -------------------------------------------------------
MODEL="${MODEL:-qwen2.5vl:3b}"
SCENES="${SCENES:-0 1 2 3 4}"                       # 5 scenes x 6 prompts = 30 requests (same as the local run)
SCENES_DIR="${SCENES_DIR:-data/scenes_v2}"
PORT="${PORT:-$((11435 + (${SLURM_JOB_ID:-0} % 1000)))}"

# Store cache and models in the cable_grasp workspace instead of $HOME.
DEFAULT_WS="$(ws_find cable_grasp 2>/dev/null || echo "/pfs/work9/workspace/scratch/ul_qrm49-cable_grasp")"
CACHE_ROOT="${CACHE_ROOT:-$DEFAULT_WS/ollama_cache}"
PYTHON="${PYTHON:-$DEFAULT_WS/venv_vlm/bin/python}" # needs numpy + requests; e.g. PYTHON=$HOME/venvs/vlm/bin/python
# ---------------------------------------------------------------------------------------------------------------

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm/logs "$CACHE_ROOT"
export OLLAMA_MODELS="$CACHE_ROOT/models"
export OLLAMA_HOST="127.0.0.1:$PORT"
mkdir -p "$OLLAMA_MODELS"

echo "node=$(hostname) job=${SLURM_JOB_ID:-local} model=$MODEL scenes=[$SCENES] cache=$CACHE_ROOT repo=$PWD"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "WARNING: no GPU visible"

# ---- 1. load ollama module (fallback to cached binary if needed) ----------------------------------------------
if command -v module >/dev/null 2>&1; then
    module load cs/ollama || true
    module load devel/python/3.11.7-gnu-14.2 || true
fi
OLLAMA_BIN="${OLLAMA_BIN:-$(command -v ollama || echo "$CACHE_ROOT/bin/ollama")}"
if [ ! -x "$OLLAMA_BIN" ]; then
    echo "ollama not found, downloading into $CACHE_ROOT"
    mkdir -p "$CACHE_ROOT/dl"
    if curl -fsSL -o "$CACHE_ROOT/dl/ollama.tar.zst" https://ollama.com/download/ollama-linux-amd64.tar.zst; then
        tar --zstd -xf "$CACHE_ROOT/dl/ollama.tar.zst" -C "$CACHE_ROOT"
    else
        curl -fsSL -o "$CACHE_ROOT/dl/ollama.tgz" https://ollama.com/download/ollama-linux-amd64.tgz
        tar -xzf "$CACHE_ROOT/dl/ollama.tgz" -C "$CACHE_ROOT"
    fi
    OLLAMA_BIN="$CACHE_ROOT/bin/ollama"
fi
"$OLLAMA_BIN" --version

# ---- 2. start the server, make sure it is killed when the job ends --------------------------------------------
SERVE_LOG="slurm/logs/ollama_serve_${SLURM_JOB_ID:-local}.log"
"$OLLAMA_BIN" serve > "$SERVE_LOG" 2>&1 &
OLLAMA_PID=$!
trap 'kill "$OLLAMA_PID" 2>/dev/null || true' EXIT

for i in $(seq 1 60); do
    curl -fs "http://127.0.0.1:$PORT/api/version" >/dev/null && break
    kill -0 "$OLLAMA_PID" 2>/dev/null || { echo "ollama serve died, see $SERVE_LOG"; exit 1; }
    sleep 2
done
curl -fs "http://127.0.0.1:$PORT/api/version" >/dev/null || { echo "ollama did not come up, see $SERVE_LOG"; exit 1; }

# ---- 3. model (uses pre-pulled weights in $OLLAMA_MODELS if already present) ----------------------------------
"$OLLAMA_BIN" pull "$MODEL"

# ---- 4. scenes: ensure DONE marker exists for complete scenes ------------------------------------------------
for s in $SCENES; do
    d=$(printf '%s/scene_%03d' "$SCENES_DIR" "$s")
    if [ -f "$d/rgb.png" ] && [ -f "$d/gt.json" ]; then
        if [ ! -f "$d/DONE" ]; then
            echo "note: $d/DONE missing (git-ignored), creating an empty marker"
            : > "$d/DONE"
        fi
    else
        echo "ERROR: $d is missing rgb.png/gt.json (is data/scenes_v1 on the cluster?)"; exit 1
    fi
done

# ---- 5. run ---------------------------------------------------------------------------------------------------
OUT="vlm_eval/results/$(basename "$SCENES_DIR")__${MODEL//[^A-Za-z0-9._-]/_}__minimal__cluster.jsonl"
"$PYTHON" -m vlm_eval.run_vlm "$SCENES_DIR" \
    --base-url "http://127.0.0.1:$PORT/v1" \
    --model "$MODEL" \
    --prompt-style minimal \
    --scenes $SCENES \
    --workers 1 \
    --out "$OUT"

echo "finished, results in $OUT"
