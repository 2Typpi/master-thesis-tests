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
SCENES_DIR="${SCENES_DIR:-data/scenes_v1}"
PORT="${PORT:-11434}"
# Big files (binary + model weights) go to a workspace / $TMPDIR-independent location, not to the small $HOME quota.
WS_DIR="$(ws_find cable_grasp)"
CACHE_ROOT="${CACHE_ROOT:-$WS_DIR/ollama_cache}"
OLLAMA_BIN="${OLLAMA_BIN:-$(command -v ollama || echo "$CACHE_ROOT/bin/ollama")}"
PYTHON="${PYTHON:-python3}"                         # needs numpy + requests; e.g. PYTHON=$HOME/venvs/vlm/bin/python
# ---------------------------------------------------------------------------------------------------------------

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm/logs "$CACHE_ROOT"
export OLLAMA_MODELS="$CACHE_ROOT/models"
export OLLAMA_HOST="127.0.0.1:$PORT"
mkdir -p "$OLLAMA_MODELS"

echo "node=$(hostname) job=${SLURM_JOB_ID:-local} model=$MODEL scenes=[$SCENES] repo=$PWD"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "WARNING: no GPU visible"

# ---- 1. ollama binary (only downloaded if neither on PATH nor in the cache) -----------------------------------
if [ ! -x "$OLLAMA_BIN" ]; then
    echo "ollama not found, downloading into $CACHE_ROOT (needs outbound internet from the node)"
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
"$OLLAMA_BIN" serve > "slurm/logs/ollama_serve_${SLURM_JOB_ID:-local}.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill "$OLLAMA_PID" 2>/dev/null || true' EXIT

for i in $(seq 1 60); do
    curl -fs "http://127.0.0.1:$PORT/api/version" >/dev/null && break
    kill -0 "$OLLAMA_PID" 2>/dev/null || { echo "ollama serve died, see slurm/logs/ollama_serve_*.log"; exit 1; }
    sleep 2
done
curl -fs "http://127.0.0.1:$PORT/api/version" >/dev/null || { echo "ollama did not come up"; exit 1; }

# ---- 3. model (cached in $OLLAMA_MODELS after the first run) --------------------------------------------------
"$OLLAMA_BIN" pull "$MODEL"

# ---- 4. scenes: generate_scenes writes DONE (= state SHA) last and run_vlm skips scenes without it. DONE is
#         git-ignored, so a git checkout has none; only then create it (empty) for scenes whose files are all there.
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
