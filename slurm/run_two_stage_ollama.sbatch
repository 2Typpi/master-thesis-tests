#!/bin/bash
# Two-stage VLM grasp point (vlm_eval.two_stage: bounding box on the whole image -> point on a zoomed crop of the box) against a local
# Ollama server on one GPU node of bwUniCluster. Same setup as run_vlm_ollama.sbatch; after the run it scores the boxes and the hits.
#
#   sbatch slurm/run_two_stage_ollama.sbatch                      # defaults: scenes 0-4 = 30 rows (60 requests), qwen2.5vl:3b
#   SCENES="0 1 2 3 4 5 6 7 8 9" sbatch slurm/run_two_stage_ollama.sbatch
#   SCENES="" sbatch --time=04:00:00 --partition=gpu_h100 slurm/run_two_stage_ollama.sbatch   # all scenes of SCENES_DIR (900 rows)
#   MODEL=qwen2.5vl:7b sbatch slurm/run_two_stage_ollama.sbatch
#   DUMP=1 sbatch slurm/run_two_stage_ollama.sbatch               # also write debug images (box, crop, true cable, point) to slurm/dumps/<job>/
#
# Submit from the repo root (sbatch copies the script, so the repo is found via $SLURM_SUBMIT_DIR).
# Re-submitting resumes: two_stage skips (scene, prompt) rows already in the output JSONL.
#
# IMPORTANT: crops are sent at >= 896 px because the Ollama version tested locally silently upscales smaller images to 896 px and answers
# in that coordinate space (vlm_eval/crop.py, MIN_OUT_SIDE). The cluster's Ollama may be a different version: the log prints the version;
# if boxes look scaled in the debug images (DUMP=1), re-check with a synthetic image before trusting a full run.
#
# Run it as CPU+GPU: the stage-2 PYTHON needs numpy + requests + Pillow (the venv of run_vlm_ollama.sbatch usually lacks Pillow).
# Partition/GPU names: see run_vlm_ollama.sbatch. Local latency was ~25-30 s per row (2 requests); a GPU node should be far faster.

#SBATCH --job-name=vlm-two-stage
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
SCENES="${SCENES-0 1 2 3 4}"                        # "-" (not ":-"): an explicitly empty SCENES means all scenes
SCENES_DIR="${SCENES_DIR:-data/scenes_v2}"
WORKERS="${WORKERS:-1}"
DUMP="${DUMP:-0}"
PORT="${PORT:-$((11435 + (${SLURM_JOB_ID:-0} % 1000)))}"

# Store cache and models in the cable_grasp workspace instead of $HOME.
DEFAULT_WS="$(ws_find cable_grasp 2>/dev/null || echo "/pfs/work9/workspace/scratch/ul_qrm49-cable_grasp")"
CACHE_ROOT="${CACHE_ROOT:-$DEFAULT_WS/ollama_cache}"
PYTHON="${PYTHON:-$DEFAULT_WS/venv_vlm/bin/python}" # needs numpy + requests + Pillow
# ---------------------------------------------------------------------------------------------------------------

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm/logs "$CACHE_ROOT"
export OLLAMA_MODELS="$CACHE_ROOT/models"
export OLLAMA_HOST="127.0.0.1:$PORT"
mkdir -p "$OLLAMA_MODELS"

echo "node=$(hostname) job=${SLURM_JOB_ID:-local} model=$MODEL scenes=[$SCENES] cache=$CACHE_ROOT repo=$PWD"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "WARNING: no GPU visible"

# ---- 0. python deps ---------------------------------------------------------------------------------------------
if command -v module >/dev/null 2>&1; then
    module load devel/python/3.11.7-gnu-14.2 || true
fi
"$PYTHON" -c "import numpy, requests, PIL" 2>/dev/null || {
    echo "ERROR: $PYTHON lacks numpy/requests/Pillow. Fix: $PYTHON -m pip install numpy requests pillow   (or set PYTHON=...)"; exit 1; }
"$PYTHON" -m vlm_eval.crop   # self-check of the crop <-> original-pixel mapping

# ---- 1. load ollama module (fallback to cached binary if needed) ----------------------------------------------
if command -v module >/dev/null 2>&1; then
    module load cs/ollama || true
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
echo "ollama server version: $(curl -fs "http://127.0.0.1:$PORT/api/version")"

# ---- 3. model (uses pre-pulled weights in $OLLAMA_MODELS if already present) ----------------------------------
"$OLLAMA_BIN" pull "$MODEL"

# ---- 4. scenes: ensure DONE marker exists for complete scenes ------------------------------------------------
if [ -n "$SCENES" ]; then
    CHECK="$SCENES"
else
    CHECK="$(ls "$SCENES_DIR" | sed -n 's/^scene_0*\([0-9][0-9]*\)$/\1/p; s/^scene_000$/0/p' | sort -un)"
fi
for s in $CHECK; do
    d=$(printf '%s/scene_%03d' "$SCENES_DIR" "$s")
    if [ -f "$d/rgb.png" ] && [ -f "$d/gt.json" ]; then
        if [ ! -f "$d/DONE" ]; then
            echo "note: $d/DONE missing (git-ignored), creating an empty marker"
            : > "$d/DONE"
        fi
    else
        echo "ERROR: $d is missing rgb.png/gt.json (is $SCENES_DIR on the cluster?)"; exit 1
    fi
done

# ---- 5. run ---------------------------------------------------------------------------------------------------
OUT="vlm_eval/results/$(basename "$SCENES_DIR")__${MODEL//[^A-Za-z0-9._-]/_}__twostage__cluster.jsonl"
ARGS=(--base-url "http://127.0.0.1:$PORT/v1" --model "$MODEL" --workers "$WORKERS" --out "$OUT")
[ -n "$SCENES" ] && ARGS+=(--scenes $SCENES)
[ "$DUMP" = "1" ] && ARGS+=(--dump "slurm/dumps/${SLURM_JOB_ID:-local}")
"$PYTHON" -m vlm_eval.two_stage "$SCENES_DIR" "${ARGS[@]}"

# ---- 6. scores (cheap, CPU) -----------------------------------------------------------------------------------
echo; echo "=== box / crop quality and hit rate split by 'target in crop'"
"$PYTHON" -m vlm_eval.score_boxes "$OUT"
echo; echo "=== hit test (same as the single-stage runs, comparable with *__minimal__cluster.jsonl)"
"$PYTHON" -m vlm_eval.score_hits "$OUT" --no-csv

echo "finished, results in $OUT"
