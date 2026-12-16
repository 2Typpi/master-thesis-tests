#!/bin/bash
# Replay VLM-predicted grasp points in the Newton simulation (vlm_eval.replay_grasps) on one CPU node of bwUniCluster.
# CPU only: Warp runs on the CPU here, no GPU and no Ollama needed.
#
#   RESULTS=vlm_eval/results/scenes_v1__qwen2.5vl_3b__minimal__cluster.jsonl sbatch slurm/replay_grasps.sbatch
#   RESULTS=... SCENES="0 1 2 3 4" sbatch slurm/replay_grasps.sbatch          # only some scenes (default: all rows in RESULTS)
#   RESULTS=... SCENES_DIR=data/scenes_v2 sbatch slurm/replay_grasps.sbatch
#   RESULTS=... PYTHON=$HOME/venvs/newton/bin/python sbatch slurm/replay_grasps.sbatch
#   RESULTS=... SCENES_DIR=data/scenes_v2 YAW_MODE=fixed sbatch slurm/replay_grasps.sbatch   # yaw not adjusted -> <stem>__sim_yaw-fixed.jsonl
#   RESULTS=... SCENES_DIR=data/scenes_v2 YAW_MODE=sam   sbatch slurm/replay_grasps.sbatch   # needs data/scenes_v2/scene_NNN/sam_mobile/ on the cluster
#   RESULTS=... sbatch --partition=cpu --time=02:00:00 --cpus-per-task=32 slurm/replay_grasps.sbatch   # CLI options override #SBATCH
#
# Submit from the repo root (sbatch copies the script, so the repo is found via $SLURM_SUBMIT_DIR).
# Re-submitting resumes: replay_grasps skips (scene, prompt) rows that are already in the output JSONL (set REDO=1 to ignore them).
#
# Cost estimate (single-row test: ~65 s on one core): 150 scenes x P1-P4 = 600 rows ~ 11 core-hours -> < 30 min on 32 workers.
# Memory per worker is unmeasured: look at `sacct -j <id> --format=JobID,MaxRSS,Elapsed` after a trial run and adjust --mem.
#
# Partition names/core counts: check the bwUniCluster 3.0 wiki. dev_cpu is the short queue (<= 30 min) for a trial run
# (e.g. SCENES="0 1 2 3 4" with 20 rows); use cpu for the full run and raise --time.

#SBATCH --job-name=replay-grasps
#SBATCH --partition=dev_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -euo pipefail

# ---- settings (override via environment at submit time) -------------------------------------------------------
RESULTS="${RESULTS:-}"                              # results JSONL written by run_vlm (required)
SCENES="${SCENES:-}"                                # e.g. "0 1 2 3 4"; empty = every scene in RESULTS
SCENES_DIR="${SCENES_DIR:-${SCENE_DIR:-data/scenes_v1}}"   # SCENE_DIR accepted as an alias
PROMPTS="${PROMPTS:-P1 P2 P3 P4}"                   # P5/P6 are controls without a grasp
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-4}}"
CHECK_PILE="${CHECK_PILE:-1}"                       # 1: rebuild + settle a few scenes first and compare the state hash (aborts on MISMATCH)
CHECK_SCENES="${CHECK_SCENES:-0 1 2}"               # scenes for the pile check (must be present in RESULTS)
REDO="${REDO:-0}"                                   # 1: ignore rows already in the output file
FILTER_MIRRORS="${FILTER_MIRRORS:-0}"               # 1: control run, the hand cannot touch the cables
OUT="${OUT:-}"                                      # default: <RESULTS stem>__sim[_nomirror][_yaw-MODE].jsonl next to RESULTS
YAW_MODE="${YAW_MODE:-truth}"                       # truth (ground-truth tangent) | fixed (wrist roll frozen) | sam (PCA of the cached SAM mask)
SAM_DIR="${SAM_DIR:-sam_mobile}"                    # per-scene mask folder for YAW_MODE=sam

# Python env with Newton 1.0.0, warp-lang 1.17.0, numpy, scipy, pillow, requests, pyglet, imgui-bundle, usd-core (torch not needed).
PYTHON="${PYTHON:-$DEFAULT_WS/venv_newton/bin/python}" # e.g. PYTHON=$HOME/venvs/newton/bin/python
DEFAULT_WS="$(ws_find cable_grasp 2>/dev/null || echo "/pfs/work9/workspace/scratch/ul_qrm49-cable_grasp")"
CACHE_ROOT="${CACHE_ROOT:-$DEFAULT_WS/warp_cache}"
# ---------------------------------------------------------------------------------------------------------------

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm/logs "$CACHE_ROOT"

if command -v module >/dev/null 2>&1; then
    module load devel/python/3.11.7-gnu-14.2 || true
fi

[ -n "$RESULTS" ] || { echo "ERROR: set RESULTS=<results.jsonl> (e.g. vlm_eval/results/scenes_v1__qwen2.5vl_3b__minimal__cluster.jsonl)"; exit 1; }
[ -f "$RESULTS" ] || { echo "ERROR: $RESULTS not found (copy it to the cluster, check it is the final version)"; exit 1; }
# results file and scenes dir must belong to the same dataset (v1 hashes are stale since the parked-offset change: only v2 passes the pile check)
ds="$(basename "$SCENES_DIR")"
case "$(basename "$RESULTS")" in "$ds"__*|"$ds".*) ;; *) echo "ERROR: $RESULTS does not look like a run on $SCENES_DIR (set SCENES_DIR=data/scenes_vN)"; exit 1;; esac
[ -d "$SCENES_DIR" ] || { echo "ERROR: $SCENES_DIR not found (data/scenes_v2 is git-ignored, copy it with rsync)"; exit 1; }

# Warp kernel cache in the workspace (not $HOME); one worker per core, so no extra threading inside a worker.
export WARP_CACHE_PATH="$CACHE_ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYGLET_HEADLESS=1                            # newton.viewer is imported lazily; headless is only a hint, the replay never opens a window

echo "node=$(hostname) job=${SLURM_JOB_ID:-local} results=$RESULTS scenes=[${SCENES:-all}] scenes_dir=$SCENES_DIR workers=$WORKERS repo=$PWD"
echo "git: $(git rev-parse --short HEAD 2>/dev/null || echo n/a) $(git status --porcelain 2>/dev/null | wc -l) uncommitted path(s)"
"$PYTHON" --version
"$PYTHON" -c "import newton, warp; print('newton', getattr(newton, '__version__', '?'), 'warp', warp.__version__)" 2>&1 | grep -v '^Warp ' || true
nproc

# ---- 1. scenes: make sure the files the replay needs are present ----------------------------------------------
ids="$SCENES"
[ -n "$ids" ] || ids="$("$PYTHON" -c "
import json, sys
print(' '.join(sorted({str(int(json.loads(l)['scene_id'].split('_')[1])) for l in open(sys.argv[1]) if l.strip()})))
" "$RESULTS")"
for s in $ids; do
    d=$(printf '%s/scene_%03d' "$SCENES_DIR" "$s")
    for f in rgb.png gt.json instance.npy depth.npy meta.json; do
        [ -f "$d/$f" ] || { echo "ERROR: $d/$f is missing"; exit 1; }
    done
done

case "$YAW_MODE" in truth|fixed|sam) ;; *) echo "ERROR: YAW_MODE must be truth, fixed or sam (got '$YAW_MODE')"; exit 1;; esac
if [ "$YAW_MODE" = "sam" ]; then   # the replay would skip a row without a mask; better to fail now than to find 600 skipped rows afterwards
    for s in $ids; do
        d=$(printf '%s/scene_%03d' "$SCENES_DIR" "$s")
        [ -f "$d/$SAM_DIR/INFO.json" ] || { echo "ERROR: $d/$SAM_DIR/INFO.json is missing (copy the SAM masks to the cluster, see plans/plan_baseline_sam_yaw.md step 2)"; exit 1; }
    done
fi

# ---- 2. pile hash check, single process: also compiles the Warp kernels once into the shared cache ---------------
# Different CPU models / Warp builds can change the low bits of the float32 poses; on MISMATCH the replay would skip every row.
if [ "$CHECK_PILE" = "1" ]; then
    echo "== pile check (scenes: $CHECK_SCENES) =="
    CHECK_LOG="slurm/logs/check_pile_${SLURM_JOB_ID:-local}.log"
    if ! "$PYTHON" -m vlm_eval.replay_grasps "$RESULTS" --scenes $CHECK_SCENES --scenes-dir "$SCENES_DIR" --check-pile > "$CHECK_LOG" 2>&1; then
        grep -v '^Warp ' "$CHECK_LOG" || true
        echo "ERROR: pile check failed (hash MISMATCH or crash, see $CHECK_LOG). On MISMATCH regenerate hashes on the cluster or compare with a tolerance. Aborting."
        exit 1
    fi
    grep -v '^Warp ' "$CHECK_LOG" || true
fi

# ---- 3. replay ------------------------------------------------------------------------------------------------
ARGS=("$RESULTS" --scenes-dir "$SCENES_DIR" --prompts $PROMPTS --workers "$WORKERS" --yaw-mode "$YAW_MODE" --sam-dir "$SAM_DIR")
[ -z "$SCENES" ]           || ARGS+=(--scenes $SCENES)
[ -z "$OUT" ]              || ARGS+=(--out "$OUT")
[ "$REDO" != "1" ]         || ARGS+=(--redo)
[ "$FILTER_MIRRORS" != "1" ] || ARGS+=(--filter-mirrors)

echo "== replay: python -m vlm_eval.replay_grasps ${ARGS[*]} =="
"$PYTHON" -m vlm_eval.replay_grasps "${ARGS[@]}"

echo "finished, output in ${OUT:-<RESULTS stem>__sim[_yaw-MODE].jsonl next to $RESULTS}"
