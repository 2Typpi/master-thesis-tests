"""Replay VLM-predicted grasp points in the simulation: which cables end up outside the box?

    PY=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python
    $PY -m vlm_eval.replay_grasps vlm_eval/results/<model>.jsonl --workers 4        # -> <model>__sim.jsonl (resumable)
    $PY -m vlm_eval.replay_grasps <results.jsonl> --dry-run --limit 20              # pixel/box pre-check only, no simulation
    $PY -m vlm_eval.replay_grasps <results.jsonl> --scenes 2 --prompts P1 --viewer  # interactive OpenGL replay of one row
    $PY -m vlm_eval.replay_grasps <results.jsonl> --scenes 0 1 2 --prompts P1 P3
    $PY -m vlm_eval.replay_grasps <results.jsonl> --yaw-mode sam --workers 4       # -> <model>__sim_yaw-sam.jsonl, needs sam_stage masks
    $PY -m vlm_eval.replay_grasps <results.jsonl> --check-pile --scenes 0 1 2       # rebuilt pile == gt.json state hash?

Per row (scene x prompt P1-P4) the pile is rebuilt from gt.json (seed, num_cables), settled, and the scripted SO-101 pull is run with the
predicted point as the grasp target (orientation = ground-truth cable tangent; ``--yaw-mode fixed|sam`` replaces it, see ``replay.make_plan``). A point that is outside the box, missing or a non-grasp reply is
skipped and recorded (``status: skipped_<reason>``, see replay.py). Output rows are appended to a JSONL, so a stopped run resumes.
Score the output with ``python -m vlm_eval.score_sim``.
"""
import argparse
import json
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import config as C
from .replay import GRASP_PROMPTS, YAW_MODES, load_scene, locate, replay_row
from .scoring import load_rows, prediction_point


def _safe(job):
    try:
        return replay_row(job), None
    except Exception:
        return None, f"{job['row']['scene_id']} {job['row']['prompt_id']}: {traceback.format_exc()}"


def _check_pile(args_scenes: list[str], scenes_dir: str) -> int:
    from .sim_setup import make_sim, settle, state_sha256

    bad = 0
    for sid in args_scenes:
        gt = json.loads((Path(scenes_dir) / sid / 'gt.json').read_text())
        sim = make_sim({'seed': gt['seed'], 'num_cables': gt['num_cables']})
        settle(sim)
        ok = state_sha256(sim) == gt['state_sha256']
        bad += not ok
        print(f'{sid} seed={gt["seed"]} sha {"OK" if ok else "MISMATCH"}', flush=True)
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('results', help='results JSONL written by run_vlm')
    ap.add_argument('--scenes-dir', default=C.DATA_DIR)
    ap.add_argument('--prompts', nargs='*', default=list(GRASP_PROMPTS), help='default P1 P2 P3 P4 (P5/P6 are controls without a grasp)')
    ap.add_argument('--scenes', type=int, nargs='*', default=None, help='scene indices (default: all rows of the file)')
    ap.add_argument('--limit', type=int, default=None, help='only the first N rows after filtering')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--viewer', action='store_true', help='show one replay in an interactive OpenGL viewer; requires exactly one selected row')
    ap.add_argument('--out', default=None, help='output JSONL (default: <results stem>__sim[_nomirror].jsonl next to the results)')
    ap.add_argument('--filter-mirrors', action='store_true', help='control: the hand cannot touch the cables, so nothing may leave the box')
    ap.add_argument('--dry-run', action='store_true', help='locate the pixels and apply the skip rules, no simulation, nothing written')
    ap.add_argument('--check-pile', action='store_true', help='only rebuild + settle the selected scenes and compare with gt.json state_sha256')
    ap.add_argument('--yaw-mode', choices=YAW_MODES, default='truth',
                    help="truth: ground-truth tangent (default); fixed: wrist roll frozen, yaw not adjusted; sam: PCA of the cached SAM mask")
    ap.add_argument('--sam-dir', default='sam_mobile', help='per-scene folder of the SAM masks (--yaw-mode sam)')
    ap.add_argument('--redo', action='store_true', help='ignore rows already in the output file')
    a = ap.parse_args()

    rows, n_err = load_rows(a.results)
    rows = [r for r in rows if r['prompt_id'] in a.prompts]
    if a.scenes is not None:
        keep = {f'scene_{i:03d}' for i in a.scenes}
        rows = [r for r in rows if r['scene_id'] in keep]
    rows.sort(key=lambda r: (r['scene_id'], r['prompt_id']))

    if a.check_pile:
        sys.exit(1 if _check_pile(sorted({r['scene_id'] for r in rows}), a.scenes_dir) else 0)

    stem = Path(a.results).stem
    suffix = '__sim' + ('_nomirror' if a.filter_mirrors else '') + ('' if a.yaw_mode == 'truth' else f'_yaw-{a.yaw_mode}')
    out = Path(a.out) if a.out else Path(a.results).with_name(stem + suffix + '.jsonl')

    done = set()
    if out.exists() and not a.redo and not a.dry_run:
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r['scene_id'], r['prompt_id']))
    todo = [r for r in rows if (r['scene_id'], r['prompt_id']) not in done]
    if a.limit is not None:
        todo = todo[:a.limit]
    print(f'{len(rows)} rows selected ({n_err} error rows dropped), {len(done)} already in {out.name}, {len(todo)} to replay', flush=True)

    if a.dry_run:
        from panda_cable_pile.perception import PixelToWorld

        counts = Counter()
        cache, pmap = {}, None
        for r in todo:
            sid = r['scene_id']
            if sid not in cache:
                cache = {sid: load_scene(Path(a.scenes_dir) / sid)}
            scene = cache[sid]
            if pmap is None:  # the camera is the same for every scene
                h, w = scene['inst'].shape
                pmap = PixelToWorld(np.asarray(scene['meta']['K']), np.asarray(scene['meta']['T_world_cam']), w, h)
            pt = prediction_point(r)
            loc = locate(pt, scene, pmap)
            reason = loc['skip']
            if reason == 'no_point' and (r.get('parsed') or {}).get('status') == 'non_grasp_query':
                reason = 'non_grasp'
            counts[reason or ('executed:on_cable' if loc['cable_under_pixel'] >= 0 else 'executed:background')] += 1
        for k, v in sorted(counts.items()):
            print(f'  {k:22s} {v}')
        return

    if a.viewer:
        # Interactive replay: one row, in-process (the OpenGL window cannot live in a worker), nothing written to the output file.
        sel = rows[:a.limit] if a.limit is not None else rows
        if len(sel) != 1:
            sys.exit(f'--viewer needs exactly one selected row, got {len(sel)}; narrow it with --scenes N --prompts P1')
        import newton.viewer

        viewer = newton.viewer.ViewerGL()
        job = {'row': sel[0], 'scenes_dir': a.scenes_dir, 'filter_mirrors': a.filter_mirrors,
               'yaw_mode': a.yaw_mode, 'sam_dir': a.sam_dir, 'viewer': viewer, 'hold_viewer': True}
        res = replay_row(job)
        print(json.dumps({k: res[k] for k in ('scene_id', 'prompt_id', 'status', 'valid_any_outside', 'n_others_outside', 'outcome_img')
                          if k in res}), flush=True)
        return

    jobs = [{'row': r, 'scenes_dir': a.scenes_dir, 'filter_mirrors': a.filter_mirrors, 'yaw_mode': a.yaw_mode, 'sam_dir': a.sam_dir} for r in todo]
    out.parent.mkdir(parents=True, exist_ok=True)
    errors, n_done, t0 = [], 0, time.time()
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=25) as ex, open(out, 'a') as f:  # fresh workers: Newton/Warp leak a little per sim
        futs = [ex.submit(_safe, j) for j in jobs]
        for fut in as_completed(futs):
            res, err = fut.result()
            n_done += 1
            if err:
                errors.append(err)
                print('ERROR', err, flush=True)
                continue
            f.write(json.dumps(res) + '\n')
            f.flush()
            extra = ''
            if res['status'] == 'executed':
                extra = f" valid_out={res['valid_any_outside']} others_out={res['n_others_outside']} img={res['outcome_img']}"
            print(f"[{n_done}/{len(jobs)}] {res['scene_id']} {res['prompt_id']} {res['status']}{extra} ({res['wall_s']:.0f}s)", flush=True)
    print(f'done in {time.time() - t0:.0f}s -> {out}; {len(errors)} errors')
    if errors:
        sys.exit(1)


if __name__ == '__main__':
    main()
