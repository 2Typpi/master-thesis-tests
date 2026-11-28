"""Generate the scene images + ground truth from the plan (resumable, parallel, one fresh Panda per scene).

    PY=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python
    $PY -m vlm_eval.generate_scenes --workers 8                 # all scenes in the plan
    $PY -m vlm_eval.generate_scenes --scenes 0 1 2 --out /tmp/x # a subset, other folder

Per scene a candidate seed ``index + attempt * ATTEMPT_SEED_STRIDE`` is tried; the first one passing QC (build ok, finite,
all cables inside the box; residual motion at capture time is recorded, not filtered) is accepted and frozen in ``manifest/scenes.json``
together with the SHA-256 of the settled state. Re-running only uses the frozen seed, so no retry happens at regeneration.
"""

import argparse
import json
import platform
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import config as C


def _qc(sim, info) -> list[str]:
    from .sim_setup import cables_inside_box
    problems = []
    q = sim.cable_state_0.body_q.numpy()
    if not np.isfinite(q).all():
        problems.append('non-finite state')
    out = cables_inside_box(sim)
    if out:
        problems.append(f'outside box: {out}')
    return problems  # residual motion is recorded in gt.json (settle block), never a reason to reject a scene


def generate_one(job: dict) -> dict:
    """Try the allowed attempts for one scene; write files for the accepted one."""
    from .sim_setup import make_sim, settle, ground_truth, state_sha256

    out_dir = Path(job['out']) / job['scene_id']
    attempts = [job['frozen_attempt']] if job.get('frozen_attempt') is not None else list(range(C.MAX_ATTEMPTS))
    log = []
    for a in attempts:
        seed = job['index'] + a * C.ATTEMPT_SEED_STRIDE
        entry = {'seed': seed, 'num_cables': job['num_cables']}
        t0 = time.time()
        try:
            sim = make_sim(entry)
            info = settle(sim)
            problems = _qc(sim, info)
        except Exception as e:  # e.g. ValueError: cables do not fit the box
            log.append({'attempt': a, 'seed': seed, 'rejected': f'{type(e).__name__}: {e}'})
            continue
        if problems and job.get('frozen_attempt') is None:
            log.append({'attempt': a, 'seed': seed, 'rejected': '; '.join(problems)})
            continue
        cap = sim.capture()
        gt = ground_truth(sim, cap, info)
        gt.update(scene_id=job['scene_id'], tier=job['tier'], seed=seed, attempt=a, num_cables=job['num_cables'],
                  qc_problems=problems, wall_s=time.time() - t0)
        if job.get('expect_sha') and gt['state_sha256'] != job['expect_sha']:
            raise RuntimeError(f"{job['scene_id']}: state hash {gt['state_sha256'][:12]} != frozen {job['expect_sha'][:12]}")
        out_dir.mkdir(parents=True, exist_ok=True)
        sim.save_capture(cap, out_dir)
        (out_dir / 'gt.json').write_text(json.dumps(gt))
        (out_dir / 'DONE').write_text(gt['state_sha256'] + '\n')
        return {'scene_id': job['scene_id'], 'index': job['index'], 'tier': job['tier'], 'num_cables': job['num_cables'],
                'seed': seed, 'attempt': a, 'state_sha256': gt['state_sha256'], 'at_rest': info['at_rest'],
                'disp_last_0p5s_mm': info['disp_last_0p5s_mm'], 'wall_s': gt['wall_s'], 'rejected_before': log}
    raise RuntimeError(f"{job['scene_id']}: no attempt accepted: {log}")


def _git_commit() -> str:
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        return 'unknown'


def _safe(job):
    try:
        return generate_one(job), None
    except Exception:
        return None, f"{job['scene_id']}: {traceback.format_exc()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=C.DATA_DIR)
    ap.add_argument('--scenes', type=int, nargs='*', default=None, help='scene indices (default: all)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--force', action='store_true', help='regenerate scenes that already have a DONE marker')
    ap.add_argument('--verify', action='store_true', help='regenerate into --out and require the frozen state hash')
    a = ap.parse_args()

    plan = json.loads((Path(C.MANIFEST_DIR) / 'plan.json').read_text())['scenes']
    frozen_path = Path(C.MANIFEST_DIR) / 'scenes.json'
    frozen = {s['scene_id']: s for s in json.loads(frozen_path.read_text())['scenes']} if frozen_path.exists() else {}
    jobs = []
    for s in plan:
        if a.scenes is not None and s['index'] not in a.scenes:
            continue
        if (Path(a.out) / s['scene_id'] / 'DONE').exists() and not a.force:
            continue
        job = {**s, 'out': a.out}
        fz = frozen.get(s['scene_id'])
        if fz:
            job['frozen_attempt'] = fz['attempt']
            if a.verify:
                job['expect_sha'] = fz['state_sha256']
        jobs.append(job)
    print(f'{len(jobs)} scenes to generate into {a.out}', flush=True)

    done, errors = {}, []
    with ProcessPoolExecutor(a.workers) as ex:
        for res, err in ex.map(_safe, jobs):
            if err:
                errors.append(err)
                print('ERROR', err, flush=True)
            else:
                done[res['scene_id']] = res
                print(f"{res['scene_id']} n={res['num_cables']:2d} seed={res['seed']} attempt={res['attempt']} "
                      f"at_rest={res['at_rest']} disp={res['disp_last_0p5s_mm']:.2f}mm {res['wall_s']:.0f}s", flush=True)

    if not a.verify and a.scenes is None and not errors:
        import newton, warp
        meta = {'dataset_version': C.DATASET_VERSION, 'master_seed': C.MASTER_SEED, 'git_commit': _git_commit(),
                'newton': newton.__version__, 'warp': warp.__version__, 'numpy': np.__version__, 'python': platform.python_version(),
                'sim_config': C.SIM, 'scenes': [done.get(s['scene_id']) or frozen[s['scene_id']] for s in plan]}
        frozen_path.write_text(json.dumps(meta, indent=1) + '\n')
        print('wrote', frozen_path)
    if errors:
        sys.exit(1)


if __name__ == '__main__':
    main()
