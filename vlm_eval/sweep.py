"""Feasibility + settle sweep: does N cables fit the box, how fast does the pile come to rest?

Run::
    PY=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python
    $PY -m vlm_eval.sweep --counts 3 6 11 16 20 --seeds 0 1 2 --out data/sweep.json

For every (num_cables, seed) the pile is stepped for ``--seconds`` with the rest test disabled (so the arm never
starts), and per-frame max linear / angular speed plus the max body displacement over a sliding 0.5 s window are logged.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FRAME_DT = 1.0 / 60.0
WINDOW = 30  # frames (0.5 s)


def run_one(job):
    n, seed, seconds = job
    import newton.viewer
    from panda_cable_pile import Panda

    t0 = time.time()
    res = {'n': n, 'seed': seed, 'error': None}
    try:
        args = argparse.Namespace(seed=seed, num_cables=n, robot='so101', layout='random', shapes='', target='cable_0',
                                  settle_time=8.0, camera_light='lit', camera_table=True)
        sim = Panda(newton.viewer.ViewerNull(num_frames=1), args)
    except Exception as e:  # build failure (e.g. cables do not fit the box)
        res['error'] = f'{type(e).__name__}: {e}'
        return res
    res['build_s'] = time.time() - t0
    sim.rgbd_saved = True
    sim.REST_LIN = -1.0  # never "at rest": keep the settle phase (arm parked) for the whole run
    sim.settle_duration = 1e9
    idx = np.asarray(sim.dynamic_cable_bodies)
    lin, ang, disp = [], [], []
    hist = []
    for f in range(int(seconds * 60)):
        sim.step()
        l, a = sim.max_cable_speed()
        q = sim.cable_state_0.body_q.numpy()[idx, :3].copy()
        hist.append(q)
        lin.append(l)
        ang.append(a)
        disp.append(float(np.linalg.norm(q - hist[max(0, f - WINDOW)], axis=1).max()) if f >= WINDOW else float('nan'))
    q = sim.cable_state_0.body_q.numpy()
    lo, hi = sim._box_inner_rect()
    outside, zmax = [], 0.0
    for c in sim.cables:
        p = q[c['bodies'], :3]
        zmax = max(zmax, float(p[:, 2].max()))
        if (p[:, :2] < lo - 0.5 * 0.004).any() or (p[:, :2] > hi + 0.5 * 0.004).any():
            outside.append(c['name'])
    res.update(wall_s=time.time() - t0, outside=outside, zmax=zmax, finite=bool(np.isfinite(q).all()),
               lin=[float(v) for v in lin[::6]], ang=[float(v) for v in ang[::6]], disp=[float(v) for v in disp[::6]],
               final_lin=lin[-1], final_ang=ang[-1], final_disp=disp[-1],
               ncolours=len({c['attrs']['colour_name'] for c in sim.cables}))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--counts', type=int, nargs='+', default=[3, 5, 6, 10, 11, 15, 16, 18, 20])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--seconds', type=float, default=8.0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default='data/sweep.json')
    a = ap.parse_args()
    jobs = [(n, s, a.seconds) for n in a.counts for s in a.seeds]
    out = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run_one, jobs):
            out.append(r)
            if r['error']:
                print(f"n={r['n']:2d} seed={r['seed']}: BUILD ERROR {r['error']}", flush=True)
            else:
                print(f"n={r['n']:2d} seed={r['seed']}: {r['wall_s']:.0f}s outside={r['outside']} zmax={r['zmax']:.3f} "
                      f"final v={r['final_lin']:.4f} w={r['final_ang']:.3f} disp0.5s={r['final_disp']*1e3:.2f}mm colours={r['ncolours']}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))


if __name__ == '__main__':
    main()
