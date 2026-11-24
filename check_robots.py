# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sanity checks for every robot spec in ``panda_cable_pile.robots``.

Run (headless)::

    /home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python check_robots.py [--robot so101 panda]

For each robot and selected spawn mode: the model loads, mirrored links carry collision shapes, and the scripted
grasp and pull waypoints are reachable by IK. Use ``--seeds 0 1`` and ``--spawn both`` for broader coverage.
"""

import argparse
import sys

import numpy as np
import warp as wp

import newton
import newton.viewer

from panda_cable_pile import Panda
from panda_cable_pile.robots import ROBOTS

# Expected number of collide-flagged shapes on the mirrored bodies (a loader change that drops them would
# leave the hand invisible to the cables). Panda counts are not asserted, only that they are non-zero.
EXPECTED_SHAPES = {'so101': {'/gripper': 12, '/moving_jaw_so101_v1': 8}}
IK_TOL = 5e-3  # [m] at pregrasp / grasp


def collide_shape_counts(sim, suffixes):
    b = sim._panda_builder
    counts = {}
    for suffix in suffixes:
        body = next(i for i, l in enumerate(b.body_label) if l.endswith(suffix))
        counts[suffix] = sum(1 for s in range(b.shape_count) if b.shape_body[s] == body and b.shape_flags[s] & int(newton.ShapeFlags.COLLIDE_SHAPES))
    return counts


def check(name, seed=0, spawn='full', target='cable_0'):
    ok = True
    cable_count = 6 if spawn == 'full' else 8
    args = argparse.Namespace(seed=seed, num_cables=cable_count, robot=name, spawn=spawn, layout='random', shapes='straight,wander,arc,sine,curl', target=target if spawn == 'pile' else None)
    sim = Panda(newton.viewer.ViewerNull(num_frames=1), args)
    r = sim.robot
    print(f'[{name}] {sim.model.joint_dof_count} DOF, {sim.model.body_count} bodies')

    counts = collide_shape_counts(sim, r.mirror_links)
    for suffix, n in counts.items():
        want = EXPECTED_SHAPES.get(name, {}).get(suffix)
        good = n > 0 and (want is None or n == want)
        ok &= good
        print(f'    mirror {suffix:24s} {n:3d} collide shapes' + ('' if want is None else f' (expected {want})') + ('' if good else '   <-- FAIL'))
    missing = set(r.finger_links) - set(r.mirror_links)
    if missing:
        ok = False
        print(f'    finger_links not in mirror_links: {missing}   <-- FAIL')

    base = np.array(r.scene.base_pos)
    targets = ('knot', 'free') if spawn == 'full' else (target,)
    for target in targets:
        if spawn == 'full':
            sim.pull = target
        else:
            sim.target_name = target
        sim.reset(seed)
        sim._plan_grasp()
        T = sim.target
        pt, d, yaw = T['point'], T['dir'], T['yaw']
        pregrasp = pt + [0, 0, sim.PREGRASP_HEIGHT - sim.GRASP_HEIGHT]
        waypoints = {
            'pregrasp': pregrasp,
            'grasp': pt,
        }
        for label, p in waypoints.items():
            sim.joint_q_ik.assign(np.array([r.home_q], dtype=np.float32))
            for _ in range(15):
                sim.solve_ik(p, yaw, iters=24)
            sim.set_arm(r.grip_open)
            err = float(np.linalg.norm(sim.tcp_position() - p))
            good = err < IK_TOL
            ok &= good
            print(f'    spawn={spawn:4s} target={target:8s} {label:11s} r={np.hypot(*(p[:2] - base[:2])):.3f} m  IK err {err * 1000:6.2f} mm' + ('' if good else '   <-- FAIL'))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--robot', nargs='+', default=sorted(ROBOTS), choices=sorted(ROBOTS))
    ap.add_argument('--seeds', type=int, nargs='+', default=[0], help='spawn seeds to test')
    ap.add_argument('--spawn', choices=['full', 'pile', 'both'], default='full')
    ap.add_argument('--target', default='cable_0', help='pile-mode target name to check')
    args = ap.parse_args()
    modes = ('full', 'pile') if args.spawn == 'both' else (args.spawn,)
    results = {(name, mode, seed): check(name, seed, mode, args.target) for name in args.robot for mode in modes for seed in args.seeds}
    if all(results.values()):
        print('ALL PASSED')
        return 0
    print('FAILED: ' + ', '.join(f'{name}/{mode}/seed{seed}' for (name, mode, seed), ok in results.items() if not ok))
    return 1


if __name__ == '__main__':
    sys.exit(main())
