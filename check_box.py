# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Checks cable-box containment, hand clearance, and release outside the box.

Run (headless)::

    /home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python check_box.py [--robot so101 panda] [--seeds 0 1 2]

Per robot and seed the whole scripted grasp is simulated and the script reports:

* every non-target cable is inside the box after the pile settled and at the end of the run,
* hand-vs-wall contacts per phase (the clearance proof; the hand never moves because of them, they are only counted),
* whether the pulled cable ends outside the box (SO-101 drop-off; the Panda holds the cable above the box).

Hand-wall contacts make the run fail unless ``--box-filter-hand`` is given (then none can occur).
"""

import argparse
import sys

import numpy as np

import newton
import newton.viewer

from panda_cable_pile import Panda
from panda_cable_pile.constants import CABLE_RADIUS, FRAME_DT
from panda_cable_pile.robots import ROBOTS


def inside(sim, bodies, q):
    lo, hi = sim._box_inner_rect()
    xy = q[bodies, :2]
    return bool((xy >= lo - 0.5 * CABLE_RADIUS).all() and (xy <= hi + 0.5 * CABLE_RADIUS).all())


def run(name, seed, num_cables, filter_hand):
    args = argparse.Namespace(seed=seed, num_cables=num_cables, robot=name, layout='random', shapes='', target='cable_0', box_filter_hand=filter_hand)
    sim = Panda(newton.viewer.ViewerNull(num_frames=1), args)
    sim.track_box_contacts = True
    target = sim.cable_by_name(sim.target_name)
    others = [c for c in sim.cables if c is not target]
    ok, notes = True, []
    in_at_settle = None
    for _ in range(int(60 * 40)):  # generous cap: settle + the scripted phases
        sim.step()
        if in_at_settle is None and sim.settled_at is not None:
            q = sim.cable_state_0.body_q.numpy()
            in_at_settle = all(inside(sim, c['bodies'], q) for c in others)
        if sim.phase_idx == len(sim.PHASES) - 1 and sim.phase_time >= sim.PHASES[-1][1]:
            break
    q = sim.cable_state_0.body_q.numpy()
    in_at_end = all(inside(sim, c['bodies'], q) for c in others)
    if not (in_at_settle and in_at_end):
        ok = False
        out = [c['name'] for c in others if not inside(sim, c['bodies'], q)]
        notes.append(f'cables outside the box: settle={in_at_settle} end={in_at_end} {out}')
    if sim.hand_box_contacts and not filter_hand:
        ok = False
        notes.append(f'hand-wall contacts (substeps per phase): {sim.hand_box_contacts}')
    elif sim.hand_box_contacts:
        ok = False
        notes.append(f'filtered but still hand-wall contacts: {sim.hand_box_contacts}')
    target_in = inside(sim, target['bodies'], q)
    sim.test_final()
    status = 'ok' if ok else 'FAIL'
    print(f'[{name} seed {seed}] {status}  t={sim.sim_time:.1f}s  target inside box at end: {target_in}  hand-wall contacts: {sim.hand_box_contacts or 0}' + ''.join(f'\n    {n}' for n in notes))
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--robot', nargs='+', default=sorted(ROBOTS), choices=sorted(ROBOTS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--num-cables', type=int, default=5)
    parser.add_argument('--box-filter-hand', action='store_true')
    a = parser.parse_args()
    ok = True
    for name in a.robot:
        for seed in a.seeds:
            ok &= run(name, seed, a.num_cables, a.box_filter_hand)
    print('ALL OK' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
