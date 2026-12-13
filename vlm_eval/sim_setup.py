"""Shared scene construction: manifest entry -> settled ``Panda`` -> capture + ground truth.

The sim replay of VLM grasps must call ``make_sim`` / ``settle`` with the same entry so the pile is identical.
"""

import argparse
import hashlib

import numpy as np

import newton.viewer

from panda_cable_pile import Panda, projection
from panda_cable_pile.constants import CABLE_RADIUS

from . import config as C

# Fallback for `topmost` when every cable is covered: cables whose highest point is within this of the global maximum z tie.
TOPMOST_TIE_TOL_M = 0.25 * CABLE_RADIUS  # 1 mm


def make_sim(entry: dict, viewer=None) -> Panda:
    sc = {**C.SIM, **entry.get('sim', {})}
    args = argparse.Namespace(seed=entry['seed'], num_cables=entry['num_cables'], robot=sc['robot'], layout=sc['layout'],
                              shapes=sc['shapes'], target='cable_0', settle_time=sc['settle_cap_s'],
                              camera_light=sc['camera_light'], camera_table=sc['camera_table'],
                              filter_mirrors=sc.get('filter_mirrors', False))  # control only: hand cannot touch the cables
    if viewer is None:
        viewer = newton.viewer.ViewerNull(num_frames=1)
    sim = Panda(viewer, args)
    sim.rgbd_saved = True  # no side-effect files in rgbd_out/
    sim.REST_LIN = sc['rest_lin']
    sim.REST_ANG = sc['rest_ang']
    sim.settle_duration = sc['settle_cap_s']
    return sim


def step_and_render(sim: Panda, render: bool = False) -> None:
    """Step once, allowing interactive viewer pause and rendering when enabled."""
    if render:
        while sim.viewer.is_running() and sim.viewer.is_paused():
            sim.render()
    sim.step()
    if render and sim.viewer.is_running():
        sim.render()


def settle(sim: Panda, trace_window: int = 30, render: bool = False) -> dict:
    """Step the parked arm until the controller declares the pile settled. Returns settle diagnostics."""
    idx = np.asarray(sim.dynamic_cable_bodies)
    hist = []
    max_frames = int((sim.settle_duration + 2.0) * 60)
    for _ in range(max_frames):
        step_and_render(sim, render)
        hist.append(sim.cable_state_0.body_q.numpy()[idx, :3].copy())
        if len(hist) > trace_window + 1:
            hist.pop(0)
        if sim.settled_at is not None:
            break
    assert sim.settled_at is not None, 'settle did not terminate'
    disp = float(np.linalg.norm(hist[-1] - hist[0], axis=1).max()) if len(hist) > 1 else float('nan')
    return {'at_rest': bool(sim.settled_at_rest), 'settled_at_s': float(sim.settled_at), 'disp_last_0p5s_mm': disp * 1e3}


def state_sha256(sim: Panda) -> str:
    return hashlib.sha256(np.ascontiguousarray(sim.cable_state_0.body_q.numpy()).tobytes()).hexdigest()


def cables_inside_box(sim: Panda) -> list[str]:
    """Names of cables with any body centre outside the inner box rectangle (empty list = all inside)."""
    q = sim.cable_state_0.body_q.numpy()
    lo, hi = sim._box_inner_rect()
    bad = []
    for c in sim.cables:
        xy = q[c['bodies'], :2]
        if (xy < lo - 0.5 * CABLE_RADIUS).any() or (xy > hi + 0.5 * CABLE_RADIUS).any():
            bad.append(c['name'])
    return bad


def _to_norm(px, py, w, h):
    """Index-coordinate pixels -> normalized 0..1000 (pixel centre convention: index i covers [i, i+1))."""
    return np.stack(((np.asarray(px) + 0.5) / w * 1000.0, (np.asarray(py) + 0.5) / h * 1000.0), axis=-1)


def _resample(poly: np.ndarray, step: float) -> np.ndarray:
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    s = np.arange(0.0, d[-1] + 1e-9, step)
    return np.stack([np.interp(s, d, poly[:, k]) for k in range(poly.shape[1])], axis=1)


def crossings_and_cover(polys: list[np.ndarray], radius: float = CABLE_RADIUS, z_margin: float = 0.5):
    """Cable crossings from the world polylines (z up, camera looks down).

    Two cables cross where their centrelines come within ``2 * radius`` in xy. At such a place the cable with the larger
    z is on top (needs a z gap of at least ``z_margin * radius`` to count; a smaller gap is "touching").
    Returns (crossings, covered_by): a list of dicts {a, b, xy, top} and for each cable the set of cables lying over it.
    """
    from scipy.spatial import cKDTree

    res = [_resample(p, 0.001) for p in polys]
    covered_by = [set() for _ in polys]
    crossings = []
    for a in range(len(res)):
        ta = cKDTree(res[a][:, :2])
        for b in range(a + 1, len(res)):
            near = cKDTree(res[b][:, :2]).query_ball_tree(ta, 2.0 * radius)
            pairs = [(j, i) for j, lst in enumerate(near) for i in lst]
            if not pairs:
                continue
            pb = res[b][[j for j, _ in pairs]]
            pa = res[a][[i for _, i in pairs]]
            dz = pb[:, 2] - pa[:, 2]
            # one crossing event per connected cluster is overkill; report the closest pair and the signed z gap
            k = int(np.argmin(np.linalg.norm(pb[:, :2] - pa[:, :2], axis=1)))
            mid = 0.5 * (pb[k] + pa[k])
            top = None
            if dz.max() > z_margin * radius:
                covered_by[a].add(b)
                top = b
            if dz.min() < -z_margin * radius:
                covered_by[b].add(a)
                top = a if top is None else None  # None: the two cables interleave (each is over the other somewhere)
            crossings.append({'a': a, 'b': b, 'xyz': [float(v) for v in mid], 'top': top, 'n_samples': len(pairs)})
    return crossings, covered_by


def topmost_flags(polys: list[np.ndarray], covered_by: list[set], tol: float = TOPMOST_TIE_TOL_M) -> list[bool]:
    """``topmost`` per cable: not covered by any other cable.

    If every cable is covered (cyclic overlap), fall back to the highest point: the cable(s) whose maximum z is within
    ``tol`` of the global maximum are flagged (several on a tie).
    """
    flags = [not cov for cov in covered_by]
    if polys and not any(flags):
        zmax = np.array([float(p[:, 2].max()) for p in polys])
        flags = [bool(z >= zmax.max() - tol) for z in zmax]
    return flags


def ground_truth(sim: Panda, cap, settle_info: dict) -> dict:
    h, w = cap.rgb.shape[:2]
    K, T = cap.K, cap.T_world_cam
    q = sim.cable_state_0.body_q.numpy()
    cables, polys = [], []
    f = float(K[0, 0])
    for k, c in enumerate(sim.cables):
        poly = q[c['bodies'], :3].astype(float)
        polys.append(poly)
        px, py, dist, _ = projection.project(poly, T, K)
        cables.append({
            'index': k, 'name': c['name'], 'colour': c['attrs']['colour_name'], 'rgb': list(c['attrs']['rgb']),
            'shape': {kk: (vv if isinstance(vv, (int, float, str, bool)) or vv is None else str(vv)) for kk, vv in c['shape'].items()},
            'n_segments': len(c['bodies']),
            'length_m': float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum()),
            'world_polyline': poly.round(5).tolist(),
            'pixel_polyline_norm1000': _to_norm(px, py, w, h).round(2).tolist(),
            'visible_px': int((cap.instance == k).sum()),
            'width_px': float(2.0 * CABLE_RADIUS * f / float(np.median(dist))),
        })
    crossings, covered_by = crossings_and_cover(polys)
    topmost = topmost_flags(polys, covered_by)
    for k, cab in enumerate(cables):
        cab['covered_by'] = sorted(covered_by[k])
        cab['topmost'] = topmost[k]
    for x in crossings:
        px, py, _, _ = projection.project(np.asarray(x['xyz']), T, K)
        x['pixel_norm1000'] = _to_norm(px, py, w, h)[0].round(2).tolist()
    lo, hi = sim._box_inner_rect()
    z = float(sim.robot.scene.box_wall_height)
    corners = np.array([[lo[0], lo[1], z], [hi[0], lo[1], z], [hi[0], hi[1], z], [lo[0], hi[1], z]])
    cx, cy, _, _ = projection.project(corners, T, K)
    return {
        'image_size': [w, h],
        'cable_radius_m': CABLE_RADIUS,
        'cables': cables,
        'crossings': crossings,
        'box_inner_world': {'lo': [float(v) for v in lo], 'hi': [float(v) for v in hi]},
        'box_inner_top_corners_norm1000': _to_norm(cx, cy, w, h).round(2).tolist(),
        'settle': settle_info,
        'state_sha256': state_sha256(sim),
    }
