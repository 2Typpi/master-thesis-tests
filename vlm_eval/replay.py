"""Sim replay of one predicted grasp point: pixel -> world grasp -> scripted SO-101 pull -> which cables ended up outside the box.

Used by ``replay_grasps`` (CLI). Everything that needs the simulator is imported lazily so the parent process of a worker pool never
imports Warp.

Definitions (per cable, after the grasp and a short rest, compared with the settled pile):
  * a body is *outside* if its centre is beyond the inner box rectangle by more than half a cable radius (same rule as
    ``sim_setup.cables_inside_box``);
  * a cable is ``outside`` if >= OUT_FRAC of its bodies are outside, ``partial`` if some but fewer, ``inside`` if none.
The *valid* cables of a row are its ``valid_cable_indices`` (the cables that satisfy the prompt); every other cable is "other".

Skip reasons (the row is written with status ``skipped_<reason>`` and nothing is simulated):
  no_point        the model returned no point (e.g. "object not found")
  non_grasp       the model classified the request as not a grasp query
  outside_image   the point is outside the image
  no_depth        no valid depth around the pixel
  no_sam_mask     ``yaw_mode='sam'`` and no cached SAM mask for the pixel (run ``python -m sam_stage --mode results`` first)
  outside_box     the unprojected point lies outside the inner box rectangle (wall, table beyond the box)
  sha_mismatch    the rebuilt pile does not match gt.json (state_sha256): the replay is not of the image the model saw
"""
import json
import time
from pathlib import Path

import numpy as np

from .scoring import prediction_point

GRASP_PROMPTS = ('P1', 'P2', 'P3', 'P4')
OUT_FRAC = 0.99  # a cable counts as fully outside if this fraction of its bodies is outside
MOVED_M = 0.01  # a cable counts as displaced if one of its bodies moved more than this
UNREACHABLE_M = 0.01  # IK residual above this at the end of descend: the arm did not reach the commanded grasp pose
REST_S = 1.5  # extra simulated seconds after the last phase, so dropped cables stop moving
REST_MAX_EXTRA_S = 3.0  # ... plus up to this long while the cables are still moving
PIXEL_TOL = 8.0  # px, only for the image-space label stored next to the physical outcome


# ---------------------------------------------------------------- image side (no simulator needed)


def load_scene(scene_dir: Path) -> dict:
    meta = json.loads((scene_dir / 'meta.json').read_text())
    return {'gt': json.loads((scene_dir / 'gt.json').read_text()), 'meta': meta,
            'inst': np.load(scene_dir / 'instance.npy'), 'depth': np.load(scene_dir / 'depth.npy')}


def locate(pt: list[float] | None, scene: dict, pmap=None) -> dict:
    """Pixel, depth hit and box test of a normalised point. ``skip`` is set when the grasp must not be executed.

    ``pmap`` is a ``PixelToWorld`` (built from meta.json when omitted); the replay later recomputes the grasp point through the simulator's
    own camera (same K and pose), this is only the cheap pre-check.
    """
    loc = {'point_norm1000': None if pt is None else [float(pt[0]), float(pt[1])], 'pixel': None, 'hit_xyz': None,
           'cable_under_pixel': None, 'skip': None}
    if pt is None:
        loc['skip'] = 'no_point'
        return loc
    inst, depth = scene['inst'], scene['depth']
    h, w = inst.shape
    u, v = int(np.floor(pt[0] / 1000.0 * w)), int(np.floor(pt[1] / 1000.0 * h))  # pixel i covers [i, i+1)
    loc['pixel'] = [u, v]
    if not (0 <= u < w and 0 <= v < h):
        loc['skip'] = 'outside_image'
        return loc
    loc['cable_under_pixel'] = int(inst[v, u])
    if pmap is None:
        from panda_cable_pile.perception import PixelToWorld
        pmap = PixelToWorld(np.asarray(scene['meta']['K']), np.asarray(scene['meta']['T_world_cam']), w, h)
    dist = pmap.window_depth(depth, u, v)
    if dist <= 0.0:
        loc['skip'] = 'no_depth'
        return loc
    hit = pmap.point(u, v, dist)
    loc['hit_xyz'] = [round(float(x), 5) for x in hit]
    box = scene['gt']['box_inner_world']
    lo, hi = np.asarray(box['lo']), np.asarray(box['hi'])
    if (hit[:2] < lo).any() or (hit[:2] > hi).any():
        loc['skip'] = 'outside_box'
    return loc


# ---------------------------------------------------------------- simulator side

YAW_MODES = ('truth', 'fixed', 'sam')


def effective_direction(sim, yaw: float) -> float:
    """Cable direction (rad, mod pi) a hand ``yaw`` is aligned to; inverse of ``yaw_for_cable_direction`` (slope 1, SO-101 convention)."""
    c = sim.yaw_for_cable_direction((1.0, 0.0))
    assert abs(sim.yaw_for_cable_direction((0.0, 1.0)) - c - np.pi / 2) < 1e-9, 'effective_direction assumes yaw = direction + const'
    return (yaw - c) % np.pi


def make_plan(sim, loc: dict, depth: np.ndarray, yaw_mode: str = 'truth', yaw_est: dict | None = None) -> dict:
    """Controller target (see ``ControllerMixin.target_override``) for a located pixel.

    Point: depth hit lowered by one cable radius and clamped to the grasp height (same rule as ``grasp_source='camera'``).
    Direction (``yaw_mode``):
      truth  ground-truth cable tangent at the nearest body of the cable under the pixel (or, for a background pixel, of the nearest cable
             in xy). The plan is exactly what it was before the modes existed.
      fixed  yaw not adjusted to the cable: the wrist roll stays at its current (home) value, so the gripper turns with the base.
      sam    direction of ``yaw_est`` (``yaw_image.yaw_from_mask`` on the cached SAM mask); when it has no usable mask the row is grasped
             like ``fixed`` and marked ``yaw_source = 'sam_no_mask'``. The truth tangent is never used as a substitute.
    A background grasp passes ``cable=None`` so the finger-force filter accepts contact with any cable. ``plan['yaw_info']`` holds the
    diagnostics that go into the output row (it is not read by the controller).
    """
    assert yaw_mode in YAW_MODES, yaw_mode
    u, v = loc['pixel']
    point = sim.grasp_point_from_pixel(u, v, drop=sim.GRASP_DROP, z_min=sim.GRASP_HEIGHT, depth=depth)
    q = sim.cable_state_0.body_q.numpy()
    under = loc['cable_under_pixel']
    if under >= 0:
        k_cable = under
        k = int(np.argmin(np.linalg.norm(q[sim.cables[k_cable]['bodies'], :2] - point[:2], axis=1)))
    else:
        best = [(float(d.min()), kc, int(d.argmin())) for kc, c in enumerate(sim.cables)
                for d in [np.linalg.norm(q[c['bodies'], :2] - point[:2], axis=1)]]
        _, k_cable, k = min(best)
    cable = sim.cables[k_cable]
    starts = q[cable['bodies'], :3]
    d = starts[min(k + 3, len(starts) - 1)] - starts[max(k - 3, 0)]
    d[2] = 0.0
    n = float(np.linalg.norm(d))
    d = d / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
    plan = {'cable': cable if under >= 0 else None, 'point': point, 'dir': d, 'seg_index': k, 'tangent_cable': k_cable}
    if yaw_mode == 'truth':
        info = {'yaw_source': 'truth', 'yaw_no_mask_reason': None}
    elif yaw_mode == 'sam' and yaw_est is not None and yaw_est['ok']:
        plan['dir'] = np.array([yaw_est['dir'][0], yaw_est['dir'][1], 0.0])
        info = {'yaw_source': 'sam', 'yaw_no_mask_reason': None}
    else:  # fixed, or sam without a usable mask
        plan['roll_hold'] = float(sim.joint_q_ik.numpy()[0][sim.robot.roll_dof])
        info = {'yaw_source': 'fixed' if yaw_mode == 'fixed' else 'sam_no_mask',
                'yaw_no_mask_reason': None if yaw_mode == 'fixed' else (yaw_est or {}).get('reason', 'no_estimate')}
    from .yaw_geometry import angle_error_deg, axis_angle

    if 'roll_hold' in plan:
        phi = effective_direction(sim, sim.hold_yaw(point, plan['roll_hold']))
    else:
        phi = axis_angle(plan['dir'][:2])
    info.update(yaw_mode=yaw_mode, yaw_deg=round(float(np.degrees(phi)) % 180.0, 2),
                yaw_err_vs_truth_deg=round(angle_error_deg(phi, axis_angle(d[:2])), 2))
    plan['yaw_info'] = info
    return plan


def run_grasp(sim, plan: dict, rest_s: float = REST_S, max_frames: int = 4000, render: bool = False) -> dict:
    """Execute the scripted pull with ``plan`` as the grasp target and let the pile come to rest. Returns grasp diagnostics."""
    from panda_cable_pile.constants import FRAME_DT

    assert sim.PHASES[sim.phase_idx][0] == 'pregrasp', 'run_grasp expects a settled pile (controller in pregrasp)'
    assert sim.DROPOFF_OFFSET is not None, 'only robots with a drop zone outside the box (SO-101) pull the cable out of the box'
    sim.target_override = plan
    sim._plan_grasp()  # settle() already planned the truth cable; pregrasp/descend re-plan from the override
    last = len(sim.PHASES) - 1
    diag = {'grip_force_reached': None, 'grip_width_m': None, 'held_distance_m': None, 'grasped_zmax_m': None}
    prev, frames = sim.PHASES[sim.phase_idx][0], 0
    while frames < max_frames:
        from .sim_setup import step_and_render
        step_and_render(sim, render)
        frames += 1
        name = sim.PHASES[sim.phase_idx][0]
        if name != prev:
            if name == 'hold':  # close just ended
                diag['grip_force_reached'] = bool(sim.grip_force_reached)
                diag['grip_width_m'] = float(sim.grip_width)
            elif name == 'lower' and plan['cable'] is not None:  # transfer just ended: is the grasped cable still with the hand?
                diag['held_distance_m'] = sim._held_distance()
                diag['grasped_zmax_m'] = float(sim.cable_state_0.body_q.numpy()[plan['cable']['bodies'], 2].max())
            prev = name
        if sim.phase_idx == last and sim.phase_time + 1e-9 >= sim.PHASES[last][1]:
            break
    else:
        raise RuntimeError(f'controller did not finish within {max_frames} frames (phase {prev})')
    for i in range(int(round((rest_s + REST_MAX_EXTRA_S) / FRAME_DT))):
        if i >= int(round(rest_s / FRAME_DT)) and sim.max_cable_speed()[0] < sim.REST_LIN:
            break
        from .sim_setup import step_and_render
        step_and_render(sim, render)
        frames += 1
    diag['frames'] = frames
    diag['ik_residual_m'] = {k: float(v) for k, v in sim.ik_residuals.items()}
    # Only the descend residual (TCP vs commanded grasp pose) says the arm could not get there; the pregrasp one is the lag of a moving arm.
    diag['unreachable'] = sim.ik_residuals.get('descend', float('inf')) > UNREACHABLE_M
    diag['cable_speed_end_m_s'] = sim.max_cable_speed()[0]
    return diag


def cable_box_report(sim, q0: np.ndarray, q1: np.ndarray) -> list[dict]:
    """Per cable: how much of it is outside the inner box and how far it moved between the settled state ``q0`` and ``q1``."""
    from panda_cable_pile.constants import CABLE_RADIUS

    lo, hi = sim._box_inner_rect()
    tol = 0.5 * CABLE_RADIUS
    out = []
    for k, c in enumerate(sim.cables):
        b = c['bodies']
        xy = q1[b, :2]
        outside = ((xy < lo - tol) | (xy > hi + tol)).any(axis=1)
        frac = float(outside.mean())
        disp = np.linalg.norm(q1[b, :3] - q0[b, :3], axis=1)
        out.append({'index': k, 'name': c['name'], 'n_bodies': len(b), 'n_outside': int(outside.sum()), 'frac_outside': round(frac, 3),
                    'status': 'outside' if frac >= OUT_FRAC else 'partial' if outside.any() else 'inside',
                    'disp_max_m': round(float(disp.max()), 4), 'disp_mean_m': round(float(disp.mean()), 4)})
    return out


def headline(report: list[dict], valid: list[int]) -> dict:
    """Fields used by score_sim: what happened to the correct (valid) cables and to all the others."""
    val = [r for r in report if r['index'] in valid]
    oth = [r for r in report if r['index'] not in valid]
    return {
        'valid_any_outside': any(r['status'] == 'outside' for r in val),  # a correct cable fully outside the box
        'valid_any_partial': any(r['status'] != 'inside' for r in val),  # ... or at least partly outside
        'valid_frac_outside_max': max((r['frac_outside'] for r in val), default=0.0),
        'others_outside': [r['name'] for r in oth if r['status'] == 'outside'],
        'others_partial': [r['name'] for r in oth if r['status'] == 'partial'],
        'n_others_outside': sum(r['status'] == 'outside' for r in oth),
        'n_others_any_out': sum(r['status'] != 'inside' for r in oth),
        'others_displaced': [r['name'] for r in oth if r['disp_max_m'] > MOVED_M],
    }


def replay_row(job: dict) -> dict:
    """Worker entry: replay one results row. ``job``: row, scenes_dir, filter_mirrors, optional yaw_mode ('truth'), sam_dir. Returns the output row."""
    from .score_hits import score_row
    from .scoring import Scenes
    from .sim_setup import make_sim, settle, state_sha256

    t0 = time.time()
    row = job['row']
    scene_dir = Path(job['scenes_dir']) / row['scene_id']
    scene = load_scene(scene_dir)
    gt = scene['gt']
    valid = list(row['valid_cable_indices'])
    yaw_mode = job.get('yaw_mode', 'truth')
    base = {'scene_id': row['scene_id'], 'prompt_id': row['prompt_id'], 'model': row.get('model'), 'tier': gt['tier'], 'seed': gt['seed'],
            'num_cables': gt['num_cables'], 'valid_cable_indices': valid, 'filter_mirrors': bool(job['filter_mirrors']),
            'yaw_mode': yaw_mode}

    pt = prediction_point(row)
    img_row = {**row, 'image': str(scene_dir / 'rgb.png')}
    base['outcome_img'] = score_row(img_row, Scenes(), PIXEL_TOL)['outcome']

    loc = locate(pt, scene)
    if loc['skip'] == 'no_point' and (row.get('parsed') or {}).get('status') == 'non_grasp_query':
        loc['skip'] = 'non_grasp'
    base.update(point_norm1000=loc['point_norm1000'], pixel=loc['pixel'], hit_xyz=loc['hit_xyz'], cable_under_pixel=loc['cable_under_pixel'])
    if loc['skip']:
        return {**base, 'status': f"skipped_{loc['skip']}", 'wall_s': round(time.time() - t0, 2)}

    yaw_est, sam_info = None, {}
    if yaw_mode == 'sam':
        from panda_cable_pile.perception import PixelToWorld
        from sam_stage import cache

        from .yaw_image import yaw_from_mask

        hit = cache.load(cache.path_for(scene_dir, *loc['pixel'], job.get('sam_dir', cache.CACHE_NAME)))
        if hit is None:
            return {**base, 'status': 'skipped_no_sam_mask', 'wall_s': round(time.time() - t0, 2)}
        h, w = scene['inst'].shape
        pmap = PixelToWorld(np.asarray(scene['meta']['K']), np.asarray(scene['meta']['T_world_cam']), w, h)
        yaw_est = yaw_from_mask(hit['mask'], scene['depth'], pmap, np.asarray(loc['hit_xyz'][:2]), tuple(loc['pixel']))
        sam_info = {'sam_px': yaw_est['mask_px'], 'sam_score': round(hit['score'], 3)}
        if loc['cable_under_pixel'] >= 0:
            truth = scene['inst'] == loc['cable_under_pixel']
            sam_info['sam_iou_vs_instance'] = round(float((hit['mask'] & truth).sum() / max((hit['mask'] | truth).sum(), 1)), 3)

    entry = {'seed': gt['seed'], 'num_cables': gt['num_cables'], 'sim': {'filter_mirrors': bool(job['filter_mirrors'])}}
    viewer = job.get('viewer')
    sim = make_sim(entry, viewer=viewer)
    info = settle(sim, render=viewer is not None)
    sha_ok = state_sha256(sim) == gt['state_sha256']
    base.update(pile_sha_ok=sha_ok, settle=info)
    if not sha_ok:
        return {**base, 'status': 'skipped_sha_mismatch', 'wall_s': round(time.time() - t0, 2)}

    q0 = sim.cable_state_0.body_q.numpy().copy()
    plan = make_plan(sim, loc, scene['depth'], yaw_mode, yaw_est)
    diag = run_grasp(sim, plan, render=viewer is not None)
    report = cable_box_report(sim, q0, sim.cable_state_0.body_q.numpy())
    if viewer is not None and job.get('hold_viewer'):  # keep the final scene visible until the window is closed
        print('replay finished - close the viewer window to continue', flush=True)
        while viewer.is_running():
            sim.render()
    return {**base, 'status': 'executed', 'world_point': [round(float(x), 5) for x in plan['point']], 'seg_index': plan['seg_index'],
            'tangent_cable': plan['tangent_cable'], **plan['yaw_info'], **sam_info, 'grasp': diag, **headline(report, valid), 'cables': report,
            'wall_s': round(time.time() - t0, 2)}
