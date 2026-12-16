"""Grasp yaw from a cached SAM mask (baseline step 3): PCA of the mask pixels near the grasp point, no simulation.

``yaw_from_mask`` is the library function the replay uses (``--yaw-mode sam``). The CLI measures it on real VLM points against the
ground-truth tangent that ``replay.make_plan`` uses today:

    $PY -m vlm_eval.yaw_image vlm_eval/results/scenes_v2__qwen2.5vl_3b__minimal__cluster.jsonl [--csv out.csv]

Rows are grouped by the image-space outcome of the VLM point: hit (on a valid cable), near (background within PIXEL_TOL of a valid cable),
wrong_cable (on another cable), background (further away). A row without a usable mask is ``ok=False`` with a reason; the replay
grasps it with the frozen-roll yaw (``yaw_source = 'sam_no_mask'``), the truth tangent is never substituted.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .yaw_geometry import MIN_POINTS, angle_error_deg, axis_angle, principal_direction, truth_tangent

RADIUS_M = 0.025  # local world-xy window around the grasp point for PCA
# A cable seen from above is ~5k px (full length, 960 px images); a SAM mask on the table is 10x that. Anything above is not one cable.
MAX_MASK_PX = 15000
# sqrt(lambda_max / lambda_min) of the mask pixels inside the window; a straight cable stretch is far above 1, a blob is about 1.
MIN_ELONGATION = 1.5


def yaw_from_mask(mask: np.ndarray, depth: np.ndarray, pmap, hit_xy: np.ndarray, pixel: tuple[int, int], radius: float = RADIUS_M) -> dict:
    """Cable direction (unit vector in world xy, sign arbitrary) from a boolean (H, W) SAM mask.

    ``pmap``: ``PixelToWorld`` (needs ``origin`` and ``rays``). ``hit_xy``: world xy of the grasp point. ``pixel``: (u, v) of the prompt.
    Returns ``{'ok', 'reason', 'dir', 'n', 'mask_px', 'elongation'}``; ``dir`` is None unless ``ok``. Failure reasons: ``empty``,
    ``point_outside_mask``, ``mask_too_large``, ``too_few_points``, ``not_elongated``.
    """
    u, v = pixel
    n_mask = int(mask.sum())
    out = {'ok': False, 'reason': None, 'dir': None, 'n': 0, 'mask_px': n_mask, 'elongation': None}
    if n_mask == 0:
        return {**out, 'reason': 'empty'}
    if not mask[v, u]:
        return {**out, 'reason': 'point_outside_mask'}
    if n_mask > MAX_MASK_PX:
        return {**out, 'reason': 'mask_too_large'}
    vs, us = np.nonzero(mask)
    valid = depth[vs, us] > 0  # mask pixels without depth are dropped
    vs, us = vs[valid], us[valid]
    xy = (pmap.origin + pmap.rays[vs, us].astype(np.float64) * depth[vs, us][:, None])[:, :2]
    near = xy[np.linalg.norm(xy - hit_xy, axis=1) <= radius]
    out['n'] = len(near)
    d = principal_direction(near)
    if d is None or len(near) < MIN_POINTS:
        return {**out, 'reason': 'too_few_points'}
    w = np.linalg.eigvalsh(np.cov(near.T))
    out['elongation'] = float(np.sqrt(w[1] / max(w[0], 1e-18)))
    if out['elongation'] < MIN_ELONGATION:
        return {**out, 'reason': 'not_elongated'}
    return {**out, 'ok': True, 'dir': d}


# ---------------------------------------------------------------- measurement on real VLM points


def outcome_class(rec: dict) -> str:
    o = rec['outcome']
    return 'hit' if o == 'hit' else 'wrong_cable' if o == 'wrong_cable' else 'near' if rec['near'] else 'background'


def truth_dir(gt: dict, cable_under: int, hit_xy: np.ndarray) -> np.ndarray:
    """Same rule as ``replay.make_plan``: the cable under the pixel, else the cable nearest in xy; chord around the nearest body."""
    polys = {c['index']: np.asarray(c['world_polyline']) for c in gt['cables']}
    if cable_under < 0:
        cable_under = min(polys, key=lambda k: np.linalg.norm(polys[k][:, :2] - hit_xy, axis=1).min())
    return truth_tangent(polys[cable_under], hit_xy)


def measure(results: str, scenes_dir: str, cache_name: str, prompts: list[str]) -> list[dict]:
    from panda_cable_pile.perception import PixelToWorld
    from sam_stage import cache

    from .replay import PIXEL_TOL, load_scene, locate
    from .score_hits import score_row
    from .scoring import Scenes, load_rows, prediction_point

    rows, _ = load_rows(results)
    rows = sorted((r for r in rows if r['prompt_id'] in prompts), key=lambda r: (r['scene_id'], r['prompt_id']))
    out, scenes, cur = [], Scenes(), (None, None, None)
    for r in rows:
        d = Path(scenes_dir) / r['scene_id']
        if cur[0] != r['scene_id']:
            sc = load_scene(d)
            h, w = sc['inst'].shape
            cur = (r['scene_id'], sc, PixelToWorld(np.asarray(sc['meta']['K']), np.asarray(sc['meta']['T_world_cam']), w, h))
        _, sc, pmap = cur
        loc = locate(prediction_point(r), sc, pmap)
        rec = score_row({**r, 'image': str(d / 'rgb.png')}, scenes, PIXEL_TOL)
        base = {'scene_id': r['scene_id'], 'prompt_id': r['prompt_id'], 'tier': sc['gt']['tier'], 'class': outcome_class(rec)}
        if loc['skip'] in ('no_point', 'outside_image', 'no_depth'):
            out.append({**base, 'ok': False, 'reason': f"skipped_{loc['skip']}", 'error_deg': None})
            continue
        u, v = loc['pixel']
        hit_xy = np.asarray(loc['hit_xyz'][:2])
        hit = cache.load(cache.path_for(d, u, v, cache_name))
        if hit is None:
            out.append({**base, 'ok': False, 'reason': 'not_cached', 'error_deg': None})
            continue
        y = yaw_from_mask(hit['mask'], sc['depth'], pmap, hit_xy, (u, v))
        truth = axis_angle(truth_dir(sc['gt'], loc['cable_under_pixel'], hit_xy))
        err = None if not y['ok'] else angle_error_deg(axis_angle(y['dir']), truth)
        out.append({**base, 'ok': y['ok'], 'reason': y['reason'], 'mask_px': y['mask_px'], 'n': y['n'],
                    'elongation': None if y['elongation'] is None else round(y['elongation'], 2), 'outside_box': loc['skip'] == 'outside_box',
                    'error_deg': None if err is None else round(err, 2)})
    return out


def line(g: list[dict]) -> str:
    n = len(g)
    e = np.array([r['error_deg'] for r in g if r['error_deg'] is not None])
    pc = lambda t: f'{100 * (e < t).sum() / n:5.1f}%'
    reasons = Counter(r['reason'] for r in g if not r['ok'])
    rs = ' '.join(f'{k}:{v}' for k, v in sorted(reasons.items()))
    if not len(e):
        return f'{n:5d} {0:5.1f}% {"-":>6} {"-":>6} {"-":>6} {"":>26}  {rs}'
    return (f'{n:5d} {100 * len(e) / n:5.1f}% {np.median(e):6.1f} {e.mean():6.1f} {np.percentile(e, 90):6.1f} '
            f'{pc(10)} {pc(20)} {pc(30)}  {rs}')


def report(rows: list[dict], key: str):
    print(f'{"":22s} {"n":>5} {"ok":>6} {"median":>6} {"mean":>6} {"p90":>6} {"<10°":>6} {"<20°":>6} {"<30°":>6}  failures')
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    for k in sorted(groups):
        print(f'{key + " " + str(k):22s} ' + line(groups[k]))
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('results')
    ap.add_argument('--scenes-dir', default='data/scenes_v2')
    ap.add_argument('--cache-name', default='sam_mobile')
    ap.add_argument('--prompts', nargs='*', default=['P1', 'P2', 'P3', 'P4'])
    ap.add_argument('--csv', default=None)
    a = ap.parse_args()
    rows = measure(a.results, a.scenes_dir, a.cache_name, a.prompts)
    print(f'{len(rows)} rows; error = angle between the SAM-PCA direction and the truth tangent (0..90°, a random direction averages 45°);\n'
          f'<T° columns are shares of ALL rows in the group, a failed estimate counts as a miss\n')
    for key, title in (('class', 'BY OUTCOME OF THE VLM POINT'), ('prompt_id', 'BY PROMPT'), ('tier', 'BY TIER')):
        print(f'=== {title} ===')
        report(rows, key)
    print('=== ALL ===')
    report([{**r, 'all': 'all'} for r in rows], 'all')
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            keys = sorted({k for r in rows for k in r})
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
        print(f'wrote {a.csv}')


if __name__ == '__main__':
    main()
