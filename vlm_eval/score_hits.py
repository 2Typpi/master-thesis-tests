"""Hit test for the grasp prompts P1-P4: is the predicted point on a valid cable, and if not, how far away is it?

    PY=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python
    $PY -m vlm_eval.score_hits vlm_eval/results/scenes_v1__qwen2.5vl_3b__minimal.jsonl     # run from the repo root
    $PY -m vlm_eval.score_hits <results.jsonl> [<more.jsonl> ...] [--tol-px 8] [--no-csv]

Per row (scene x prompt), using ground truth only (instance.npy + valid_cable_indices of the row):
  * the point (normalised 0..1000) is converted to a pixel of the instance map
  * outcome:  hit          the pixel belongs to a valid cable (strict)
              wrong_cable  the pixel belongs to another cable
              background   the pixel belongs to no cable (table / box floor)
              no_point     the model returned no point (refusal / "not found") -> counts as a failure
  * dist_px:  Euclidean distance to the nearest visible pixel of a valid cable (0 for a hit)
  * near:     dist_px <= --tol-px, i.e. a hit that tolerates edge pixels / a few px of error (cable is ~15 px wide)
Rows without a usable ground truth are excluded and counted separately: empty valid set (e.g. P2 with no topmost cable) or a valid
cable with no visible pixel. The instance map holds visible pixels only, so a point on an occluding cable is a miss.

Output: per-row CSV next to the results (<stem>__hits.csv) and a table per tier (P1-P4 pooled, not split by prompt).
"""
import argparse
import csv
from pathlib import Path
from statistics import mean, median

import numpy as np

from .scoring import Scenes, by_tier, load_rows, pct, prediction_point, table

HIT_PROMPTS = ('P1', 'P2', 'P3', 'P4')


def score_row(row: dict, scenes: Scenes, tol_px: float) -> dict:
    """Hit-test one row. ``outcome`` is 'no_gt' when there is nothing to compare against."""
    rec = {'scene_id': row['scene_id'], 'prompt_id': row['prompt_id'], 'tier': scenes.tier(row), 'valid': row['valid_cable_indices'],
           'x_px': None, 'y_px': None, 'hit_cable': None, 'outcome': None, 'hit': None, 'near': None, 'dist_px': None,
           'nearest_x_px': None, 'nearest_y_px': None}
    inst = scenes.instance(row)
    mask = np.isin(inst, row['valid_cable_indices'])
    if not row['valid_cable_indices'] or not mask.any():
        rec['outcome'] = 'no_gt'
        return rec
    pt = prediction_point(row)
    if not pt:
        rec.update(outcome='no_point', hit=False, near=False)
        return rec
    h, w = inst.shape
    x, y = pt[0] / 1000 * w, pt[1] / 1000 * h
    xi, yi = min(max(int(round(x)), 0), w - 1), min(max(int(round(y)), 0), h - 1)  # a point outside the image is clamped to its edge
    ys, xs = np.nonzero(mask)
    d2 = (xs - x) ** 2 + (ys - y) ** 2
    k = int(d2.argmin())
    dist = float(np.sqrt(d2[k]))
    cable = int(inst[yi, xi])
    outcome = 'hit' if cable in row['valid_cable_indices'] else 'wrong_cable' if cable >= 0 else 'background'
    nx, ny = (x, y) if outcome == 'hit' else (float(xs[k]), float(ys[k]))  # nearest valid pixel (the point itself for a hit)
    rec.update(x_px=round(x, 1), y_px=round(y, 1), hit_cable=cable, outcome=outcome, hit=outcome == 'hit',
               near=outcome == 'hit' or dist <= tol_px, dist_px=round(0.0 if outcome == 'hit' else dist, 1),
               nearest_x_px=round(nx, 1), nearest_y_px=round(ny, 1))
    return rec


def summarise(recs: list[dict]) -> list:
    """Table cells for one group of scorable records."""
    n = len(recs)
    d = [r['dist_px'] for r in recs if r['dist_px'] is not None]
    count = lambda k: sum(r['outcome'] == k for r in recs)
    return [n, pct(count('hit'), n), pct(sum(bool(r['near']) for r in recs), n), pct(count('wrong_cable'), n), pct(count('background'), n),
            pct(count('no_point'), n), f'{median(d):.1f}' if d else '-', f'{mean(d):.1f}' if d else '-']


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('results', nargs='+', help='results JSONL file(s) written by run_vlm')
    ap.add_argument('--tol-px', type=float, default=8.0, help='"near" threshold in pixels (default 8, about half a cable width)')
    ap.add_argument('--no-csv', action='store_true', help='print only, do not write the per-row CSV')
    a = ap.parse_args()

    scenes = Scenes()
    for path in a.results:
        rows, n_err = load_rows(path)
        rows = [r for r in rows if r['prompt_id'] in HIT_PROMPTS]
        recs = [score_row(r, scenes, a.tol_px) for r in rows]
        scored = [r for r in recs if r['outcome'] != 'no_gt']
        print(f'\n=== {path}')
        print(f'{len(rows)} rows P1-P4, {len(scored)} scored, {len(recs) - len(scored)} without ground truth, {n_err} dropped with error; near = dist <= {a.tol_px:g} px')
        if not a.no_csv:
            out = Path(path).with_name(Path(path).stem + '__hits.csv')
            with open(out, 'w', newline='') as f:
                wr = csv.DictWriter(f, fieldnames=list(recs[0])) if recs else None
                if wr:
                    wr.writeheader()
                    wr.writerows(recs)
            print(f'per-row results -> {out}')
        groups = by_tier([(r['tier'], r) for r in scored])
        header = ['tier', 'n', 'hit', f'near<={a.tol_px:g}px', 'wrong cable', 'background', 'no point', 'median px', 'mean px']
        print(table(header, [[t, *summarise(g)] for t, g in groups.items()], 'rates over all scored rows (a refusal counts as a miss); px stats over rows with a point'))


if __name__ == '__main__':
    main()
