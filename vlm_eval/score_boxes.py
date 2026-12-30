"""Stage-1 check of the two-stage pipeline: did the crop contain the target, and how does the final hit depend on that?

    PY=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python
    $PY -m vlm_eval.score_boxes vlm_eval/results/<run>__twostage.jsonl [--tol-px 8]

Per row P1-P4 with a valid cable (ground truth only: instance.npy + valid_cable_indices):
  * in_crop:   share of the target's visible pixels inside the crop window sent to stage 2 (best valid cable for P2); 1.0 for a
               full-image fallback. If this is low, stage 2 cannot hit the target.
  * box_iou:   IoU of the stage-1 box with the bounding box of the target's visible pixels (best valid cable); None without a box.
  * area:      crop window area as a share of the image (smaller = more zoom).
  * others:    number of other cables with >= 200 visible pixels in the crop (how much clutter the zoom removed).
Then the final point is hit-tested like score_hits, which splits the result into P(target in crop) and P(hit | in crop / not in crop).
Rows without a box (stage 1 said not found / prose) are listed as 'no box' and count as misses.
"""
import argparse
from statistics import mean, median

import numpy as np

from .score_hits import HIT_PROMPTS, score_row
from .scoring import Scenes, by_tier, load_rows, pct, table

IN_CROP_OK = 0.9
OTHER_MIN_PX = 200


def box_stats(row: dict, scenes: Scenes) -> dict:
    inst = scenes.instance(row)
    h, w = inst.shape
    valid = row['valid_cable_indices']
    rec = {'has_box': False, 'fallback': None, 'in_crop': None, 'box_iou': None, 'area': None, 'others': None}
    crop, box = row.get('crop'), (row.get('stage1') or {}).get('bbox_px')
    if not crop:
        return rec
    rec.update(has_box=True, fallback=crop.get('fallback'))
    x0, y0, x1, y1 = (int(round(crop[k])) for k in ('x0', 'y0', 'x1', 'y1'))
    win = inst[y0:y1, x0:x1]
    rec['area'] = (x1 - x0) * (y1 - y0) / (w * h)
    best_in, best_iou = 0.0, 0.0
    for c in valid:
        total = int((inst == c).sum())
        if not total:
            continue
        best_in = max(best_in, int((win == c).sum()) / total)
        if box:
            ys, xs = np.nonzero(inst == c)
            gx0, gy0, gx1, gy1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            iw, ih = min(gx1, box[2]) - max(gx0, box[0]), min(gy1, box[3]) - max(gy0, box[1])
            inter = max(iw, 0) * max(ih, 0)
            union = (gx1 - gx0) * (gy1 - gy0) + max(box[2] - box[0], 0) * max(box[3] - box[1], 0) - inter
            best_iou = max(best_iou, inter / union if union > 0 else 0.0)
    rec['in_crop'] = best_in
    rec['box_iou'] = best_iou if box else None
    ids, counts = np.unique(win[win >= 0], return_counts=True)
    rec['others'] = int(sum(n >= OTHER_MIN_PX for i, n in zip(ids, counts) if i not in valid))
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('results', nargs='+')
    ap.add_argument('--tol-px', type=float, default=8.0)
    a = ap.parse_args()
    scenes = Scenes()
    for path in a.results:
        rows, n_err = load_rows(path)
        rows = [r for r in rows if r['prompt_id'] in HIT_PROMPTS]
        recs = []
        for r in rows:
            hit = score_row(r, scenes, a.tol_px)
            if hit['outcome'] == 'no_gt':
                continue
            recs.append({**box_stats(r, scenes), 'hit': hit['outcome'] == 'hit', 'near': bool(hit['near']), 'tier': hit['tier']})
        print(f'\n=== {path}\n{len(recs)} scored rows P1-P4 ({n_err} dropped with error)')
        groups = by_tier([(r['tier'], r) for r in recs])

        def line(g):
            n = len(g)
            boxed = [r for r in g if r['has_box']]
            ok = [r for r in boxed if r['in_crop'] >= IN_CROP_OK]
            bad = [r for r in boxed if r['in_crop'] < IN_CROP_OK]
            iou = [r['box_iou'] for r in boxed if r['box_iou'] is not None]
            return [n, pct(n - len(boxed), n), pct(sum(bool(r['fallback']) for r in boxed), n), pct(len(ok), n),
                    f'{median(iou):.2f}' if iou else '-', f'{mean(r["area"] for r in boxed):.2f}' if boxed else '-',
                    f'{mean(r["others"] for r in boxed):.1f}' if boxed else '-',
                    pct(sum(r['hit'] for r in g), n), pct(sum(r['hit'] for r in ok), len(ok)), pct(sum(r['hit'] for r in bad), len(bad))]

        header = ['tier', 'n', 'no box', 'fallback', f'in crop>={IN_CROP_OK:g}', 'med IoU', 'crop area', 'others', 'hit', 'hit|in crop', 'hit|not in crop']
        print(table(header, [[t, *line(g)] for t, g in groups.items()],
                    'fallback = full image used because the box was unusable; others = mean # other cables in the crop; hit is over all rows'))


if __name__ == '__main__':
    main()
