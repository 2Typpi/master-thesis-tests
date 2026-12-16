"""SAM mask quality on the existing scenes, against the simulator's instance map (no simulation, no VLM).

smoke       a few random cable pixels, print mask size / IoU / time per call, optional overlay images
experiment  random cable pixels, full image vs several crop sizes, table of IoU / spill / border contact per crop size

Metrics (``truth`` = ``instance.npy == cable under the prompt pixel``):
  iou_win   IoU restricted to the 256 px window around the prompt: the same region for every crop size, so crop sizes are comparable
  iou_full  IoU over the whole image (capped for crops, because the cable continues outside the crop)
  spill     share of the mask's pixels that lie on *other* cables; ``spill>10%`` counts masks that mostly leak into another cable
  border    the mask touches an edge of its crop window that is not also an image edge (SAM was cut off by the crop)
"""
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .masks import crop_box, load_model, segment

WINDOW = 256  # px, evaluation window of iou_win
SPILL_FRAC = 0.10  # a mask with more than this share of its pixels on other cables counts as "spills"


def load_scene(scene_dir: Path) -> dict:
    from PIL import Image
    return {'rgb': np.asarray(Image.open(scene_dir / 'rgb.png').convert('RGB')), 'inst': np.load(scene_dir / 'instance.npy'),
            'gt': json.loads((scene_dir / 'gt.json').read_text())}


def sample_pixels(inst: np.ndarray, n: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    flat = np.flatnonzero(inst.ravel() >= 0)
    out = []
    for pick in rng.choice(flat, size=min(n, len(flat)), replace=False):
        v, u = divmod(int(pick), inst.shape[1])
        out.append((u, v))
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def evaluate(mask: np.ndarray, inst: np.ndarray, u: int, v: int, box: tuple[int, int, int, int]) -> dict:
    h, w = inst.shape
    cable = int(inst[v, u])
    truth = inst == cable
    wx0, wy0, wx1, wy1 = crop_box(h, w, u, v, WINDOW)
    n = int(mask.sum())
    x0, y0, x1, y1 = box
    edges = ((x0 > 0 and mask[:, x0].any()), (x1 < w and mask[:, x1 - 1].any()), (y0 > 0 and mask[y0, :].any()), (y1 < h and mask[y1 - 1, :].any()))
    spill = float(((inst[mask] >= 0) & (inst[mask] != cable)).mean()) if n else 0.0
    return {'cable': cable, 'mask_px': n, 'truth_px': int(truth.sum()), 'empty': n == 0, 'misses_prompt': not bool(mask[v, u]),
            'iou_win': iou(mask[wy0:wy1, wx0:wx1], truth[wy0:wy1, wx0:wx1]), 'iou_full': iou(mask, truth), 'spill': spill,
            'spills': spill > SPILL_FRAC, 'border': bool(any(edges))}


def overlay(rgb: np.ndarray, mask: np.ndarray, truth: np.ndarray, box) -> np.ndarray:
    img = rgb.copy()
    img[mask] = (0.5 * img[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    miss = truth & ~mask
    img[miss] = (0.5 * img[miss] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


def scene_dirs(a) -> list[Path]:
    root = Path(a.scenes_dir)
    dirs = sorted(d for d in root.glob('scene_*') if (d / 'DONE').exists())
    if a.scenes is not None:
        dirs = [d for d in dirs if int(d.name.split('_')[1]) in set(a.scenes)]
    elif a.stride > 1:
        dirs = dirs[::a.stride]
    if not dirs:
        raise SystemExit(f'no scenes found in {root}')
    return dirs


def run(a, crops: list[int | None]) -> list[dict]:
    from PIL import Image

    model = load_model(a.ckpt)
    rng = np.random.default_rng(a.seed)
    out_dir = Path(a.out) if a.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    dirs = scene_dirs(a)
    for i, d in enumerate(dirs):
        sc = load_scene(d)
        for u, v in sample_pixels(sc['inst'], a.n, rng):
            for crop in crops:
                t = time.time()
                r = segment(model, sc['rgb'], (u, v), crop)
                dt = time.time() - t
                m = evaluate(r['mask'], sc['inst'], u, v, r['crop_box'])
                rows.append({'scene_id': d.name, 'tier': sc['gt']['tier'], 'u': u, 'v': v, 'crop': 'full' if crop is None else crop,
                             'score': round(r['score'], 3), 'time_s': round(dt, 3), **m})
                if out_dir:
                    Image.fromarray(overlay(sc['rgb'], r['mask'], sc['inst'] == m['cable'], r['crop_box'])).save(
                        out_dir / f"{d.name}_u{u}_v{v}_crop{rows[-1]['crop']}.png")
        if a.mode == 'smoke' or (i + 1) % 5 == 0 or i + 1 == len(dirs):
            print(f'{i + 1}/{len(dirs)} scenes, {len(rows)} calls', flush=True)
    return rows


def smoke(a):
    rows = run(a, [a.crop])
    for r in rows:
        print(f"{r['scene_id']} ({r['tier']}) px=({r['u']},{r['v']}) cable {r['cable']}: mask {r['mask_px']:6d} px (cable {r['truth_px']} px)  "
              f"IoU win {r['iou_win']:.2f} full {r['iou_full']:.2f}  score {r['score']:.2f}  spill {r['spill']:.2f}  {r['time_s']:.2f} s")
    t = [r['time_s'] for r in rows]
    print(f'\n{len(t)} calls, median {np.median(t):.2f} s, first {t[0]:.2f} s (includes warm-up)')


def table(rows: list[dict], key: str | None):
    head = f'{"":22s} {"n":>5} {"iou_win med":>11} {"mean":>6} {"<0.5":>6} {"iou_full med":>12} {"spill>10%":>9} {"border":>7} {"empty":>6} {"no-prompt":>9} {"s/call":>7}'
    print(head)
    groups = defaultdict(list)
    for r in rows:
        groups[(r[key] if key else 'all', r['crop'])].append(r)
    order = lambda c: (1, 0) if c == 'full' else (0, c)
    for (g, crop) in sorted(groups, key=lambda k: (str(k[0]), order(k[1]))):
        x = groups[(g, crop)]
        w = np.array([r['iou_win'] for r in x])
        pc = lambda f: f'{100 * np.mean([r[f] for r in x]):6.1f}%'
        label = f'crop {crop}' + (f' [{g}]' if key else '')
        print(f'{label:22s} {len(x):5d} {np.median(w):11.2f} {w.mean():6.2f} {100 * (w < 0.5).mean():5.1f}% '
              f'{np.median([r["iou_full"] for r in x]):12.2f} {pc("spills"):>9} {pc("border"):>7} {pc("empty"):>6} {pc("misses_prompt"):>9} '
              f'{np.mean([r["time_s"] for r in x]):7.2f}')
    print()


def experiment(a):
    crops = [None if c == 0 else c for c in a.crops]
    rows = run(a, crops)
    print(f'\n{len(rows) // len(crops)} random cable pixels from {len({r["scene_id"] for r in rows})} scenes, seed {a.seed} '
          f'(crop 0 = full image)\n')
    print('=== ALL ===')
    table(rows, None)
    print('=== BY TIER ===')
    table(rows, 'tier')
    print('iou_win: IoU inside the 256 px window around the prompt (same region for every crop); spill>10%: mask has >10% of its pixels on '
          'other cables; border: mask touches a cut edge of its crop; no-prompt: mask does not contain the prompt pixel')
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f'wrote {a.csv}')
