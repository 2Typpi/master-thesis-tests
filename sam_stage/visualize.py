"""``--mode viz``: contact sheet of cached masks. One tile per grasp row: the SAM crop around the VLM point with
inside the SAM mask = original colours, outside = dark grey, pixels of the cable under the point that SAM missed = light grey
(from ``instance.npy``), yellow cross = VLM point. (Tinting was tried first, but red/blue cables are indistinguishable from the tint).
PIL only (no matplotlib in the ``sam`` env)."""
from pathlib import Path

import numpy as np

from . import cache
from .build_cache import load_rows, pixel_of

TILE_SCALE = 2


def tile(d: Path, u: int, v: int, label: str, cache_name: str):
    from PIL import Image, ImageDraw

    hit = cache.load(cache.path_for(d, u, v, cache_name))
    if hit is None:
        return None
    rgb = np.asarray(Image.open(d / 'rgb.png').convert('RGB')).copy()
    inst = np.load(d / 'instance.npy')
    m = hit['mask']
    cable = int(inst[v, u])
    grey = rgb.mean(axis=2, keepdims=True).repeat(3, axis=2)
    out = (0.35 * grey).astype(np.uint8)  # outside the mask: dark grey
    if cable >= 0:  # cable pixels SAM missed: light grey
        miss = (inst == cable) & ~m
        out[miss] = (0.85 * grey[miss] + 40).clip(0, 255).astype(np.uint8)
    out[m] = rgb[m]  # inside the mask: original colours
    rgb = out
    x0, y0, x1, y1 = hit['crop_box']
    im = Image.fromarray(rgb[y0:y1, x0:x1]).resize(((x1 - x0) * TILE_SCALE, (y1 - y0) * TILE_SCALE), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    cx, cy = (u - x0 + 0.5) * TILE_SCALE, (v - y0 + 0.5) * TILE_SCALE
    dr.line([cx - 10, cy, cx + 10, cy], fill=(255, 255, 0), width=2)
    dr.line([cx, cy - 10, cx, cy + 10], fill=(255, 255, 0), width=2)
    text = f"{label}  score {hit['score']:.2f}  {int(m.sum())} px" + ('' if cable >= 0 else '  (point on background)')
    dr.rectangle([0, 0, im.width, 14], fill=(0, 0, 0))
    dr.text((3, 2), text, fill=(255, 255, 255))
    return im


def viz(a):
    from PIL import Image

    rows = [r for r in load_rows(a.results) if r['prompt_id'] in a.prompts]
    if a.scenes is not None:
        rows = [r for r in rows if int(r['scene_id'].split('_')[1]) in set(a.scenes)]
    rows.sort(key=lambda r: (r['scene_id'], r['prompt_id']))
    if a.sample and len(rows) > a.sample:
        rows = [rows[i] for i in sorted(np.random.default_rng(a.seed).choice(len(rows), a.sample, replace=False))]
    tiles = []
    for r in rows:
        pt = (r.get('parsed') or {}).get('grasp_point_xy')
        px = None if pt is None else pixel_of(pt, a.size, a.size)
        if px is None:
            continue
        t = tile(Path(a.scenes_dir) / r['scene_id'], *px, f"{r['scene_id'][6:]} {r['prompt_id']}", a.cache_name)
        if t is not None:
            tiles.append(t)
    if not tiles:
        raise SystemExit('no cached masks for the selected rows (run --mode results first)')
    cols = min(a.cols, len(tiles))
    n_rows = -(-len(tiles) // cols)
    w, h = tiles[0].size
    sheet = Image.new('RGB', (cols * w, n_rows * h), (30, 30, 30))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * w, (i // cols) * h))
    out = Path(a.out or '/tmp/sam_viz') / 'masks.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f'{len(tiles)} tiles -> {out}  (coloured = SAM mask, dark grey = outside, light grey = cable pixels SAM missed, yellow + = VLM point)')
