"""Draw the grasp point a VLM returned onto the scene image.

For every row of a results JSONL, ``parsed.grasp_point_xy`` (normalised 0..1000, [0,0] = top-left) is drawn on the scene's
rgb.png and saved next to it: ``<scene_dir>/pred_<model>_<prompt_id>.png``.

    PY=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python
    $PY -m vlm_eval.draw_predictions vlm_eval/results/scenes_v1__microsoft_Florence-2-base.jsonl
    $PY -m vlm_eval.draw_predictions <results.jsonl> --scenes 0 1 --prompts P1 P2 --all-boxes

By default one bounding box is drawn (yellow): the one the grasp point is taken from, i.e. the smallest of the Florence-2 boxes
in ``florence.bboxes_norm1000`` (florence2.pick_box). The point is recomputed from that box, so rows logged with an older
selection rule (the first run used the largest) are drawn consistently without re-running the model. --all-boxes also draws
the others (thin), --no-boxes none. Rows without boxes (e.g. the openai backend) just get the point.
"""
import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw

from .florence2 import box_centre, pick_box

MARKER = (255, 0, 255)  # magenta: not used by any cable colour, readable on the grey floor and dark box


def model_slug(model: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '_', model)


def draw_point(d: ImageDraw.ImageDraw, px: float, py: float, r: int = 12) -> None:
    """Ring + crosshair with a white halo so it stays visible on every background."""
    for colour, w in (((255, 255, 255), 5), (MARKER, 2)):
        d.ellipse([px - r, py - r, px + r, py + r], outline=colour, width=w)
        d.line([px - r - 6, py, px + r + 6, py], fill=colour, width=w)
        d.line([px, py - r - 6, px, py + r + 6], fill=colour, width=w)


BOX = (255, 220, 0)


def render(row: dict, boxes: str) -> Image.Image | None:
    """Scene image with the predicted grasp point (None if the model returned no point)."""
    bxs = (row.get('florence') or {}).get('bboxes_norm1000', [])
    selected = pick_box(bxs)
    xy = box_centre(selected) if selected else (row.get('parsed') or {}).get('grasp_point_xy')
    if not xy:
        return None
    img = Image.open(row['image']).convert('RGB')
    w, h = img.size
    d = ImageDraw.Draw(img)
    if boxes != 'none':
        for b in bxs:
            if boxes == 'one' and b is not selected:
                continue
            r = [b[0] / 1000 * w, b[1] / 1000 * h, b[2] / 1000 * w, b[3] / 1000 * h]
            d.rectangle(r, outline=(0, 0, 0), width=4 if b is selected else 3)  # dark halo for contrast
            d.rectangle(r, outline=BOX, width=2 if b is selected else 1)
    draw_point(d, xy[0] / 1000 * w, xy[1] / 1000 * h)
    label = f'{row["scene_id"]} {row["prompt_id"]}: {row["prompt_text"]}'
    d.rectangle([0, 0, w, 16], fill=(0, 0, 0))
    d.text((4, 2), label, fill=(255, 255, 255))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('results', help='results JSONL written by run_vlm')
    ap.add_argument('--scenes', type=int, nargs='*', default=None, help='scene indices (default: all)')
    ap.add_argument('--prompts', nargs='*', default=None, help='prompt ids, e.g. P1 P2 (default: all)')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--all-boxes', dest='boxes', action='store_const', const='all', help='draw every returned box, not just the selected one')
    g.add_argument('--no-boxes', dest='boxes', action='store_const', const='none', help='draw no bounding box')
    ap.set_defaults(boxes='one')
    a = ap.parse_args()

    n_saved = n_skipped = 0
    for line in Path(a.results).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if a.scenes is not None and int(row['scene_id'].split('_')[1]) not in a.scenes:
            continue
        if a.prompts is not None and row['prompt_id'] not in a.prompts:
            continue
        img = render(row, a.boxes)
        if img is None:
            n_skipped += 1
            continue
        out = Path(row['image']).parent / f'pred_{model_slug(row["model"])}{"_minimal" if row.get("prompt_style") == "minimal" else ""}_{row["prompt_id"]}.png'
        img.save(out)
        n_saved += 1
    print(f'saved {n_saved} images next to the scene data (skipped {n_skipped} rows without a grasp point)')


if __name__ == '__main__':
    main()
