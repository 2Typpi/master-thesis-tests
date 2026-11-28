"""Contact sheet + GT-overlay for visual spot checks.

    $PY -m vlm_eval.contact_sheet --scenes 0 1 2 3 --out data/sheet.png [--data data/scenes_v1]
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from . import config as C


def overlay(scene_dir: Path) -> Image.Image:
    img = Image.open(scene_dir / 'rgb.png').convert('RGB')
    gt = json.loads((scene_dir / 'gt.json').read_text())
    w, h = img.size
    d = ImageDraw.Draw(img)
    for c in gt['cables']:
        pts = [(x / 1000 * w, y / 1000 * h) for x, y in c['pixel_polyline_norm1000']]
        d.line(pts, fill=(255, 255, 255) if c['colour'] in ('black', 'navy') else (0, 0, 0), width=1)
        d.text(pts[len(pts) // 2], f"{c['index']}{'*' if c['topmost'] else ''}", fill=(255, 255, 0))
    for x in gt['crossings']:
        px, py = x['pixel_norm1000'][0] / 1000 * w, x['pixel_norm1000'][1] / 1000 * h
        d.ellipse([px - 3, py - 3, px + 3, py + 3], outline=(255, 0, 255))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=C.DATA_DIR)
    ap.add_argument('--scenes', type=int, nargs='+', required=True)
    ap.add_argument('--out', default='data/sheet.png')
    ap.add_argument('--overlay', action='store_true')
    ap.add_argument('--cols', type=int, default=4)
    ap.add_argument('--crop', type=float, default=0.55, help='keep the central fraction (the box fills ~1/3 of the frame)')
    a = ap.parse_args()
    ims = []
    for i in a.scenes:
        d = Path(a.data) / f'scene_{i:03d}'
        im = overlay(d) if a.overlay else Image.open(d / 'rgb.png').convert('RGB')
        w, h = im.size
        m = (1 - a.crop) / 2
        im = im.crop((int(w * m), int(h * m), int(w * (1 - m)), int(h * (1 - m)))).resize((360, 360))
        ImageDraw.Draw(im).text((6, 6), f'scene_{i:03d}', fill=(255, 255, 255))
        ims.append(im)
    rows = (len(ims) + a.cols - 1) // a.cols
    sheet = Image.new('RGB', (a.cols * 360, rows * 360))
    for k, im in enumerate(ims):
        sheet.paste(im, ((k % a.cols) * 360, (k // a.cols) * 360))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out)
    print(a.out)


if __name__ == '__main__':
    main()
