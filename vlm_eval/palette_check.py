"""Palette swatch test: pairwise CIELAB distance between cable colours and against table / box colours.

    $PY -m vlm_eval.palette_check [--png data/palette.png]
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from panda_cable_pile.constants import CABLE_PALETTE, CAMERA_TABLE_COLOR, CAMERA_BOX_COLOR


def srgb_to_lab(rgb):
    c = np.asarray(rgb, dtype=float)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = M @ lin / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--png', default='data/palette.png')
    a = ap.parse_args()
    names = list(CABLE_PALETTE)
    lab = {n: srgb_to_lab(CABLE_PALETTE[n]) for n in names}
    bg = {'table': srgb_to_lab(CAMERA_TABLE_COLOR), 'box': srgb_to_lab(CAMERA_BOX_COLOR)}
    print(f'{len(names)} colours')
    print('\nnearest neighbour (CIELAB dE) and distance to table / box:')
    for n in names:
        others = sorted((float(np.linalg.norm(lab[n] - lab[m])), m) for m in names if m != n)
        print(f'  {n:9s} nearest {others[0][1]:9s} dE={others[0][0]:5.1f}   table dE={np.linalg.norm(lab[n]-bg["table"]):5.1f}  box dE={np.linalg.norm(lab[n]-bg["box"]):5.1f}')
    pairs = sorted((float(np.linalg.norm(lab[x] - lab[y])), x, y) for i, x in enumerate(names) for y in names[i + 1:])
    print('\n10 closest pairs:')
    for d, x, y in pairs[:10]:
        print(f'  {x:9s} {y:9s} dE={d:5.1f}')
    Path(a.png).parent.mkdir(parents=True, exist_ok=True)
    img = Image.new('RGB', (5 * 150, 4 * 90 + 0), tuple(int(255 * v) for v in CAMERA_TABLE_COLOR))
    d = ImageDraw.Draw(img)
    for i, n in enumerate(names):
        x, y = (i % 5) * 150, (i // 5) * 90
        d.rounded_rectangle([x + 10, y + 12, x + 140, y + 40], 12, fill=tuple(int(255 * v) for v in CABLE_PALETTE[n]))
        d.text((x + 12, y + 50), n, fill=(255, 255, 255))
    img.save(a.png)
    print(f'\nswatch image: {a.png}')


if __name__ == '__main__':
    main()
