"""``--mode results``: run SAM at every predicted grasp pixel of a VLM results file and cache the masks (see ``cache.py``).

Rows are read like ``vlm_eval.scoring.load_rows`` (one row per (scene, prompt), the last one wins, rows with an ``error`` dropped) and the
pixel is computed like ``vlm_eval.replay.locate`` (``floor(p / 1000 * size)``), repeated here so this package stays independent of
``vlm_eval``. Only rows with ``parsed.grasp_point_xy`` are used (openai-compatible VLMs); Florence-2 box rows are not supported.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import cache
from .masks import load_model, segment

GRASP_PROMPTS = ('P1', 'P2', 'P3', 'P4')  # P5/P6 are controls without a grasp


def load_rows(path: str) -> list[dict]:
    last = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            last[(r['scene_id'], r['prompt_id'])] = r
    return [r for r in last.values() if not r.get('error')]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def pixel_of(pt, w: int, h: int) -> tuple[int, int] | None:
    u, v = int(np.floor(pt[0] / 1000.0 * w)), int(np.floor(pt[1] / 1000.0 * h))
    return (u, v) if (0 <= u < w and 0 <= v < h) else None


def build(a):
    from PIL import Image

    rows = [r for r in load_rows(a.results) if r['prompt_id'] in a.prompts]
    if a.scenes is not None:
        rows = [r for r in rows if int(r['scene_id'].split('_')[1]) in set(a.scenes)]
    if any((r.get('florence') or {}).get('bboxes_norm1000') for r in rows):
        raise SystemExit('Florence-2 box rows are not supported by --mode results (only parsed.grasp_point_xy)')
    by_scene: dict[str, set[tuple[int, int]]] = {}
    n_nopt = n_out = 0
    for r in rows:
        pt = (r.get('parsed') or {}).get('grasp_point_xy')
        if pt is None:
            n_nopt += 1
            continue
        px = pixel_of(pt, a.size, a.size)  # scenes are square; checked against the real image size below
        if px is None:
            n_out += 1
            continue
        by_scene.setdefault(r['scene_id'], set()).add(px)
    root = Path(a.scenes_dir)
    todo = {s: sorted(p for p in px if not cache.path_for(root / s, *p, a.cache_name).exists()) for s, px in by_scene.items()}
    n_all, n_todo = sum(len(v) for v in by_scene.values()), sum(len(v) for v in todo.values())
    print(f'{len(rows)} rows ({",".join(a.prompts)}): {n_nopt} without a point, {n_out} outside the image; {n_all} distinct pixels in '
          f'{len(by_scene)} scenes, {n_all - n_todo} already cached, {n_todo} to do', flush=True)
    if a.dry_run or n_todo == 0:
        return
    ckpt = Path(a.ckpt)
    info = {'checkpoint': ckpt.name, 'sha256': sha256(ckpt), 'crop': a.crop, 'prompt': 'one positive point'}
    import torch
    import ultralytics
    info.update(ultralytics=ultralytics.__version__, torch=torch.__version__.split('+')[0])
    model = load_model(ckpt)
    done, t0 = 0, time.time()
    for s, pixels in sorted(todo.items()):
        if not pixels:
            continue
        d = root / s
        old = d / a.cache_name / 'INFO.json'
        if old.exists():
            prev = json.loads(old.read_text())
            if (prev.get('sha256'), prev.get('crop')) != (info['sha256'], info['crop']):
                raise SystemExit(f'{old} was written with another checkpoint/crop ({prev}); use another --cache-name')
        rgb = np.asarray(Image.open(d / 'rgb.png').convert('RGB'))
        if rgb.shape[0] != a.size or rgb.shape[1] != a.size:
            raise SystemExit(f'{d / "rgb.png"} is {rgb.shape[1]}x{rgb.shape[0]}, expected {a.size}x{a.size} (--size)')
        cache.write_info(d, info, a.cache_name)
        for u, v in pixels:
            r = segment(model, rgb, (u, v), a.crop)
            cache.save(cache.path_for(d, u, v, a.cache_name), r['mask'], r['score'], r['crop_box'], (u, v))
            done += 1
        print(f'{s}: {len(pixels)} masks   [{done}/{n_todo}, {time.time() - t0:.0f} s]', flush=True)
    print(f'done: {done} masks in {time.time() - t0:.0f} s')
