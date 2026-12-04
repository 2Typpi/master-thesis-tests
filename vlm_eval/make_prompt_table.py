"""Scenes x prompts -> manifest/prompts.jsonl (150 x 6 rows) with ground-truth valid cable sets.

    $PY -m vlm_eval.make_prompt_table [--data data/scenes_v1]

``rows_for_scene`` is also used by ``run_vlm`` to build the prompts for any scene folder.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import config as C
from .colour import srgb_to_lab
from .prompts import PROMPTS, COLOR_PROMPTS, build_prompt, build_florence_prompt


def _fallback_colour(cables: list[dict]) -> str | None:
    """No PROMPT_COLORS cable is usable: ask for the visible cable whose colour is farthest (CIELAB dE) from every other cable in
    this scene, i.e. the least confusable one here. Deterministic (ties -> alphabetical)."""
    vis = [c for c in cables if c['visible_px'] >= C.MIN_VISIBLE_PX]
    if not vis:
        return None
    lab = {c['colour']: srgb_to_lab(c['rgb']) for c in cables}
    def margin(c):
        others = [float(np.linalg.norm(lab[c['colour']] - lab[o['colour']])) for o in cables if o is not c]
        return min(others, default=np.inf)
    return min(vis, key=lambda c: (-margin(c), c['colour']))['colour']


def rows_for_scene(scene_dir, seed: int | None = None, stats: Counter | None = None) -> list[dict]:
    """Prompt rows (P1-P6) for one scene folder. If no PROMPT_COLORS cable is usable, P1/P3/P4 fall back to the scene's most
    distinctive visible cable (rows get ``color_fallback=True``); they are only skipped if no cable is visible at all.

    Everything is derived from ``<scene_dir>/gt.json``; ``seed`` defaults to the seed stored there, which is the frozen one.
    """
    scene_dir = Path(scene_dir)
    stats = Counter() if stats is None else stats
    gt = json.loads((scene_dir / 'gt.json').read_text())
    seed = gt['seed'] if seed is None else seed
    cables = gt['cables']
    usable = sorted({c['colour'] for c in cables if c['colour'] in C.PROMPT_COLORS and c['visible_px'] >= C.MIN_VISIBLE_PX})
    rng = np.random.default_rng([seed, 99])
    color = str(rng.choice(usable)) if usable else None
    fallback = color is None
    if fallback:
        color = _fallback_colour(cables)
        stats['scenes_with_fallback_colour' if color else 'scenes_without_prompt_colour'] += 1
    rows = []
    for pid, p in PROMPTS.items():
        if pid in COLOR_PROMPTS and color is None:
            continue
        text, wrapped = build_prompt(pid, color)
        f_task, f_text = build_florence_prompt(pid, color)
        if pid in COLOR_PROMPTS:
            valid = [c['index'] for c in cables if c['colour'] == color]
        elif pid == 'P2':
            valid = [c['index'] for c in cables if c['topmost'] and c['visible_px'] >= C.MIN_VISIBLE_PX]
            stats['P2_empty_valid_set'] += (not valid)
            stats['P2_multi_valid_set'] += (len(valid) > 1)
        else:
            valid = []
        rows.append({'scene_id': scene_dir.name, 'prompt_id': pid, 'category': p['category'], 'color': color if pid in COLOR_PROMPTS else None, 'color_fallback': fallback and pid in COLOR_PROMPTS,
                     'prompt_text': text, 'wrapped_prompt': wrapped, 'florence_task': f_task, 'florence_text': f_text, 'expected_status': p['expected_status'],
                     'valid_cable_indices': valid, 'image': str(scene_dir / 'rgb.png')})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=C.DATA_DIR)
    ap.add_argument('--out', default=str(Path(C.MANIFEST_DIR) / 'prompts.jsonl'))
    a = ap.parse_args()
    frozen_path = Path(C.MANIFEST_DIR) / 'scenes.json'
    if frozen_path.exists():
        scenes = [(s['scene_id'], s['seed']) for s in json.loads(frozen_path.read_text())['scenes']]
    else:  # scenes.json is only written by a full generate_scenes run; gt.json carries the same seed
        scenes = [(d.name, None) for d in sorted(Path(a.data).glob('scene_*')) if (d / 'DONE').exists()]
    rows, stats = [], Counter()
    for scene_id, seed in scenes:
        rows += rows_for_scene(Path(a.data) / scene_id, seed, stats)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    print(f'{len(rows)} rows -> {a.out}; {dict(stats)}; per prompt {dict(Counter(r["prompt_id"] for r in rows))}')


if __name__ == '__main__':
    main()
