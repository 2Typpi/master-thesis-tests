"""Scenes x prompts -> manifest/prompts.jsonl (150 x 6 rows) with ground-truth valid cable sets.

    $PY -m vlm_eval.make_prompt_table [--data data/scenes_v1]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import config as C
from .prompts import PROMPTS, COLOR_PROMPTS, build_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=C.DATA_DIR)
    ap.add_argument('--out', default=str(Path(C.MANIFEST_DIR) / 'prompts.jsonl'))
    a = ap.parse_args()
    frozen = json.loads((Path(C.MANIFEST_DIR) / 'scenes.json').read_text())['scenes']
    rows, stats = [], Counter()
    for s in frozen:
        gt = json.loads((Path(a.data) / s['scene_id'] / 'gt.json').read_text())
        cables = gt['cables']
        usable = sorted({c['colour'] for c in cables if c['colour'] in C.PROMPT_COLORS and c['visible_px'] >= C.MIN_VISIBLE_PX})
        rng = np.random.default_rng([s['seed'], 99])
        color = str(rng.choice(usable)) if usable else None
        if color is None:
            stats['scenes_without_prompt_colour'] += 1
        for pid, p in PROMPTS.items():
            if pid in COLOR_PROMPTS and color is None:
                continue
            text, wrapped = build_prompt(pid, color)
            if pid in COLOR_PROMPTS:
                valid = [c['index'] for c in cables if c['colour'] == color]
            elif pid == 'P2':
                valid = [c['index'] for c in cables if c['topmost'] and c['visible_px'] >= C.MIN_VISIBLE_PX]
                stats['P2_empty_valid_set'] += (not valid)
                stats['P2_multi_valid_set'] += (len(valid) > 1)
            else:
                valid = []
            rows.append({'scene_id': s['scene_id'], 'prompt_id': pid, 'category': p['category'], 'color': color if pid in COLOR_PROMPTS else None,
                         'prompt_text': text, 'wrapped_prompt': wrapped, 'expected_status': p['expected_status'],
                         'valid_cable_indices': valid, 'image': f"{C.DATA_DIR}/{s['scene_id']}/rgb.png"})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    print(f'{len(rows)} rows -> {a.out}; {dict(stats)}; per prompt {dict(Counter(r["prompt_id"] for r in rows))}')


if __name__ == '__main__':
    main()
