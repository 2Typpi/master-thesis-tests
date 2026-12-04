"""Shared helpers for the scoring scripts (score_hits, score_controls): result loading, scene ground truth, per-tier tables."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .florence2 import box_centre, pick_box


def load_rows(path) -> tuple[list[dict], int]:
    """Rows of a results JSONL, one per (scene, prompt). The file is append-only, so a retried row appears twice: the last one wins.
    Rows that still carry an ``error`` (no answer at all) are dropped and only counted -> (rows, n_errors)."""
    last = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            last[(r['scene_id'], r['prompt_id'])] = r
    rows = [r for r in last.values() if not r.get('error')]
    return rows, len(last) - len(rows)


def prediction_point(row: dict) -> list[float] | None:
    """Predicted grasp point, normalised 0..1000, or None. Same rule as draw_predictions: Florence-2 rows are recomputed from the
    smallest box (older runs logged the centre of the largest); everything else uses parsed.grasp_point_xy."""
    boxes = (row.get('florence') or {}).get('bboxes_norm1000', [])
    if boxes:
        return box_centre(pick_box(boxes))
    return (row.get('parsed') or {}).get('grasp_point_xy')


class Scenes:
    """Lazy cache of per-scene ground truth, found via the row's ``image`` path (<scene_dir>/rgb.png)."""

    def __init__(self):
        self._gt, self._inst = {}, {}

    def dir(self, row: dict) -> Path:
        return Path(row['image']).parent

    def gt(self, row: dict) -> dict:
        d = self.dir(row)
        if d not in self._gt:
            self._gt[d] = json.loads((d / 'gt.json').read_text())
        return self._gt[d]

    def instance(self, row: dict) -> np.ndarray:
        """(H, W) int16 map: cable index per visible pixel, -1 = background."""
        d = self.dir(row)
        if d not in self._inst:
            self._inst[d] = np.load(d / 'instance.npy')
        return self._inst[d]

    def tier(self, row: dict) -> str:
        return self.gt(row)['tier']


def pct(k: int, n: int) -> str:
    return f'{100 * k / n:5.1f}%' if n else '    - '


def table(header: list[str], rows: list[list], title: str = '') -> str:
    """Plain-text table, first column left-aligned, the rest right-aligned."""
    cells = [header] + [[str(c) for c in r] for r in rows]
    w = [max(len(r[i]) for r in cells) for i in range(len(header))]
    line = lambda r: '  '.join(c.ljust(w[0]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r))
    out = ([title] if title else []) + [line(cells[0]), '  '.join('-' * x for x in w)] + [line(r) for r in cells[1:]]
    return '\n'.join(out)


def by_tier(items: list[tuple[str, dict]]) -> dict[str, list[dict]]:
    """[(tier, record)] -> {tier: records} in tier order, plus an 'ALL' entry."""
    g = defaultdict(list)
    for tier, rec in items:
        g[tier].append(rec)
    out = {t: g[t] for t in sorted(g)}
    out['ALL'] = [rec for _, rec in items]
    return out
