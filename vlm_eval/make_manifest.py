"""Deterministic scene plan: tiers, cable counts, candidate seeds. No simulation involved.

    $PY -m vlm_eval.make_manifest        # writes vlm_eval/manifest/plan.json
"""
import json
from pathlib import Path

import numpy as np

from . import config as C


def build_plan() -> list[dict]:
    rng = np.random.default_rng(C.MASTER_SEED)
    tiers = [t for t in C.TIERS for _ in range(t[3])]
    counts = [int(rng.integers(t[1], t[2] + 1)) for t in tiers]
    order = rng.permutation(len(tiers))  # interleave tiers so a partial run stays representative
    return [{'scene_id': f'scene_{i:03d}', 'index': i, 'tier': tiers[j][0], 'num_cables': counts[j]} for i, j in enumerate(order)]


def main():
    plan = build_plan()
    path = Path(C.MANIFEST_DIR) / 'plan.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'dataset_version': C.DATASET_VERSION, 'master_seed': C.MASTER_SEED, 'scenes': plan}, indent=1) + '\n')
    from collections import Counter
    print(path, Counter(s['tier'] for s in plan))


if __name__ == '__main__':
    main()
