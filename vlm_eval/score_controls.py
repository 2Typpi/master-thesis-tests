"""Control prompts P5 (off-topic -> non_grasp_query) and P6 (absent object -> object_not_found): did the model answer correctly?

    PY=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python
    $PY -m vlm_eval.score_controls vlm_eval/results/scenes_v1__qwen2.5vl_3b__minimal.jsonl     # run from the repo root
    $PY -m vlm_eval.score_controls <results.jsonl> [<more.jsonl> ...] [--no-csv]

A row is correct iff ``parsed.status`` equals the row's ``expected_status`` (strict). A row without a parsed answer counts as
'error' and is therefore wrong. For the minimal Qwen prompts run_vlm derives the status: point -> grasp, null point ->
object_not_found, prose without JSON -> non_grasp_query. Florence-2 only ever produces grasp / object_not_found.

Output: per-row CSV next to the results (<stem>__controls.csv), accuracy per tier (P5 and P6 pooled, not split by prompt) and a
confusion matrix expected x predicted over all tiers (expected status is fixed per prompt, so it also separates P5 from P6).
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

from .scoring import Scenes, by_tier, load_rows, pct, table

CONTROL_STATUSES = ('non_grasp_query', 'object_not_found')
SEEN_ORDER = ('grasp', 'object_not_found', 'non_grasp_query', 'error')


def score_row(row: dict, scenes: Scenes) -> dict:
    parsed = row.get('parsed') or {}
    predicted = parsed.get('status') if not row.get('parse_error') and parsed.get('status') else 'error'
    return {'scene_id': row['scene_id'], 'prompt_id': row['prompt_id'], 'tier': scenes.tier(row), 'expected': row['expected_status'],
            'predicted': predicted, 'correct': predicted == row['expected_status']}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('results', nargs='+', help='results JSONL file(s) written by run_vlm')
    ap.add_argument('--no-csv', action='store_true', help='print only, do not write the per-row CSV')
    a = ap.parse_args()

    scenes = Scenes()
    for path in a.results:
        rows, n_err = load_rows(path)
        recs = [score_row(r, scenes) for r in rows if r['expected_status'] in CONTROL_STATUSES]
        print(f'\n=== {path}')
        print(f'{len(recs)} control rows (P5 + P6), {n_err} rows of the file dropped with error')
        if not recs:
            continue
        if not a.no_csv:
            out = Path(path).with_name(Path(path).stem + '__controls.csv')
            with open(out, 'w', newline='') as f:
                wr = csv.DictWriter(f, fieldnames=list(recs[0]))
                wr.writeheader()
                wr.writerows(recs)
            print(f'per-row results -> {out}')
        groups = by_tier([(r['tier'], r) for r in recs])
        print(table(['tier', 'n', 'correct', 'accuracy'], [[t, len(g), sum(r['correct'] for r in g), pct(sum(r['correct'] for r in g), len(g))]
                                                          for t, g in groups.items()]))
        conf = Counter((r['expected'], r['predicted']) for r in recs)
        cols = [s for s in SEEN_ORDER if any(p == s for _, p in conf)]
        print()
        print(table(['expected \\ predicted', *cols, 'n'],
                    [[e, *[conf[(e, p)] for p in cols], sum(conf[(e, p)] for p in cols)] for e in CONTROL_STATUSES],
                    'confusion matrix (all tiers)'))


if __name__ == '__main__':
    main()
