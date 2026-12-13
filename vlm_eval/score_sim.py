"""Physical outcome of replayed VLM grasps: did a correct cable leave the box, and which other cables did?

    PY=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python
    $PY -m vlm_eval.score_sim vlm_eval/results/<model>__sim.jsonl [<more>__sim.jsonl ...] [--by-prompt] [--no-csv]

Input: the JSONL written by ``replay_grasps`` (one row per scene x prompt P1-P4). Definitions are in replay.py:
  * correct cable = a cable in the row's ``valid_cable_indices``; "removed" = it ended fully outside the box (>= 99% of its bodies);
  * "partly out" = at least one body of a correct cable ended outside;
  * collateral = another (not correct) cable ended fully outside the box ("others out") or at least partly ("others any out").
Rates are over ALL rows of the group (a skipped row, i.e. no point / outside the box / non-grasp, counts as "not removed"), and the
"executed" columns restate the rate among rows that were actually simulated. Rows without ground truth (empty valid set) are excluded.

Output: tables per tier (P1-P4 pooled, or per prompt with --by-prompt), a cross-tab of the image-space outcome against the physical one,
and a per-row CSV next to the input (<stem>__rows.csv).
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

from .scoring import by_tier, pct, table


def load_sim_rows(path) -> list[dict]:
    """Rows of a replay JSONL; the last row per (scene, prompt) wins (append-only file)."""
    import json

    last = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            last[(r['scene_id'], r['prompt_id'])] = r
    return list(last.values())


def summarise(rows: list[dict]) -> list:
    n = len(rows)
    ex = [r for r in rows if r['status'] == 'executed']
    removed = lambda r: bool(r.get('valid_any_outside'))
    part = lambda r: bool(r.get('valid_any_partial'))
    others = lambda r: r.get('n_others_outside', 0) > 0
    others_any = lambda r: r.get('n_others_any_out', 0) > 0
    mean_others = sum(r['n_others_outside'] for r in ex) / len(ex) if ex else float('nan')
    return [n, pct(len(ex), n), pct(sum(removed(r) for r in rows), n), pct(sum(removed(r) for r in ex), len(ex)),
            pct(sum(part(r) for r in rows), n), pct(sum(others(r) for r in ex), len(ex)), pct(sum(others_any(r) for r in ex), len(ex)),
            f'{mean_others:.2f}' if ex else '-']


HEADER = ['group', 'rows', 'executed', 'removed (all)', 'removed (exec)', 'partly out (all)', 'others out (exec)', 'others any out (exec)', 'others out / run']


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('results', nargs='+', help='<...>__sim.jsonl written by replay_grasps')
    ap.add_argument('--by-prompt', action='store_true', help='one table per prompt P1-P4 instead of pooling them')
    ap.add_argument('--no-csv', action='store_true')
    a = ap.parse_args()

    for path in a.results:
        rows = load_sim_rows(path)
        scorable = [r for r in rows if r['valid_cable_indices']]
        print(f'\n=== {path}')
        print(f'{len(rows)} rows, {len(rows) - len(scorable)} without ground truth (empty valid set) excluded')
        if not scorable:
            continue
        skips = Counter(r['status'] for r in scorable if r['status'] != 'executed')
        print('executed:', sum(r['status'] == 'executed' for r in scorable), '| skipped:', dict(sorted(skips.items())) or 'none')
        unreachable = sum(bool(r.get('grasp', {}).get('unreachable')) for r in scorable)
        no_force = sum(r.get('grasp', {}).get('grip_force_reached') is False for r in scorable)
        print(f'among executed: {unreachable} with an unreached IK pose (arm could not get there), {no_force} where the grip force target was not reached')

        groups = [('', scorable)] if not a.by_prompt else [(p, [r for r in scorable if r['prompt_id'] == p]) for p in sorted({r['prompt_id'] for r in scorable})]
        for label, grp in groups:
            tiers = by_tier([(r['tier'], r) for r in grp])
            print(table(HEADER, [[t, *summarise(g)] for t, g in tiers.items()], f'prompt {label}' if label else 'P1-P4 pooled'))

        ex = [r for r in scorable if r['status'] == 'executed']
        cross = Counter((r['outcome_img'], 'removed' if r['valid_any_outside'] else 'partly out' if r['valid_any_partial'] else 'not removed') for r in ex)
        outcomes = sorted({k[0] for k in cross})
        cols = ['removed', 'partly out', 'not removed']
        print(table(['image outcome \\ physical', *cols, 'n'], [[o, *[cross[(o, c)] for c in cols], sum(cross[(o, c)] for c in cols)] for o in outcomes],
                    'executed rows: image-space outcome (score_hits) vs. what happened to a correct cable'))

        if not a.no_csv:
            out = Path(path).with_name(Path(path).stem + '__rows.csv')
            fields = ['scene_id', 'prompt_id', 'tier', 'status', 'outcome_img', 'cable_under_pixel', 'valid_cable_indices', 'valid_any_outside',
                      'valid_any_partial', 'valid_frac_outside_max', 'n_others_outside', 'others_outside', 'n_others_any_out', 'others_partial',
                      'others_displaced']
            with open(out, 'w', newline='') as f:
                wr = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
                wr.writeheader()
                wr.writerows(rows)
            print(f'per-row results -> {out}')


if __name__ == '__main__':
    main()
