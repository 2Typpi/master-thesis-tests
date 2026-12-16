"""Compare the yaw modes of the replay (truth / fixed / sam) on the same VLM points: what is the yaw stage worth?

    PY=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python
    R=vlm_eval/results/scenes_v2__qwen2.5vl_3b__minimal__cluster
    $PY -m vlm_eval.compare_yaw_modes $R__sim.jsonl $R__sim_yaw-fixed.jsonl $R__sim_yaw-sam.jsonl

Input: one ``replay_grasps`` JSONL per mode (the mode is read from the rows' ``yaw_mode``; older files without it count as ``truth``).
Outcome fields as in ``score_sim`` (``valid_any_outside`` = a correct cable ended fully outside the box; ``n_others_outside`` = other cables
fully outside; ``others_displaced`` = other cables moved more than 1 cm). Tables:
  1. every mode on all its rows, per tier (skips count as "not removed")
  2. the SAME rows for every mode (executed in all files): outcomes, plus per mode vs truth how many rows flipped (counts, not just rates)
  3. split by ``yaw_source`` and by the image-space outcome of the VLM point
  4. yaw error against the truth tangent, and removal rate by yaw-error bin (does the task depend on yaw at all?)
"""
import argparse
from collections import Counter, defaultdict

import numpy as np

from .score_sim import load_sim_rows
from .scoring import by_tier, pct, table

MODES = ('truth', 'fixed', 'sam')
ERR_BINS = ((0, 10), (10, 30), (30, 60), (60, 91))


def removed(r) -> bool:
    return bool(r.get('valid_any_outside'))


def mode_of(rows: list[dict]) -> str:
    modes = {r.get('yaw_mode', 'truth') for r in rows}
    if len(modes) != 1:
        raise SystemExit(f'a file must contain exactly one yaw mode, found {sorted(modes)}')
    return modes.pop()


def outcome_cols(rows: list[dict]) -> list:
    """rows, executed, removed (all rows), removed (executed), others out / run, others displaced / run, rows with others out."""
    ex = [r for r in rows if r['status'] == 'executed']
    n_ex = len(ex)
    f = lambda k: f'{sum(r[k] for r in ex) / n_ex:.2f}' if n_ex else '-'
    return [len(rows), n_ex, pct(sum(removed(r) for r in rows), len(rows)), pct(sum(removed(r) for r in ex), n_ex), f('n_others_outside'),
            f"{sum(len(r['others_displaced']) for r in ex) / n_ex:.2f}" if n_ex else '-',
            pct(sum(r['n_others_outside'] > 0 for r in ex), n_ex)]


HEAD = ['rows', 'executed', 'removed (all)', 'removed (exec)', 'others out / run', 'displaced / run', 'any other out (exec)']


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('results', nargs='+', help='replay JSONL, one per yaw mode (truth, fixed, sam)')
    a = ap.parse_args()

    data: dict[str, dict] = {}
    for path in a.results:
        rows = [r for r in load_sim_rows(path) if r['valid_cable_indices']]
        data[mode_of(rows)] = {(r['scene_id'], r['prompt_id']): r for r in rows}
    modes = [m for m in MODES if m in data]
    print('modes:', ', '.join(f'{m} ({len(data[m])} rows)' for m in modes))
    for m in modes:
        skips = Counter(r['status'] for r in data[m].values() if r['status'] != 'executed')
        print(f'  {m}: skipped {dict(sorted(skips.items())) or "none"}')

    print('\n### 1. each mode on its own rows, per tier')
    for m in modes:
        tiers = by_tier([(r['tier'], r) for r in data[m].values()])
        print(table(['tier', *HEAD], [[t, *outcome_cols(g)] for t, g in tiers.items()], f'mode {m}') + '\n')

    common = sorted(set.intersection(*(({k for k, r in d.items() if r['status'] == 'executed'}) for d in data.values())))
    print(f'### 2. the same {len(common)} rows for every mode (executed in all files)')
    print(table(['mode', *HEAD], [[m, *outcome_cols([data[m][k] for k in common])] for m in modes]))
    if 'truth' in data and len(modes) > 1 and common:
        print('\nrows where the outcome differs from truth (removed = a correct cable left the box):')
        for m in modes:
            if m == 'truth':
                continue
            t_only = sum(removed(data['truth'][k]) and not removed(data[m][k]) for k in common)
            m_only = sum(removed(data[m][k]) and not removed(data['truth'][k]) for k in common)
            same = len(common) - t_only - m_only
            print(f'  {m:6s} vs truth: same {same}, removed only with truth {t_only}, removed only with {m} {m_only}')
    print()

    print('### 3. by yaw source and by image outcome of the VLM point (executed rows of each mode)')
    for key in ('yaw_source', 'outcome_img'):
        rows3 = []
        for m in modes:
            g = defaultdict(list)
            for r in data[m].values():
                if r['status'] == 'executed':
                    g[r.get(key, 'truth' if key == 'yaw_source' else '?')].append(r)
            rows3 += [[f'{m} / {k}', *outcome_cols(v)[1:]] for k, v in sorted(g.items())]
        print(table([key, *HEAD[1:]], rows3, f'by {key}') + '\n')

    print('### 4. yaw error against the truth tangent (degrees, 0..90), and does the outcome depend on it?')
    rows4 = []
    for m in modes:
        g = defaultdict(list)
        for r in data[m].values():
            if r['status'] == 'executed':
                g[r.get('yaw_source', 'truth')].append(r['yaw_err_vs_truth_deg'] if 'yaw_err_vs_truth_deg' in r else 0.0)
        for k, e in sorted(g.items()):
            e = np.asarray(e)
            rows4.append([f'{m} / {k}', len(e), f'{np.median(e):.1f}', f'{e.mean():.1f}', f'{np.percentile(e, 90):.1f}'])
    print(table(['mode / source', 'n', 'median', 'mean', 'p90'], rows4) + '\n')
    if 'truth' in data:
        for m in modes:
            if m == 'truth':
                continue
            ks = [k for k, r in data[m].items() if r['status'] == 'executed' and data['truth'].get(k, {}).get('status') == 'executed']
            rows5 = []
            for lo, hi in ERR_BINS:
                sel = [k for k in ks if lo <= data[m][k].get('yaw_err_vs_truth_deg', 0.0) < hi]
                rows5.append([f'{lo}-{min(hi, 90)} deg', len(sel), pct(sum(removed(data[m][k]) for k in sel), len(sel)),
                              pct(sum(removed(data['truth'][k]) for k in sel), len(sel))])
            print(table(['yaw error of ' + m, 'rows', f'removed ({m})', 'removed (truth, same rows)'], rows5,
                        f'{m}: removal rate by yaw error (if the two columns do not differ, the task does not depend on yaw)') + '\n')
    print('Rates are over the rows named in each table; small groups (n < 30) are counts, not evidence. "removed" = a correct cable fully outside the box.')


if __name__ == '__main__':
    main()
