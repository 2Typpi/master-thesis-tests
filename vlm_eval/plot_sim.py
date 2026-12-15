"""Plots for the replayed grasps (physical outcome in the simulation), one PNG per question, written to vlm_eval/results/plots_sim/.

    PY=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python
    $PY -m vlm_eval.plot_sim vlm_eval/results/scenes_v2__qwen2.5vl_3b__minimal__cluster__sim.jsonl
    $PY -m vlm_eval.plot_sim <a__sim.jsonl> [<b__sim.jsonl> [<c__sim.jsonl>]] [--labels A B C] [--out DIR] [--scenes-dir data/scenes_v2]

Takes the JSONLs written by ``replay_grasps`` (the counterpart of plot_scores, which takes the ones written by run_vlm; the numbers are the ones
``score_sim`` prints). One model per file, at most 3. Definitions (replay.py): correct cable = one of the row's ``valid_cable_indices``;
"removed" = it ended fully outside the box, "partly out" = at least one of its bodies did; collateral = another (not correct) cable ended fully
outside. Rows without ground truth (empty valid set) are excluded; a skipped row (point outside the box / no point) counts as "not removed".

  1_sim_outcomes.png        what happened to the correct cable (removed / partly out / not removed / not simulated), share per tier
  2_sim_rates.png           removal rate and collateral rate per tier, models side by side
  3_collateral.png          how many other cables left the box per run (0 / 1 / 2 / 3+), per tier
  4_image_vs_physical.png   image-space outcome of the point (hit / wrong cable / background) vs. what the grasp physically did
  5_by_prompt.png           removal rate per prompt P1-P4
  6_grasp_locations.png     every simulated grasp point in the image frame, coloured by the physical outcome
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

from . import config as C
from .plot_scores import (AXIS, GAP, GRID, INK, INK2, MODEL_COLOURS, SURFACE, Model, grouped_bars, hairlines, headline, model_label,
                          n_footnote, nice_max, pc, setup)
from .score_sim import load_sim_rows

PROMPTS = ('P1', 'P2', 'P3', 'P4')
PHYS = {  # (colour, legend text, label colour, hatch): good outcome = accent blue, the rest neutral
    'removed': ('#257de0', 'correct cable removed (fully outside the box)', '#ffffff', None),
    'partly': ('#9dc8f7', 'correct cable partly out', INK, None),
    'not_removed': ('#9a9a9a', 'correct cable stays in the box', INK, None),
    'skipped': ('#e4e4e4', 'not simulated (point outside the box / no point)', INK, '////'),
}
COLLATERAL = ['#e4e4e4', '#fbc9ae', '#f47230', '#a83f0c']  # 0 / 1 / 2 / 3+ other cables out: light -> dark orange, 0 stays neutral
COLLATERAL_TXT = ['none', '1 other cable', '2 other cables', '3 or more']


def phys(r: dict) -> str:
    if r['status'] != 'executed':
        return 'skipped'
    return 'removed' if r.get('valid_any_outside') else 'partly' if r.get('valid_any_partial') else 'not_removed'


class SimModel(Model):
    """One replay file. ``rows`` = all scorable rows, ``ex`` = the executed ones; ``group(recs, tier)`` as in plot_scores."""

    def __init__(self, path, label, colour, scenes_dir):
        all_rows = load_sim_rows(path)
        self.rows = [r for r in all_rows if r['valid_cable_indices']]
        self.n_no_gt = len(all_rows) - len(self.rows)
        self.ex = [r for r in self.rows if r['status'] == 'executed']
        self.label, self.colour = label or model_label(all_rows[0]), colour
        first = Path(scenes_dir) / all_rows[0]['scene_id']
        self.box = json.loads((first / 'gt.json').read_text())['box_inner_top_corners_norm1000']
        self.size = np.load(first / 'instance.npy', mmap_mode='r').shape


def rate(recs, pred):
    return pc(sum(bool(pred(r)) for r in recs), len(recs))


# ---- 1: outcome composition -----------------------------------------------------------------------------------------------------
def fig_outcomes(models, tiers, out):
    fig, axes = plt.subplots(len(models), 1, sharex=True, figsize=(9.5, 1.9 * len(models) + 1.9), squeeze=False)
    for ax, m in zip(axes[:, 0], models):
        for i, t in enumerate(tiers):
            g = m.group(m.rows, t)
            left = 0
            for key, (col, _, txt, hatch) in PHYS.items():
                v = rate(g, lambda r: phys(r) == key) if g else 0
                ax.barh(i, v, left=left, height=0.56, color=col, hatch=hatch, edgecolor=SURFACE, linewidth=GAP)
                if v >= 5:
                    ax.text(left + v / 2, i, f'{v:.0f}%', ha='center', va='center', fontsize=8, color=txt)
                left += v
        ax.set_yticks(range(len(tiers)), [f'{t}  (n={len(m.group(m.rows, t))})' for t in tiers])
        ax.set_ylim(len(tiers) - 0.4, -0.6)
        ax.axhline(len(tiers) - 1.5, color=AXIS, linewidth=0.8)
        ax.set_xlim(0, 100)
        ax.set_title(m.label)
        ax.tick_params(axis='y', length=0)
    axes[-1, 0].set_xlabel('share of rows [%]')
    fig.legend(handles=[Patch(facecolor=c, edgecolor=SURFACE if h is None else '#9a9a9a', hatch=h, label=l) for c, l, _, h in PHYS.values()],
               loc='lower center', ncol=2, bbox_to_anchor=(0.5, 0.0))
    headline(fig, 'Did the grasp pull the right cable out of the box?', 'Replayed prompts P1-P4 pooled, share of rows per tier; a skipped row counts as not removed')
    fig.tight_layout(rect=(0, 0.09, 1, 0.9))
    fig.savefig(out / '1_sim_outcomes.png')


# ---- 2: removal and collateral rates --------------------------------------------------------------------------------------------
def fig_rates(models, tiers, out):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 5.2))
    removed = lambda m, t: rate(m.group(m.rows, t), lambda r: r.get('valid_any_outside'))
    collateral = lambda m, t: rate(m.group(m.ex, t), lambda r: r['n_others_outside'] > 0)
    ymax = nice_max(max(np.nanmax([f(m, t) for t in tiers]) for m in models for f in (removed, collateral)))
    for ax, f, title in ((axes[0], removed, 'Removed: correct cable fully outside (all rows)'),
                         (axes[1], collateral, 'Collateral: another cable fully outside (executed rows)')):
        grouped_bars(ax, tiers, models, f, ymax)
        ax.set_title(title)
    axes[0].set_ylabel('share of rows [%]')
    axes[0].legend(loc='upper right')
    headline(fig, 'Success versus damage', 'Prompts P1-P4 pooled. The same grasp can remove the right cable and drag others out; the right panel is the price of a pull')
    fig.text(0.012, 0.012, n_footnote(models, tiers, 'rows').replace('rows per tier', 'rows per tier, left panel'),
             fontsize=7, color=INK2, ha='left', va='bottom', linespacing=1.4)
    fig.tight_layout(rect=(0, 0.12, 1, 0.88))
    fig.savefig(out / '2_sim_rates.png')


# ---- 3: collateral distribution -------------------------------------------------------------------------------------------------
def fig_collateral(models, tiers, out):
    panels = ['ALL'] + [t for t in tiers if t != 'ALL']
    fig, axes = plt.subplots(len(panels), 1, sharex=True, figsize=(10.5, 1.15 * len(panels) * len(models) / 2 + 2.6), squeeze=False)
    for ax, t in zip(axes[:, 0], panels):
        for j, m in enumerate(models):
            g = m.group(m.ex, t)
            counts = np.bincount([min(r['n_others_outside'], 3) for r in g], minlength=4) if g else np.zeros(4, int)
            left = 0
            for i, k in enumerate(counts):
                v = pc(k, len(g)) if g else 0
                ax.barh(j, v, left=left, height=0.62, color=COLLATERAL[i], edgecolor=SURFACE, linewidth=GAP)
                if v >= 8:
                    ax.text(left + v / 2, j, f'{v:.0f}%', ha='center', va='center', fontsize=8, color='#ffffff' if i >= 2 else INK)
                left += v
            mean = np.mean([r['n_others_outside'] for r in g]) if g else float('nan')
            ax.text(101.5, j, f'{mean:.2f}' if g else '-', ha='left', va='center', fontsize=9, fontweight='bold', color=INK)
        ax.set_yticks(range(len(models)), [m.label for m in models])
        ax.set_ylim(len(models) - 0.45, -0.55)
        ax.set_xlim(0, 100)
        ax.tick_params(axis='y', length=0)
        ax.set_title('all tiers' if t == 'ALL' else t, fontsize=9.5)
        ax.text(101.5, -0.95, 'mean per\nrun', ha='left', va='bottom', fontsize=7.5, color=INK2, linespacing=1.15) if t == 'ALL' else None
    axes[-1, 0].set_xlabel('share of executed rows [%]')
    fig.legend(handles=[Patch(facecolor=c, edgecolor=SURFACE if i else '#9a9a9a', label=l) for i, (c, l) in enumerate(zip(COLLATERAL, COLLATERAL_TXT))],
               loc='lower center', ncol=4, bbox_to_anchor=(0.45, 0.0))
    headline(fig, 'How many other cables does a grasp drag out of the box?', 'Executed rows, P1-P4 pooled, by number of other cables that ended fully outside. Darker = more collateral')
    fig.tight_layout(rect=(0, 0.06, 0.93, 0.92))
    fig.savefig(out / '3_collateral.png')


# ---- 4: image outcome vs physical outcome ---------------------------------------------------------------------------------------
IMG = [('hit', 'point on a valid cable'), ('wrong_cable', 'point on another cable'), ('background', 'point on background')]


def fig_image_vs_physical(models, out):
    keys = ('removed', 'partly', 'not_removed')
    fig, axes = plt.subplots(len(models), 1, sharex=True, figsize=(9.5, 1.9 * len(models) + 1.7), squeeze=False)
    for ax, m in zip(axes[:, 0], models):
        for i, (img, _) in enumerate(IMG):
            g = [r for r in m.ex if r['outcome_img'] == img]
            left = 0
            for key in keys:
                v = rate(g, lambda r: phys(r) == key) if g else 0
                col, _, txt, _ = PHYS[key]
                ax.barh(i, v, left=left, height=0.56, color=col, edgecolor=SURFACE, linewidth=GAP)
                if v >= 6:
                    ax.text(left + v / 2, i, f'{v:.0f}%', ha='center', va='center', fontsize=8, color=txt)
                left += v
        ax.set_yticks(range(len(IMG)), [f'{t}  (n={sum(r["outcome_img"] == k for r in m.ex)})' for k, t in IMG])
        ax.set_ylim(len(IMG) - 0.4, -0.6)
        ax.set_xlim(0, 100)
        ax.set_title(m.label)
        ax.tick_params(axis='y', length=0)
    axes[-1, 0].set_xlabel('share of executed rows [%]')
    fig.legend(handles=[Patch(facecolor=PHYS[k][0], label=PHYS[k][1]) for k in keys], loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    headline(fig, 'Does a good point also make a good grasp?', 'Executed rows by the image-space outcome of the point (score_hits) and what the pull did to a correct cable')
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    fig.savefig(out / '4_image_vs_physical.png')


# ---- 5: per prompt --------------------------------------------------------------------------------------------------------------
def fig_by_prompt(models, out):
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    pm = lambda m, p: rate([r for r in m.rows if r['prompt_id'] == p], lambda r: r.get('valid_any_outside'))
    x, k = np.arange(len(PROMPTS)), len(models)
    w = 0.78 / k
    ymax = nice_max(max(np.nanmax([pm(m, p) for p in PROMPTS]) for m in models))
    for i, m in enumerate(models):
        vals = [pm(m, p) for p in PROMPTS]
        xs = x + (i - (k - 1) / 2) * w
        ax.bar(xs, vals, width=w, color=m.colour, edgecolor=SURFACE, linewidth=GAP, label=m.label, zorder=3)
        for xx, v in zip(xs, vals):
            ax.text(xx, v + ymax * 0.012, f'{v:.0f}%', ha='center', va='bottom', fontsize=7.5, color=INK, zorder=4)
    ax.set_xticks(x, [f'{p}\n(n={sum(r["prompt_id"] == p for r in models[0].rows)})' for p in PROMPTS])
    ax.set_ylim(0, ymax)
    ax.set_xlim(-0.6, len(PROMPTS) - 0.4)
    ax.tick_params(axis='x', length=0)
    hairlines(ax)
    ax.set_ylabel('correct cable removed [%]')
    ax.legend(loc='upper right')
    headline(fig, 'Removal rate per prompt', 'Share of rows where a correct cable ended fully outside the box, all tiers pooled; skipped rows count as not removed')
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / '5_by_prompt.png')


# ---- 6: grasp locations ---------------------------------------------------------------------------------------------------------
def fig_locations(models, out):
    fig, axes = plt.subplots(1, len(models), figsize=(max(8.4, 4.6 * len(models)), 5.8), squeeze=False)
    for ax, m in zip(axes[0], models):
        xs, ys = zip(*m.box)
        h, w = m.size
        ax.add_patch(Rectangle((min(xs) * w / 1000, min(ys) * h / 1000), (max(xs) - min(xs)) * w / 1000, (max(ys) - min(ys)) * h / 1000,
                               fill=False, edgecolor=AXIS, linewidth=1.2, zorder=0))
        for key in ('not_removed', 'partly', 'removed'):  # successes on top
            pts = [r['pixel'] for r in m.ex if phys(r) == key]
            if pts:
                ax.scatter(*zip(*pts), s=26, color=PHYS[key][0], edgecolor=SURFACE if key != 'partly' else INK2, linewidth=0.7, alpha=0.9, zorder=3)
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_aspect('equal')
        ax.set_xticks(range(0, 961, 240))
        ax.set_yticks(range(0, 961, 240))
        ax.set_title(f'{m.label}\nn={len(m.ex)} simulated grasps', linespacing=1.3)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    short = {'removed': 'correct cable removed', 'partly': 'partly out', 'not_removed': 'stays in the box'}
    fig.legend(handles=[Patch(facecolor=PHYS[k][0], label=short[k]) for k in short], loc='lower center', ncol=3)
    headline(fig, 'Where do successful grasps land?', 'Simulated grasp points in pixels (grey outline = box), coloured by the fate of the correct cable')
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(out / '6_grasp_locations.png')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('results', nargs='+', help='<...>__sim.jsonl written by replay_grasps, one model each (max 3)')
    ap.add_argument('--labels', nargs='*', default=None, help='legend names, one per file (default: derived from the model name)')
    ap.add_argument('--out', default='vlm_eval/results/plots_sim', help='output directory')
    ap.add_argument('--scenes-dir', default=None, help='scene directory for the box outline (default: data/<dataset prefix of the file name>)')
    a = ap.parse_args()
    if len(a.results) > len(MODEL_COLOURS):
        ap.error(f'at most {len(MODEL_COLOURS)} results files (model colours are capped at 3 slots)')
    if a.labels and len(a.labels) != len(a.results):
        ap.error('--labels needs one name per results file')

    setup()
    models = []
    for i, p in enumerate(a.results):
        sdir = a.scenes_dir or str(Path(C.DATA_DIR).parent / Path(p).stem.split('__')[0])
        models.append(SimModel(p, (a.labels or [None] * len(a.results))[i], MODEL_COLOURS[i], sdir))
    tiers = sorted({r['tier'] for m in models for r in m.rows}) + ['ALL']
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_outcomes(models, tiers, out)
    fig_rates(models, tiers, out)
    fig_collateral(models, tiers, out)
    fig_image_vs_physical(models, out)
    fig_by_prompt(models, out)
    fig_locations(models, out)
    print(f'6 figures -> {out}/')


if __name__ == '__main__':
    main()
