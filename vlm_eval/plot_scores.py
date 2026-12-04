"""Plots for the scoring results (hit test P1-P4 and controls P5/P6), one PNG per question, written to vlm_eval/results/plots/.

    PY=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python
    $PY -m vlm_eval.plot_scores vlm_eval/results/scenes_v1__microsoft_Florence-2-base.jsonl vlm_eval/results/scenes_v1__qwen2.5vl_3b__minimal.jsonl
    $PY -m vlm_eval.plot_scores <a.jsonl> <b.jsonl> [<c.jsonl>] [--labels A B C] [--out DIR] [--tol-px 8]     # run from the repo root

Takes the same results JSONLs as score_hits / score_controls and scores them itself (no CSV needed). One model per file, at most 3
(model colours are fixed slots 1-3 of the data-viz palette, which stays distinguishable for any pair of three; more would need facets).

  1_hit_outcomes.png        where the point landed (hit / wrong cable / background / no point), share per tier, one panel per model
  2_hit_rates.png           hit rate and near rate per tier, models side by side
  3_distance_bands.png      every row sorted into distance bands (on the cable / next to it / close / far / no point), per tier
  4_pred_locations.png      every predicted point in the image frame, coloured by outcome (spots clustering / systematic bias)
  5_offset_vectors.png      miss vector (point minus nearest valid-cable pixel): a systematic shift shows up as an off-centre cloud
  6_controls_confusion.png  P5/P6 expected vs predicted status
  7_controls_accuracy.png   P5+P6 accuracy per tier
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Patch, Rectangle

from . import score_controls, score_hits
from .scoring import Scenes, load_rows

# ---- tokens (dataviz reference palette, light mode) -------------------------------------------------------------------------
SURFACE, INK, INK2, GRID, AXIS = '#ffffff', '#191919', '#666666', '#e7e7e7', '#c2c2c2'
MODEL_COLOURS = ['#257de0', '#f47230', '#00b894']  # categorical slots 1-3 (validated all-pairs, light)
OUTCOME = {  # hit = accent, wrong cable = slot 2, the two "nothing found" outcomes stay neutral
    'hit': ('#257de0', 'hit (on a valid cable)', '#ffffff', None),
    'wrong_cable': ('#f47230', 'wrong cable', '#ffffff', None),
    'background': ('#9a9a9a', 'background (no cable)', INK, None),
    'no_point': ('#e4e4e4', 'no point returned (miss)', INK, '////'),
}
SEQ = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#257de0', '#1b64be', '#1757ac']  # sequential blue, light -> dark
GAP = 1.4  # surface-coloured edge between touching fills, about the 2 px spacer


def setup():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Inter', 'Segoe UI', 'Helvetica', 'Arial', 'DejaVu Sans'],
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'savefig.dpi': 150,
        'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': AXIS,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
        'axes.titlelocation': 'left', 'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.frameon': False,
        'legend.fontsize': 8.5, 'lines.solid_capstyle': 'round', 'lines.solid_joinstyle': 'round', 'grid.color': GRID, 'grid.linewidth': 0.8,
    })


def hairlines(ax, axis='y'):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def headline(fig, title, sub):
    fig.text(0.012, 0.985, title, ha='left', va='top', fontsize=12.5, fontweight='bold', color=INK)
    fig.text(0.012, 0.985 - 0.045 * 6 / fig.get_figheight(), sub, ha='left', va='top', fontsize=8.5, color=INK2)


def model_label(row: dict) -> str:
    name = row['model'].split('/')[-1]
    if row.get('backend') == 'openai':
        name += ' (minimal prompt)' if row.get('prompt_style') == 'minimal' else ' (wrapped prompt)'
    return name


def pc(k, n):
    return 100 * k / n if n else float('nan')


class Model:
    """One results file, scored. ``tiers[t]`` / ``ctl[t]`` hold the records of tier t, 'ALL' = everything."""

    def __init__(self, path, label, colour, scenes, tol_px):
        rows, _ = load_rows(path)
        self.label, self.colour = label or model_label(rows[0]), colour
        hits = [score_hits.score_row(r, scenes, tol_px) for r in rows if r['prompt_id'] in score_hits.HIT_PROMPTS]
        self.hits = [r for r in hits if r['outcome'] != 'no_gt']
        self.ctl = [score_controls.score_row(r, scenes) for r in rows if r['expected_status'] in score_controls.CONTROL_STATUSES]
        self.box = scenes.gt(rows[0])['box_inner_top_corners_norm1000']
        self.size = scenes.instance(rows[0]).shape

    @staticmethod
    def group(recs, tier):
        return recs if tier == 'ALL' else [r for r in recs if r['tier'] == tier]


def n_footnote(models, tiers, attr):
    lines = [f'   {m.label}: ' + ' / '.join(str(len(m.group(getattr(m, attr), t))) for t in tiers) for m in models]
    return 'rows per tier (' + ' / '.join(tiers) + '):\n' + '\n'.join(lines)


# ---- 1: outcome composition ---------------------------------------------------------------------------------------------------
def fig_outcomes(models, tiers, out):
    fig, axes = plt.subplots(len(models), 1, sharex=True, figsize=(9.5, 1.9 * len(models) + 1.7), squeeze=False)
    for ax, m in zip(axes[:, 0], models):
        for i, t in enumerate(tiers):
            g = m.group(m.hits, t)
            left = 0
            for key, (col, _, txt, hatch) in OUTCOME.items():
                v = pc(sum(r['outcome'] == key for r in g), len(g)) if g else 0
                ax.barh(i, v, left=left, height=0.56, color=col, hatch=hatch, edgecolor=SURFACE, linewidth=GAP)
                if v >= 7:
                    ax.text(left + v / 2, i, f'{v:.0f}%', ha='center', va='center', fontsize=8, color=txt)
                left += v
        ax.set_yticks(range(len(tiers)), [f'{t}  (n={len(m.group(m.hits, t))})' for t in tiers])
        ax.set_ylim(len(tiers) - 0.4, -0.6)
        ax.axhline(len(tiers) - 1.5, color=AXIS, linewidth=0.8)
        ax.set_xlim(0, 100)
        ax.set_title(m.label)
        ax.tick_params(axis='y', length=0)
    axes[-1, 0].set_xlabel('share of rows [%]')
    fig.legend(handles=[Patch(facecolor=c, edgecolor=SURFACE if h is None else '#9a9a9a', hatch=h, label=l) for c, l, _, h in OUTCOME.values()],
               loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0))
    headline(fig, 'Where did the predicted point land?', 'Prompts P1-P4 pooled, share of rows per tier; a refusal counts as a miss')
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(out / '1_hit_outcomes.png')


# ---- grouped bars (2, 7) ------------------------------------------------------------------------------------------------------
def grouped_bars(ax, tiers, models, value, ymax):
    x, k = np.arange(len(tiers)), len(models)
    w = 0.78 / k
    for i, m in enumerate(models):
        vals = [value(m, t) for t in tiers]
        xs = x + (i - (k - 1) / 2) * w
        ax.bar(xs, [0 if np.isnan(v) else v for v in vals], width=w, color=m.colour, edgecolor=SURFACE, linewidth=GAP, label=m.label, zorder=3)
        for xx, v in zip(xs, vals):
            if not np.isnan(v):
                ax.text(xx, v + ymax * 0.012, f'{v:.0f}%', ha='center', va='bottom', fontsize=7.5, color=INK, zorder=4)
    ax.set_xticks(x, tiers)
    ax.set_ylim(0, ymax)
    ax.set_xlim(-0.6, len(tiers) - 0.4)
    ax.tick_params(axis='x', length=0)
    hairlines(ax)


def nice_max(v, step=10):
    return max(step, step * np.ceil(v * 1.12 / step))


def fig_hit_rates(models, tiers, out, tol):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 5.2))
    rate = lambda key: (lambda m, t: pc(sum(bool(r[key]) for r in m.group(m.hits, t)), len(m.group(m.hits, t))))
    ymax = nice_max(max(np.nanmax([rate('near')(m, t) for t in tiers]) for m in models))
    for ax, key, title in ((axes[0], 'hit', 'Hit: point is on a valid cable'), (axes[1], 'near', f'Near: within {tol:g} px of a valid cable (or a hit)')):
        grouped_bars(ax, tiers, models, rate(key), ymax)
        ax.set_title(title)
    axes[0].set_ylabel('share of rows [%]')
    axes[0].legend(loc='upper right')
    headline(fig, 'How often is the point good?', 'Prompts P1-P4 pooled; refusals count as a miss')
    fig.text(0.012, 0.012, n_footnote(models, tiers, 'hits'), fontsize=7, color=INK2, ha='left', va='bottom', linespacing=1.4)
    fig.tight_layout(rect=(0, 0.12, 1, 0.88))
    fig.savefig(out / '2_hit_rates.png')


# ---- 3: distance bands ---------------------------------------------------------------------------------------------------------
CABLE_W = 15  # cable width in px (gt.json width_px is about 14.8 everywhere)
BANDS = [  # (upper edge in px, colour, legend text): ordinal blue ramp, darker = closer = better
    (0, '#0e3d7e', 'on the cable (hit)'),
    (CABLE_W, '#1b64be', f'next to it: up to 1 cable width away (<= {CABLE_W} px)'),
    (3 * CABLE_W, '#338ced', f'close: 1-3 cable widths away (<= {3 * CABLE_W} px)'),
    (np.inf, '#84b9f3', f'far: more than 3 cable widths away (> {3 * CABLE_W} px)'),
]
NO_POINT = ('#e4e4e4', 'no point returned')


def band_of(r) -> int:
    if r['outcome'] == 'no_point':
        return len(BANDS)
    d = r['dist_px']
    return 0 if r['outcome'] == 'hit' else next(i for i, (hi, _, _) in enumerate(BANDS) if i > 0 and d <= hi)


def fig_distance_bands(models, tiers, out):
    panels = ['ALL'] + [t for t in tiers if t != 'ALL']
    fig, axes = plt.subplots(len(panels), 1, sharex=True, figsize=(10.5, 1.15 * len(panels) * len(models) / 2 + 2.6), squeeze=False)
    colours = [c for _, c, _ in BANDS] + [NO_POINT[0]]
    for ax, t in zip(axes[:, 0], panels):
        for j, m in enumerate(models):
            g = m.group(m.hits, t)
            counts = np.bincount([band_of(r) for r in g], minlength=len(colours)) if g else np.zeros(len(colours), int)
            left = 0
            for i, k in enumerate(counts):
                v = pc(k, len(g)) if g else 0
                ax.barh(j, v, left=left, height=0.62, color=colours[i], hatch='////' if i == len(BANDS) else None,
                        edgecolor=SURFACE, linewidth=GAP)
                if v >= 8:
                    ax.text(left + v / 2, j, f'{v:.0f}%', ha='center', va='center', fontsize=8, color='#ffffff' if i < 3 else INK)
                left += v
            good = pc(counts[0] + counts[1], len(g)) if g else float('nan')
            ax.text(101.5, j, f'{good:.0f}%' if g else '-', ha='left', va='center', fontsize=9, fontweight='bold', color=INK)
        ax.set_yticks(range(len(models)), [m.label for m in models])
        ax.set_ylim(len(models) - 0.45, -0.55)
        ax.set_xlim(0, 100)
        ax.tick_params(axis='y', length=0)
        ax.set_title('all tiers' if t == 'ALL' else t, fontsize=9.5)
        ax.text(101.5, -0.95, 'on / next to\ncable', ha='left', va='bottom', fontsize=7.5, color=INK2, linespacing=1.15) if t == 'ALL' else None
    axes[-1, 0].set_xlabel('share of rows [%]')
    fig.legend(handles=[Patch(facecolor=c, label=l) for _, c, l in BANDS] + [Patch(facecolor=NO_POINT[0], edgecolor='#9a9a9a', hatch='////', label=NO_POINT[1])],
               loc='lower center', ncol=2, bbox_to_anchor=(0.45, 0.0))
    headline(fig, 'How close is the point to the right cable?',
             'Every P1-P4 row sorted by distance to the nearest valid cable. Darker and further left = better; the bold number is hit + next to the cable')
    fig.text(0.012, 0.115, n_footnote(models, panels, 'hits').replace('\n   ', '   ').replace(':\n', ': '), fontsize=6.8, color=INK2, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.17, 0.93, 0.92))
    fig.savefig(out / '3_distance_bands.png')


# ---- 4: predicted locations ----------------------------------------------------------------------------------------------------
def box_outline(ax, m):
    xs, ys = zip(*m.box)
    h, w = m.size
    ax.add_patch(Rectangle((min(xs) * w / 1000, min(ys) * h / 1000), (max(xs) - min(xs)) * w / 1000, (max(ys) - min(ys)) * h / 1000,
                           fill=False, edgecolor=AXIS, linewidth=1.2, zorder=0))


def fig_locations(models, out):
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 5.6), squeeze=False)
    for ax, m in zip(axes[0], models):
        box_outline(ax, m)
        for key in ('background', 'wrong_cable', 'hit'):  # hits on top
            pts = [(r['x_px'], r['y_px']) for r in m.hits if r['outcome'] == key]
            if pts:
                ax.scatter(*zip(*pts), s=26, color=OUTCOME[key][0], edgecolor=SURFACE, linewidth=0.7, alpha=0.9, zorder=3)
        ax.set_xlim(0, m.size[1])
        ax.set_ylim(m.size[0], 0)
        ax.set_aspect('equal')
        ax.set_xticks(range(0, 961, 240))
        ax.set_yticks(range(0, 961, 240))
        ax.set_title(f'{m.label}\nn={sum(r["outcome"] != "no_point" for r in m.hits)} points', linespacing=1.3)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor=OUTCOME[k][0], label=OUTCOME[k][1]) for k in ('hit', 'wrong_cable', 'background')], loc='lower center', ncol=3)
    headline(fig, 'Where in the image do the models point?', 'Every predicted P1-P4 point in image pixels, grey outline = box; clusters outside the cables hint at a coordinate shift')
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(out / '4_pred_locations.png')


# ---- 5: offset vectors ---------------------------------------------------------------------------------------------------------
def fig_offsets(models, out, tol):
    off = {m.label: np.array([(r['x_px'] - r['nearest_x_px'], r['y_px'] - r['nearest_y_px']) for r in m.hits
                              if r['outcome'] in ('wrong_cable', 'background')]).reshape(-1, 2) for m in models}
    lim = nice_max(max((np.abs(v).max() for v in off.values() if len(v)), default=50), 50)
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 5.6), squeeze=False)
    for ax, m in zip(axes[0], models):
        v = off[m.label]
        for rad in (tol, 15, 50, 100):
            ax.add_patch(Circle((0, 0), rad, fill=False, edgecolor=GRID if rad > 15 else AXIS, linewidth=0.8, zorder=0))
        ax.axhline(0, color=AXIS, linewidth=0.8, zorder=0)
        ax.axvline(0, color=AXIS, linewidth=0.8, zorder=0)
        if len(v):
            ax.scatter(v[:, 0], v[:, 1], s=22, color=m.colour, edgecolor=SURFACE, linewidth=0.6, alpha=0.75, zorder=3)
            mx, my = v.mean(axis=0)
            ax.scatter([mx], [my], s=70, color=SURFACE, edgecolor=INK, linewidth=1.6, zorder=5)
            ax.annotate(f'mean ({round(mx):+d}, {round(my):+d}) px', (mx, my), xytext=(10, -14 if my < 0 else 14), textcoords='offset points', fontsize=8, color=INK,
                        zorder=6, bbox={'boxstyle': 'round,pad=0.25', 'facecolor': SURFACE, 'edgecolor': 'none', 'alpha': 0.9})
        ax.set_xlim(-lim, lim)
        ax.set_ylim(lim, -lim)  # image y points down
        ax.set_aspect('equal')
        ax.set_title(f'{m.label}\nn={len(v)} misses', linespacing=1.3)
        ax.set_xlabel('dx: point is right of the cable [px]')
        ax.set_ylabel('dy: point is below the cable [px]')
    headline(fig, 'In which direction do the misses go?', f'Point minus nearest valid-cable pixel for every miss; rings at {tol:g}, 15, 50, 100 px. An off-centre cloud means a systematic shift')
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / '5_offset_vectors.png')


# ---- 6, 7: controls --------------------------------------------------------------------------------------------------------------
EXPECTED = [('non_grasp_query', 'P5 off-topic\nexpects non_grasp_query'), ('object_not_found', 'P6 green cube\nexpects object_not_found')]


def fig_confusion(models, out):
    cols = [s for s in score_controls.SEEN_ORDER if s != 'error' or any(r['predicted'] == 'error' for m in models for r in m.ctl)]
    fig, axes = plt.subplots(1, len(models), sharey=True, figsize=(3.9 * len(models) + 1.6, 3.8), squeeze=False)
    for ax, m in zip(axes[0], models):
        for i, (exp, _) in enumerate(EXPECTED):
            g = [r for r in m.ctl if r['expected'] == exp]
            for j, c in enumerate(cols):
                k = sum(r['predicted'] == c for r in g)
                share = k / len(g) if g else 0
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=SEQ[round(share * (len(SEQ) - 1))] if k else '#f4f4f4', edgecolor=SURFACE, linewidth=2.5))
                ax.text(j + .5, i + .5, f'{k}', ha='center', va='center', fontsize=11, fontweight='bold', color='#ffffff' if share > .45 else INK)
                if c == exp:  # the correct answer
                    ax.add_patch(Rectangle((j + .04, i + .04), .92, .92, fill=False, edgecolor=INK, linewidth=1.6))
        ax.set_xlim(0, len(cols))
        ax.set_ylim(len(EXPECTED), 0)
        ax.set_xticks(np.arange(len(cols)) + .5, [c.replace('_', '_\n', 1) for c in cols])
        ax.set_yticks(np.arange(len(EXPECTED)) + .5, [e[1] for e in EXPECTED])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(m.label)
        ax.set_xlabel('predicted status')
    headline(fig, 'Do the models refuse correctly?', 'Number of control rows per expected status (rows) and predicted status (columns); outlined cell = correct, shade = share of the row')
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(out / '6_controls_confusion.png')


def fig_control_accuracy(models, tiers, out):
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    grouped_bars(ax, tiers, models, lambda m, t: pc(sum(r['correct'] for r in m.group(m.ctl, t)), len(m.group(m.ctl, t))), 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel('correct [%]')
    ax.legend(loc='upper left', ncol=len(models), bbox_to_anchor=(0, 1.02))
    headline(fig, 'Control accuracy per tier', 'P5 (off-topic) and P6 (absent object) pooled: 50% means one of the two controls is always answered wrongly')
    fig.text(0.012, 0.012, n_footnote(models, tiers, 'ctl'), fontsize=7, color=INK2, ha='left', va='bottom', linespacing=1.4)
    fig.tight_layout(rect=(0, 0.14, 1, 0.84))
    fig.savefig(out / '7_controls_accuracy.png')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('results', nargs='+', help='results JSONL file(s), one model each (max 3)')
    ap.add_argument('--labels', nargs='*', default=None, help='legend names, one per results file (default: derived from the model name)')
    ap.add_argument('--out', default='vlm_eval/results/plots', help='output directory')
    ap.add_argument('--tol-px', type=float, default=8.0, help='"near" threshold in pixels, as in score_hits')
    a = ap.parse_args()
    if len(a.results) > len(MODEL_COLOURS):
        ap.error(f'at most {len(MODEL_COLOURS)} results files (model colours are capped at 3 slots)')
    if a.labels and len(a.labels) != len(a.results):
        ap.error('--labels needs one name per results file')

    setup()
    scenes = Scenes()
    models = [Model(p, (a.labels or [None] * len(a.results))[i], MODEL_COLOURS[i], scenes, a.tol_px) for i, p in enumerate(a.results)]
    tiers = sorted({r['tier'] for m in models for r in m.hits}) + ['ALL']
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_outcomes(models, tiers, out)
    fig_hit_rates(models, tiers, out, a.tol_px)
    fig_distance_bands(models, tiers, out)
    fig_locations(models, out)
    fig_offsets(models, out, a.tol_px)
    fig_confusion(models, out)
    fig_control_accuracy(models, tiers, out)
    print(f'7 figures -> {out}/')


if __name__ == '__main__':
    main()
