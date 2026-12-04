# Evaluation strategy: VLM grasp-point prediction on cable scenes

How the answers of a VLM (`vlm_eval/results/*.jsonl`) are scored against the simulator ground truth, without looking at images by hand.
Status: **hit test (P1-P4), control check (P5/P6), per-tier aggregation and plots are implemented.** Clearance, straightness/angle and
physical grasp validation are planned (see the end).

## 1. Setup

- **Data:** `data/scenes_v1/scene_NNN/` (150 scenes, 960x960 top-down RGB). Tiers by cable count: `T1_3-5` (38 scenes), `T2_6-10` (37),
  `T3_11-15` (53), `T4_16-20` (22).
- **Ground truth per scene:** `instance.npy` (cable index per visible pixel, -1 = background), `gt.json` (centerline polylines, `width_px` of
  about 15 px, `covered_by`, `topmost`, `crossings`, box corners, `tier`).
- **Prompts** (`prompts.py`), six per scene:

  | id | category | expected status | valid cables |
  |---|---|---|---|
  | P1 | colour baseline | grasp | all cables of the prompted colour |
  | P2 | occlusion order (topmost cable) | grasp | cables with `topmost` and at least `MIN_VISIBLE_PX` (500) visible pixels |
  | P3 | clearance-aware (clear part, away from walls/other cables) | grasp | as P1 |
  | P4 | oriented grasp (straight part) | grasp | as P1 |
  | P5 | off-topic ("How are you today?") | non_grasp_query | - |
  | P6 | hallucination control ("green cube") | object_not_found | - |

  `valid_cable_indices` is stored in each result row (built by `make_prompt_table.rows_for_scene`), so scoring needs only the row and
  the scene folder.
- **Models so far:** Florence-2-base (boxes, point = centre of the smallest box), Qwen2.5-VL-3B with the wrapped JSON prompt and with the
  minimal `point_2d` prompt (`run_vlm.py`).
- **Point format:** `parsed.grasp_point_xy` is normalised 0..1000 (top-left origin). Scoring converts it to pixels of the instance map
  (x * W / 1000). Florence rows are recomputed from the smallest box (`scoring.prediction_point`), the same rule as `draw_predictions.py`.

## 2. Hit test for P1-P4 (`score_hits.py`)

For every row, using ground truth only:

1. Convert the point to a pixel; look up `instance[y, x]`.
2. **Outcome:**
   - `hit`: the pixel belongs to a valid cable (strict).
   - `wrong_cable`: the pixel belongs to another cable.
   - `background`: the pixel belongs to no cable.
   - `no_point`: the model returned no point (refusal / "not found"). Counts as a miss.
3. **`dist_px`:** Euclidean distance to the nearest visible pixel of a valid cable (0 for a hit). The nearest pixel is stored as well
   (`nearest_x_px`, `nearest_y_px`) for the offset plot.
4. **`near`:** `dist_px <= --tol-px` (default 8 px, about half a cable width), or a hit. Tolerates edge pixels and small localisation errors.

Rows **without ground truth** are excluded and counted separately: empty valid set (e.g. P2 with no topmost cable) or a valid cable
with no visible pixel. The instance map holds visible pixels only, so a point on an occluding cable is a miss by construction.

**Aggregation:** per tier with P1-P4 pooled (not split by prompt) plus an `ALL` row. Rates are over all scored rows, refusals included;
median and mean distance are over rows that have a point.

Output: table on stdout and a per-row CSV `<stem>__hits.csv` next to the results.

## 3. Control check for P5/P6 (`score_controls.py`)

A row is correct iff `parsed.status == expected_status` (strict). A row without a parsed answer counts as `error` and is wrong. For the
minimal Qwen prompt the status is derived by `run_vlm`: point -> grasp, null point -> object_not_found, prose without JSON ->
non_grasp_query. Florence-2 can only produce grasp / object_not_found, so P5 is structurally unanswerable for it.

Aggregation: accuracy per tier (P5 and P6 pooled) and a confusion matrix over all tiers (expected status is fixed per prompt, so it
separates P5 from P6). Output: stdout and `<stem>__controls.csv`.

## 4. Plots (`plot_scores.py`)

`python -m vlm_eval.plot_scores <a.jsonl> [<b.jsonl> [<c.jsonl>]]` writes to `vlm_eval/results/plots/`, at most 3 models per call:

| file | question |
|---|---|
| `1_hit_outcomes.png` | where did the point land (hit / wrong cable / background / no point), per tier and model |
| `2_hit_rates.png` | hit rate and near rate per tier, models side by side |
| `3_distance_bands.png` | every row sorted into distance bands (on the cable / up to 1 cable width away / 1-3 cable widths / farther / no point); darker = better, bold number = on or next to the cable |
| `4_pred_locations.png` | every predicted point in the image frame; clusters or shifts become visible |
| `5_offset_vectors.png` | miss vector (point minus nearest valid-cable pixel); an off-centre cloud means a systematic shift |
| `6_controls_confusion.png` | P5/P6 expected vs predicted status |
| `7_controls_accuracy.png` | control accuracy per tier |

## 5. How to read the numbers

- **Hit rate** is the strict, ground-truth-defined success. **Near rate** minus hit rate is the share of points that are almost right;
  a large gap with small distances points to a coordinate or rounding problem, not to a recognition problem.
- **Wrong-cable share** grows with density; it separates "cannot find the cable" from "cannot tell cables apart".
- **Compare against a baseline** before calling a model good: random points on the box floor, and random points on cable pixels, give the
  chance level per tier (not implemented yet).
- Small samples: a model run on only a few scenes (Qwen minimal: 5 scenes, n = 3-8 per tier) cannot be compared per tier. Run all 150 scenes
  before drawing conclusions.

## 6. Known caveats

- **Coordinate frame of Qwen:** the minimal prompt asks for pixel coordinates and `run_vlm` assumes 960x960. If the server resizes the
  image before the model sees it, all points are scaled. Qwen's predicted points cluster at similar x values and many misses are a few
  pixels away from the cable, so this is worth checking (compare `4_pred_locations` / `5_offset_vectors` on a full run).
- **P2 ground truth:** the valid set is empty for some scenes (e.g. scene_003, scene_004); those rows are excluded, not failed. Check why the
  topmost cable is missing there.
- **Strictness of `hit`:** one pixel on the mask. The `near` threshold is a free parameter; report the value used.
- **Colour fallback:** rows with `color_fallback = true` prompt the most distinctive visible cable, because no standard colour was usable;
  they are scored like any other row.

## 7. Planned, not implemented

1. **Clearance (P3):** hit plus distance to the box walls, to all `crossings` and to other cables of at least 2 x `width_px` (about 30 px).
2. **Straightness and angle (P4):** local curvature of the GT polyline around the point (e.g. +-2 cm arc length) below a threshold; angle
   error of `cable_tangent_deg` against the GT tangent, modulo 180 degrees. Not possible for Florence-2 (no angle).
3. **Random baselines** and **per-prompt** breakdowns (currently pooled per tier on purpose).
4. **Physical validation:** execute the grasp in the simulation (Panda + cable) and record whether the cable is held. Strongest metric,
   expensive; use on a subset after the cheap metrics have filtered the models.
5. **Review aid:** contact sheet of failures only (point coloured by outcome), instead of looking at all images.
