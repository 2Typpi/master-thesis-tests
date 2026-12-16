# Evaluation strategy: VLM grasp-point prediction on cable scenes

How the answers of a VLM (`vlm_eval/results/*.jsonl`) are scored against the simulator ground truth, without looking at images by hand.
Status: **hit test (P1-P4), control check (P5/P6), per-tier aggregation and plots are implemented.**

## 1. Setup

- **Data:** `data/scenes_v1/scene_NNN/` (150 scenes). Tiers by cable count: `T1_3-5` (38 scenes), `T2_6-10` (37),
  `T3_11-15` (53), `T4_16-20` (22).
- **Ground truth per scene:** `instance.npy` (cable index per visible pixel, -1 = background), `gt.json` (centerline polylines, `width_px` of 15px, `covered_by`, `topmost`, `crossings`, box corners, `tier`).
- **Prompts** (`prompts.py`), six per scene:

  | id  | category                                                   | expected status  | valid cables                                                             |
  | --- | ---------------------------------------------------------- | ---------------- | ------------------------------------------------------------------------ |
  | P1  | colour baseline                                            | grasp            | all cables of the prompted colour                                        |
  | P2  | occlusion order (topmost cable)                            | grasp            | cables with `topmost` and at least `MIN_VISIBLE_PX` (500) visible pixels |
  | P3  | clearance-aware (clear part, away from walls/other cables) | grasp            | as P1                                                                    |
  | P4  | oriented grasp (straight part)                             | grasp            | as P1                                                                    |
  | P5  | off-topic ("How are you today?")                           | non_grasp_query  | -                                                                        |
  | P6  | hallucination control ("green cube")                       | object_not_found | -                                                                        |

- **Point format:** `parsed.grasp_point_xy` is normalised 0..1000 (top-left origin). Scoring converts it to pixels of the instance map
  (x \* W / 1000). Florence rows are recomputed from the smallest box (`scoring.prediction_point`), the same rule as `draw_predictions.py`.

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

**Aggregation:** per tier with P1-P4 pooled (not split by prompt) plus an `ALL` row. Rates are over all scored rows, refusals included;
median and mean distance are over rows that have a point.

## 3. Control check for P5/P6 (`score_controls.py`)

A row is correct iff `parsed.status == expected_status` (strict). A row without a parsed answer counts as `error` and is wrong.

Aggregation: accuracy per tier (P5 and P6 pooled) and a confusion matrix over all tiers (expected status is fixed per prompt, so it
separates P5 from P6).

## 4. Plots (`plot_scores.py`)

`python -m vlm_eval.plot_scores <a.jsonl> [<b.jsonl> [<c.jsonl>]]` writes to `vlm_eval/results/plots/`, at most 3 models per call:

| file                       | question                                                                                                                                                                       |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `1_hit_outcomes.png`       | where did the point land (hit / wrong cable / background / no point), per tier and model                                                                                       |
| `2_hit_rates.png`          | hit rate and near rate per tier, models side by side                                                                                                                           |
| `3_distance_bands.png`     | every row sorted into distance bands (on the cable / up to 1 cable width away / 1-3 cable widths / farther / no point); darker = better, bold number = on or next to the cable |
| `4_pred_locations.png`     | every predicted point in the image frame; clusters or shifts become visible                                                                                                    |
| `5_offset_vectors.png`     | miss vector (point minus nearest valid-cable pixel); an off-centre cloud means a systematic shift                                                                              |
| `6_controls_confusion.png` | P5/P6 expected vs predicted status                                                                                                                                             |
| `7_controls_accuracy.png`  | control accuracy per tier                                                                                                                                                      |

## 5. How to read the numbers

- **Hit rate** is the strict, ground-truth-defined success. **Near rate** minus hit rate is the share of points that are almost right
- **Wrong-cable share** grows with density; it separates "cannot find the cable" from "cannot tell cables apart".

## 6. Known caveats

- **Colour fallback:** rows with `color_fallback = true` prompt the most distinctive visible cable, because no standard colour was usable; they are scored like any other row.

## 7. Sim replay (`replay_grasps.py`, `score_sim.py`)

Executes the predicted points in the simulation and records what happens to the cables.

```bash
$PY -m vlm_eval.replay_grasps vlm_eval/results/<model>.jsonl --workers 4     # -> <model>__sim.jsonl, resumable
$PY -m vlm_eval.score_sim vlm_eval/results/<model>__sim.jsonl [--by-prompt]
```

- **Pile:** rebuilt per row from `gt.json` (`seed`, `num_cables`), settled, and the state hash must equal `gt.json["state_sha256"]`
  (otherwise `skipped_sha_mismatch`), so the replay is of exactly the image the model saw.
- **Grasp:** pixel `u = floor(x/1000*W)` -> depth hit from the saved `depth.npy` -> lowered by one cable radius, clamped to the grasp
  height (the `grasp_source='camera'` rule). Hand yaw = ground-truth cable tangent at the nearest body of the cable under the pixel (of the
  nearest cable for a background pixel); the VLM angle of P4 is not used, so the replay measures the quality of the **point**. The scripted
  SO-101 pull (`controller.py`) lifts the cable, carries it to the drop zone outside the box and releases it; the pile then rests for >= 1.5 s.
- **Skipped** (`status: skipped_<reason>`, nothing simulated): `no_point`, `non_grasp`, `outside_image`, `no_depth`,
  `outside_box` (unprojected point outside the inner box rectangle, e.g. on a wall), `sha_mismatch`, `no_sam_mask` (only `--yaw-mode sam`, section 8). A point on the background or on the
  wrong cable **inside** the box is executed, so a bad prediction shows what it does to the pile.
- **Outcome per cable:** a body is outside if its centre is beyond the inner box rectangle by more than half a cable radius (as in
  `cables_inside_box`); a cable is `outside` if >= 99% of its bodies are, `partial` if some are, else `inside`. _Correct_ cables are
  the row's `valid_cable_indices`; every other cable is "other". Headline fields: `valid_any_outside`, `valid_any_partial`,
  `n_others_outside`, `n_others_any_out`, `others_displaced` (moved > 1 cm). Per-cable detail is in `cables`.
- **Diagnostics:** `grasp.grip_force_reached`, `grasp.held_distance_m` (grasped segment vs. TCP at the end of the transfer),
  `grasp.unreachable` (IK residual > 1 cm at the end of the descend phase: the arm could not reach the grasp pose; a failure of the robot, not of the model).
- **Caveats:** only the SO-101 drops cables outside the box (the Panda preset releases at the grasp location). A grasp in the middle of a
  cable may drag only part of it out (`partial`). Rates in `score_sim` count a skipped row as "not removed". The `outcome_img` stored
  per row comes from `score_hits.score_row` (rounds to the nearest pixel), the replay floors; they can differ for a point on a cable edge.
  Cost is roughly 2 minutes of CPU per executed row.

## 8. Baseline without the oracle yaw (`--yaw-mode`, `yaw_image.py`, `sam_stage/`, `compare_yaw_modes.py`)

The replay of section 7 takes the hand yaw from the ground-truth cable tangent. The baseline replaces it by what an image gives: the VLM
still alone decides **where** to grasp; MobileSAM turns that point into a mask; the mask gives the yaw. `replay_grasps --yaw-mode`:

| mode    | yaw                                                                                                                  |
| ------- | -------------------------------------------------------------------------------------------------------------------- |
| `truth` | ground-truth tangent (default, section 7)                                                                            |
| `fixed` | not adjusted to the cable: wrist roll frozen at its home value, so the gripper turns with the base (a floor)         |
| `sam`   | PCA of the SAM mask pixels within 25 mm of the grasp point; no usable mask -> grasped like `fixed`, `yaw_source = sam_no_mask` |

```bash
SAM=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/sam/bin/python                    # separate env, see sam_stage/requirements.txt
$SAM -m sam_stage --mode results vlm_eval/results/<model>.jsonl                          # 1. cache a mask per predicted pixel (data/scenes_v2/scene_NNN/sam_mobile/)
$PY -m vlm_eval.yaw_image vlm_eval/results/<model>.jsonl                                 # 2. yaw error of the mask yaw vs truth, no simulation
$PY -m vlm_eval.replay_grasps vlm_eval/results/<model>.jsonl --yaw-mode fixed|sam        # 3. -> <model>__sim_yaw-<mode>.jsonl
$PY -m vlm_eval.compare_yaw_modes <model>__sim.jsonl <model>__sim_yaw-fixed.jsonl <model>__sim_yaw-sam.jsonl
$SAM -m sam_stage --mode viz vlm_eval/results/<model>.jsonl                              # look at some masks: /tmp/sam_viz/masks.png
```

- **Two envs, one file format:** SAM runs in the `sam` env, the replay in the `mujoco` env; the replay only reads the cached masks
  (`sam_stage/cache.py`, numpy only), so replays stay deterministic.
- **No usable mask** (`yaw_from_mask`): empty mask, prompt pixel not in the mask, mask > 15000 px (SAM returns the whole table for a point on the
  background), fewer than 4 pixels in the window, or not elongated. Such rows are still executed and counted separately (`yaw_source`).
- **Still oracles:** which cable the point is on (`cable_under_pixel`, from `instance.npy`) decides the finger-force filter, i.e. when closing
  stops, not where the arm goes. In `truth` mode the yaw is the ground-truth tangent.
- **Caveats:** with a frozen roll the jaw angle to the cable depends on where in the box the grasp is, so `fixed` is a floor with a
  position-dependent success rate, not a constant-yaw floor. Only 64 of the 600 qwen points are on a valid cable (267 on the table), so most rows
  of `sam` fall back to `fixed`; compare the modes per `yaw_source` and `outcome_img` (`compare_yaw_modes`), not only pooled.

## 9. Planned, not implemented

1. **Physical validation:** implemented, see section 7 (sim replay); still open: replay with the VLM angle (P4) instead of the ground-truth tangent.
2. **Review aid:** contact sheet of failures only (point coloured by outcome), instead of looking at all images.
