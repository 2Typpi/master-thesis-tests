<!--
Thesis Outline Specification
Topic: Sim-to-Real Grasp Planning for DLO using VLMs
Target length: ~40-60 pages
Language: English
Notation rule: Bracketed [TODO: ...] items are mandatory user inputs. Do not invent citations, hardware specs, model versions, or experimental numbers.
-->

# Introduction

- **File:** `chapters/01_introduction/index.tex`
- **Label:** `chap:introduction`
- **Target length:** 1 short paragraph (~0.3 page) + `\input` lines
- **Requirements:** Introduce the chapter briefly (motivation, research questions, contributions, and thesis structure) and end with `\input` lines for all child sections in outline order.

## Motivation and Problem Statement

- **File:** `chapters/01_introduction/01_motivation.tex`
- **Label:** `sec:intro_motivation`
- **Target length:** 1.5-2 pages
- **Requirements:**
  - Explain why robotic grasping of DLOs (cables, ropes, wires, tubes) matters in industrial and domestic automation e.g. wire harness assembly or cable routing even at home for sorting.
  - Highlight core technical challenges: high/infinite-dimensional configuration space, nonlinear deformation, self-occlusion, and poor depth quality on thin/reflective materials.
  - Motivate combining **physics simulation / sim-to-real transfer** (scalable data, safe exploration) with **VLMs** (semantic reasoning, zero-/few-shot generalization, language-conditioned grasping).
  - End with a crisp one-sentence problem statement defining the thesis scope.
- **Desired figures:**
  - `fig:teaser` — Concept illustration showing a simulation scene, a VLM-grounded grasp proposal, and the corresponding real-world DLO grasp.
- **Sources:** [TODO: add 3-5 introductory survey/application BibTeX keys]

## Research Questions and Objectives

- **File:** `chapters/01_introduction/02_research_questions.tex`
- **Label:** `sec:intro_rqs`
- **Target length:** 1 page
- **Requirements:**
  - [TODO: Revisit all requirements]
  - Define 3-4 falsifiable research questions:
    - **RQ1 (Grasp synthesis / grounding):** How accurately can a VLM predict task-appropriate grasp locations on DLOs using [TODO: zero-shot prompting / few-shot prompting / fine-tuned adapters]?
    - **RQ2 (Sim-to-real transfer):** Which sim-to-real design choices (domain randomization, visual prompting, real-world calibration) minimize the grasp success drop between simulation and reality?
    - **RQ3 (Generalization and robustness):** How well does the pipeline generalize across unseen DLO properties (color, thickness, stiffness), backgrounds, lighting, and natural-language instructions?
    - **RQ4 (Efficiency / failure modes):** What are the dominant failure modes and inference-time bottlenecks relative to non-VLM baselines?
  - State explicit **Scope and Non-Goals** (e.g., [TODO: single-arm vs. bimanual; static pre-grasp pick vs. full manipulation/routing; rigid gripper vs. soft gripper]).

## Contributions

- **File:** `chapters/01_introduction/03_contributions.tex`
- **Label:** `sec:intro_contributions`
- **Target length:** 0.5-1 page
- **Requirements:**
  - Numbered list of 3-4 concrete, verifiable contributions only (no inflated claims).
  - Template items to finalize after experiments:
    1. A reproducible simulation pipeline and domain-randomized synthetic dataset for DLO grasping in [TODO: simulator name].
    2. A VLM-based grasp prediction and 3D lifting pipeline enabling [TODO: language-conditioned / zero-shot / fine-tuned] DLO grasping.
    3. Systematic sim-to-real evaluation and ablation study on [TODO: N] physical DLOs comparing against [TODO: baseline names].
    4. [TODO: Open-source code, dataset, or prompt suite, if applicable.]

## Thesis Structure

- **File:** `chapters/01_introduction/04_thesis_structure.tex`
- **Label:** `sec:intro_structure`
- **Target length:** 0.5 page
- **Requirements:** Concise chapter-by-chapter roadmap referencing `\ref{chap:fundamentals}` through `\ref{chap:conclusion}`.

---

# Fundamentals and Theoretical Background

- **File:** `chapters/02_fundamentals/index.tex`
- **Label:** `chap:fundamentals`
- **Target length:** 1 short paragraph + `\input` lines
- **Requirements:** Briefly explain how this chapter introduces the mathematical, physical, and ML foundations required to understand the methodology and experiments. End with `\input` lines for all child sections. Do not discuss related thesis-level comparisons here (save those for Chapter 3).

## Deformable Linear Objects and Grasping

- **File:** `chapters/02_fundamentals/01_dlo_modeling.tex`
- **Label:** `sec:fund_dlo`
- **Target length:** 2-3 pages
- **Requirements:**
  - Define DLOs formally (one dimension significantly larger than cross-section; dominant bending, twisting, minimal elongation).
  - Cover common geometric/physical representations: discrete mass-spring chains, Position-Based Dynamics (PBD/XPBD), finite-element / Cosserat rod models, and perceptual representations (keypoints, splines, skeletons, point clouds). Emphasize the representation used in this thesis: [TODO: specify your representation].
  - Briefly outline DLO grasp taxonomy (pinch, wrap/caging, endpoint vs. midpoint vs. task-specific grasp points) and relevant stability constraints (slip, curvature, self-collision).
- **Desired figures:**
  - `fig:dlo_representations` — Schematic comparing rod/chain discretization against spline/keypoint visual representation.
- **Sources:** [TODO: add textbook/survey BibTeX keys for Cosserat rods, XPBD, and robotic grasping]

## Physics Simulation for Deformable Objects

- **File:** `chapters/02_fundamentals/02_physics_simulation.tex`
- **Label:** `sec:fund_sim`
- **Target length:** 1.5-2 pages
- **Requirements:**
  - Core mechanics of simulating DLOs: solver type (implicit vs. explicit, XPBD vs. FEM/MuJoCo composite), bending/stretch stiffness, damping, friction, and self-collision handling.
  - Trade-offs between simulation fidelity, numerical stability, and wall-clock throughput for large-scale data generation.
  - Brief coverage of simulator architecture specific to [TODO: your simulator, e.g., Isaac Sim / MuJoCo / PyBullet / SOFA] (only describe mechanisms actually used in this thesis).
- **Sources:** [TODO: cite your chosen simulator paper/documentation]

## Sim-to-Real Transfer

- **File:** `chapters/02_fundamentals/03_sim_to_real_transfer.tex`
- **Label:** `sec:fund_sim2real`
- **Target length:** 2-3 pages
- **Requirements:**
  - Define the **reality gap** decomposed into: (a) visual/perceptual gap (textures, lighting, lens distortion, depth sensor noise), (b) physics/dynamics gap (friction, stiffness, contact compliance, mass distribution), and (c) sensing/actuation gap (latency, calibration errors, backlash).
  - Explain transfer paradigms: Domain Randomization (DR — visual and dynamics), Domain Adaptation (DA), System Identification / Real-to-Sim calibration, and Real-to-Sim-to-Real loops.
  - Highlight which paradigms this thesis adopts and why: [TODO: specify].
- **Desired figures:**
  - `fig:reality_gap` — Taxonomy diagram separating visual, physical, and actuation/sensor components of the reality gap.
- **Sources:** [TODO: cite foundational domain randomization and sim-to-real survey papers]

## Vision-Language Models for Robotics

- **File:** `chapters/02_fundamentals/04_vision_language_models.tex`
- **Label:** `sec:fund_vlms`
- **Target length:** 2-3 pages
- **Requirements:**
  - Standard VLM building blocks: visual encoder, cross-modal projector/connector, and autoregressive LLM backbone.
  - Key capabilities relevant to manipulation: open-vocabulary object recognition, spatial/referential grounding, affordance/keypoint prediction, and visual prompting (e.g., grids, markers, overlays).
  - Contrast adaptation regimes: zero-shot prompting, in-context/few-shot learning, parameter-efficient fine-tuning (LoRA/QLoRA/adapters), and full fine-tuning. Briefly clarify the distinction between VLMs and end-to-end Vision-Language-Action (VLA) models so terminology stays precise throughout the thesis.
  - Known failure modes: spatial precision loss, coordinate hallucination, depth ambiguity from monocular RGB, and sensitivity to prompt wording.
- **Desired figures:**
  - `fig:vlm_architecture` — High-level block diagram of a VLM showing image + prompt tokenization to structured output.
- **Sources:** [TODO: cite your base VLM paper(s) and LoRA/visual-prompting references if used]

## Camera Geometry and Grasping Metrics

- **File:** `chapters/02_fundamentals/05_grasping_metrics.tex`
- **Label:** `sec:fund_metrics`
- **Target length:** 1.5-2 pages
- **Requirements:**
  - Pinhole camera model, intrinsic/extrinsic matrices, hand-eye calibration, and 2D-pixel-to-3D-point unprojection using aligned depth (include exact equations).
  - Formal mathematical definitions of evaluation metrics used later: Grasp Success Rate (GSR), Sim-to-Real Gap ($\Delta_{\text{gap}} = \text{GSR}_{\text{sim}} - \text{GSR}_{\text{real}}$), normalized keypoint/localization error, Wilson score / confidence intervals for binary trial outcomes, and inference latency.
- **Key claims:** Every metric used in Chapter 6 must be formally defined here first.

---

# Related Work

- **File:** `chapters/03_related_work/index.tex`
- **Label:** `chap:related_work`
- **Target length:** 1 short paragraph + `\input` lines
- **Requirements:** Frame the three intersecting research threads (DLO grasping, sim-to-real for deformables, VLMs in manipulation) and explain how they converge on the research gap. End with `\input` lines for all child sections.

## Classical and Learning-Based DLO Grasping

- **File:** `chapters/03_related_work/01_dlo_grasping.tex`
- **Label:** `sec:rw_dlo_grasping`
- **Target length:** 2-3 pages
- **Requirements:**
  - Review analytical/geometric perception and grasping methods (ridge detection, spline/curve fitting, graph/segmentation networks).
  - Review learning-based methods (supervised keypoint/affordance detectors, reinforcement learning, imitation learning).
  - Synthesize shared limitations: heavy reliance on curated training data, narrow DLO visual appearance assumptions, and lack of semantic/language-conditioned task flexibility.
- **Sources:** [TODO: add verified DLO perception, tracking, and grasping BibTeX keys]

## Sim-to-Real Transfer for Deformable Objects

- **File:** `chapters/03_related_work/02_sim_to_real_deformables.tex`
- **Label:** `sec:rw_sim2real`
- **Target length:** 2-3 pages
- **Requirements:**
  - Review visual and physics domain randomization applied to ropes, cables, garments, or soft tissues.
  - Review differentiable simulation, parameter identification, and real-to-sim-to-real pipelines.
  - Note where existing sim-to-real methods struggle with zero-shot visual generalization or realistic sensor noise on thin DLOs.
- **Sources:** [TODO: add verified sim-to-real deformable manipulation BibTeX keys]

## Vision-Language Models in Robotic Manipulation

- **File:** `chapters/03_related_work/03_vlms_manipulation.tex`
- **Label:** `sec:rw_vlms`
- **Target length:** 2-3 pages
- **Requirements:**
  - Review VLMs used for semantic task planning, affordance/keypoint grounding, visual-mark prompting, and grasp-pose generation.
  - Review any existing foundation-model or VLM/VLA works specifically addressing cables, ropes, cloth, or deformable manipulation.
  - Contrast zero-shot generalist VLMs against fine-tuned/embodied VLMs regarding accuracy, latency, and real-world robustness.
- **Sources:** [TODO: add verified VLM manipulation / grounding / VLA BibTeX keys]

## Research Gap and Positioning

- **File:** `chapters/03_related_work/04_research_gap.tex`
- **Label:** `sec:rw_gap`
- **Target length:** 1-1.5 pages
- **Requirements:**
  - Summarize what remains unsolved at the intersection of the three threads.
  - Include a compact structured comparison table (`tab:rw_comparison`) comparing 6-10 key prior works against **This Thesis** across columns: _Method / Year_, _DLO Type_, _Sim-to-Real Strategy_, _VLM Role_, _Language-Conditioned_, _Real-World Eval_.
  - Only include papers verified in your BibTeX file—never invent entries.

---

# Methodology

- **File:** `chapters/04_methodology/index.tex`
- **Label:** `chap:methodology`
- **Target length:** 1 short paragraph + `\input` lines
- **Requirements:** Provide a high-level overview of the complete approach and map each pipeline stage to its child section. End with `\input` lines for all child sections.

## System Overview and Architecture

- **File:** `chapters/04_methodology/01_system_overview.tex`
- **Label:** `sec:method_overview`
- **Target length:** 1.5-2 pages
- **Requirements:**
  - Present the end-to-end pipeline from inputs (RGB-D observation, camera calibration, natural-language instruction) to outputs (6-DoF grasp pose / gripper execution command).
  - Define mathematical notation and coordinate frames (world/robot base, camera optical frame, image plane, end-effector/TCP).
  - State explicit system assumptions (e.g., workspace bounds, tabletop contact, static scene during inference, single-arm vs. bimanual).
- **Desired figures:**
  - `fig:system_architecture` — End-to-end pipeline diagram showing Observation -> VLM Grasp Prediction -> 3D Lifting & Filtering -> Motion Execution, plus offline Sim/DR branch.

## Simulation Environment and Synthetic Data Generation

- **File:** `chapters/04_methodology/02_simulation_and_data.tex`
- **Label:** `sec:method_sim_data`
- **Target length:** 2.5-3.5 pages
- **Requirements:**
  - Describe the DLO physics modeling configuration in [TODO: simulator] (node count, segment length, radius, mass, bending/twist/stretch stiffness, damping, friction, self-collision).
  - Detail scene generation: tabletop/background assets, clutter/distractors, camera pose sampling, lighting rigs, and DLO configuration sampling (straight, curved, knotted, coiled, overlapping).
  - Document exact **Domain Randomization** distributions (refer to Appendix `\ref{sec:app_dr_params}` for full table).
  - Explain automated ground-truth grasp label generation (how valid grasp points, local tangents, and grasp success labels are computed—and any filtering rules) plus train/val/test split sizes and anti-leakage rules.
- **Desired figures:**
  - `fig:sim_samples` — Grid of rendered simulation scenes illustrating visual and geometric randomization alongside ground-truth grasp annotations.

## VLM-Based Grasp Prediction Module

- **File:** `chapters/04_methodology/03_vlm_grasp_prediction.tex`
- **Label:** `sec:method_vlm`
- **Target length:** 3-4 pages
- **Requirements:**
  - Specify the VLM backbone(s) [TODO: exact model name, version/checkpoint, parameter count, open-weight vs. API].
  - Describe visual input formatting (resolution, RGB vs. annotated overlay, visual prompting scheme such as coordinate grids, segmentation masks, or Set-of-Mark keypoints) and text prompt structure (reference Appendix `\ref{sec:app_prompts}` for verbatim prompts).
  - Define the structured output schema (JSON/coordinates/normalized pixels/orientation/confidence/reasoning trace) and deterministic parsing/retry rules.
  - Specify the adaptation method used: [TODO: zero-shot / few-shot / LoRA fine-tuning on synthetic data — if fine-tuning, include loss function, trainable layers, data formatting, and training procedure; if prompt-only, explain iterative prompt design on the validation split only].
- **Desired figures:**
  - `fig:vlm_prompting` — Side-by-side visual showing raw RGB input, visually prompted input, and parsed VLM prediction overlay.

## 3D Grasp Pose Lifting and Execution

- **File:** `chapters/04_methodology/04_grasp_lifting_and_execution.tex`
- **Label:** `sec:method_lifting`
- **Target length:** 2-3 pages
- **Requirements:**
  - Detail mapping from 2D predicted grasp coordinates to 3D robot-base coordinates using depth sampling (windowing/median filtering to mitigate missing/noisy depth on thin DLOs), table-plane projection fallback, and hand-eye extrinsics.
  - Explain grasp orientation computation: local DLO tangent estimation (PCA / Sobel / mask skeleton / VLM-predicted angle), top-down vs. angled approach, and perpendicular jaw alignment.
  - Cover feasibility checks (workspace bounds, collision checking, inverse kinematics / reachability) and the grasp execution state machine (pre-grasp -> descend -> close -> lift -> hold check).
- **Desired figures:**
  - `fig:pose_lifting` — Geometric diagram illustrating pixel back-projection, local tangent vector estimation, and perpendicular gripper frame assignment.

## Sim-to-Real Transfer Strategy

- **File:** `chapters/04_methodology/05_sim_to_real_strategy.tex`
- **Label:** `sec:method_sim2real`
- **Target length:** 1.5-2 pages
- **Requirements:**
  - Explicitly distinguish what is **identical** between simulation and reality (prompt template, VLM weights, 3D lifting math, gripper controller logic) vs. what is **bridged/adapted** (visual randomization, camera noise simulation, physical stiffness/friction ranges, depth hole filling).
  - Document any safety guards, low-confidence abstention, or real-world preprocessing (e.g., cropping, color normalization, depth inpainting) and justify why each does not introduce unfair sim/real leakage.

---

# Experimental Setup

- **File:** `chapters/05_experimental_setup/index.tex`
- **Label:** `chap:experiments`
- **Target length:** 1 short paragraph + `\input` lines
- **Requirements:** Briefly explain how this chapter specifies the simulation testbed, physical hardware, baselines, ablations, and protocol necessary to reproduce Chapter 6 results. End with `\input` lines for all child sections.

## Simulation Setup

- **File:** `chapters/05_experimental_setup/01_simulation_setup.tex`
- **Label:** `sec:exp_sim`
- **Target length:** 1.5 pages
- **Requirements:**
  - Simulator software version, physics timestep/substeps, solver iterations, and compute hardware (GPU, CPU, RAM).
  - Test DLO asset suite (held-out unseen shapes/materials vs. in-distribution training set), camera parameters, and scene difficulty tiers (e.g., isolated, curved/looped, cluttered/multi-DLO).

## Real-World Hardware Setup

- **File:** `chapters/05_experimental_setup/02_hardware_setup.tex`
- **Label:** `sec:exp_hardware`
- **Target length:** 2 pages
- **Requirements:**
  - Exact hardware specifications table (`tab:hardware_specs`): robot arm, gripper & finger pads, RGB-D camera (resolution, framerate, min depth range), compute workstation, and software stack (e.g., ROS 2 version, MoveIt/controller).
  - Hand-eye calibration procedure and measured reprojection/residual error.
  - Physical DLO test suite table (`tab:real_dlos`): ID, material/type (e.g., braided rope, USB cable, silicone tube, power cord), length, diameter, color/reflectivity, qualitative stiffness, and ID/OOD designation.
  - Workspace lighting conditions, background surfaces, and distractor objects.
- **Desired figures:**
  - `fig:real_workspace` — Annotated photo of the real robotic setup showing camera mount, gripper, tabletop, and physical DLO test set.

## Baselines and Ablation Design

- **File:** `chapters/05_experimental_setup/03_baselines_and_ablations.tex`
- **Label:** `sec:exp_baselines`
- **Target length:** 1.5-2 pages
- **Requirements:**
  - Define every baseline clearly and ensure fair input/execution parity: [TODO: e.g., B1 geometric/heuristic grasp baseline, B2 non-VLM learned detector, B3 off-the-shelf zero-shot VLM without your visual prompt/fine-tuning].
  - List planned ablations mapping directly to design choices:
    - A1: Domain randomization off vs. visual-only vs. visual + physics DR.
    - A2: Visual prompting scheme / input representation variants.
    - A3: [TODO: Fine-tuning data scale / LoRA vs. zero-shot / alternative VLM backbone.]
    - A4: 3D orientation / depth-filtering component removed vs. full pipeline.

## Evaluation Protocol and Metrics

- **File:** `chapters/05_experimental_setup/04_evaluation_protocol.tex`
- **Label:** `sec:exp_protocol`
- **Target length:** 1.5 pages
- **Requirements:**
  - Exact binary grasp success criterion (e.g., lift height threshold, hold duration without slip, target-part/instruction correctness for language-conditioned tasks).
  - Trial count per object/condition, randomization of initial DLO placement, reset procedure, and blinding/automation rules.
  - Test scenario split: In-Distribution (ID), Out-of-Distribution (OOD) appearance/lighting, OOD clutter/distractors, and task-specific language instructions.
  - Statistical reporting plan (mean + 95% confidence intervals, e.g., Wilson intervals for proportions, significance test used for paired/unpaired comparisons).
  - Pre-defined **failure taxonomy**: (1) VLM grounding / wrong-target error, (2) depth / 3D lifting error, (3) orientation / tangent error, (4) IK / collision / planning failure, (5) grasp slip / physical deformation failure, (6) output parsing / timeout error.

---

# Results and Evaluation

- **File:** `chapters/06_results/index.tex`
- **Label:** `chap:results`
- **Target length:** 1 short paragraph + `\input` lines
- **Requirements:** Present a neutral signpost of the empirical results order (simulation, real-world, ablations, qualitative/failures, runtime). Do not over-interpret results here—reserve deeper synthesis for Chapter 7. End with `\input` lines for all child sections.

## Simulation Results

- **File:** `chapters/06_results/01_simulation_results.tex`
- **Label:** `sec:res_sim`
- **Target length:** 2-3 pages
- **Requirements:**
  - Report quantitative simulation grasp success rate, localization error, and comparison vs. baselines (`tab:sim_results`) across difficulty tiers.
  - Report synthetic dataset summary statistics (sample count, generation speed, distribution coverage).
  - Only report measured numbers from `[TODO: results CSV/logs]`.
- **Desired figures:**
  - `fig:sim_results_chart` — Grouped bar chart comparing proposed method vs. baselines across simulation tiers with 95% CIs.

## Real-World Results

- **File:** `chapters/06_results/02_real_world_results.tex`
- **Label:** `sec:res_real`
- **Target length:** 2.5-3.5 pages
- **Requirements:**
  - Main real-world comparison table (`tab:real_results`) alongside simulation counterpart and computed **sim-to-real gap** ($\Delta_{\text{gap}}$) for each method.
  - Breakdown by DLO physical properties (thin vs. thick, matte vs. glossy/reflective, low vs. high stiffness), background/lighting shifts, and instruction type (e.g., generic vs. spatial/semantic like "grasp the red connector end" or "middle of the coiled rope").
  - Report exact trial counts ($k/N$) alongside percentages.
- **Desired figures:**
  - `fig:sim_vs_real_gap` — Paired plot visualizing simulation vs. real-world success rates per method/condition.

## Ablation Studies

- **File:** `chapters/06_results/03_ablation_studies.tex`
- **Label:** `sec:res_ablations`
- **Target length:** 2-3 pages
- **Requirements:**
  - Quantitative table/chart for each ablation (A1-A4) defined in Section `\ref{sec:exp_baselines}`.
  - Explicitly isolate which factors caused statistically meaningful gains vs. negligible differences.
- **Desired figures:**
  - `fig:ablation_summary` — Bar/line plot showing marginal contribution of DR, visual prompting, adaptation/data scale, and 3D lifting choices.

## Qualitative Analysis and Failure Modes

- **File:** `chapters/06_results/04_qualitative_and_failures.tex`
- **Label:** `sec:res_qualitative`
- **Target length:** 2.5-3.5 pages
- **Requirements:**
  - Present the failure mode distribution breakdown (using the taxonomy from Section `\ref{sec:exp_protocol}`) as a compact table or stacked horizontal bar chart (`fig:failure_breakdown`), comparing sim vs. real failure shifts.
  - Show representative success sequences and annotated failure examples with concrete root-cause explanations (e.g., specular glare dropping depth pixels, ambiguous overlapping segments fooling VLM grounding).
- **Desired figures:**
  - `fig:qualitative_grid` — Multi-panel figure showing camera input, VLM output, projected 3D pose, and execution outcome for 3-4 successes and 3-4 distinct failures.

## Inference Latency and Computational Cost

- **File:** `chapters/06_results/05_runtime_analysis.tex`
- **Label:** `sec:res_runtime`
- **Target length:** 1 page
- **Requirements:**
  - Per-stage latency table (`tab:runtime_breakdown`): image capture/preprocessing, VLM inference (mean, std, p95), parsing/3D lifting, motion planning, and physical execution.
  - Memory footprint / VRAM (or API token cost/latency if applicable) and feasibility discussion for closed-loop vs. open-loop operation.

---

# Discussion

- **File:** `chapters/07_discussion/index.tex`
- **Label:** `chap:discussion`
- **Target length:** 1 short paragraph + `\input` lines
- **Requirements:** Signpost the synthesis connecting Chapter 6 evidence back to the research questions, limitations, and reproducibility. End with `\input` lines for all child sections.

## Interpretation of Findings and Research Questions

- **File:** `chapters/07_discussion/01_findings_and_rqs.tex`
- **Label:** `sec:disc_rqs`
- **Target length:** 2-3 pages
- **Requirements:**
  - Address **RQ1-RQ4** one by one, explicitly citing exact Chapter 6 tables/figures.
  - Discuss _why_ observed sim-to-real gaps occurred (e.g., perceptual shift vs. contact dynamics vs. sensor artifacts on thin objects) and compare qualitatively to trends in Chapter 3 literature.

## Strengths and Limitations

- **File:** `chapters/07_discussion/02_limitations.tex`
- **Label:** `sec:disc_limitations`
- **Target length:** 1.5-2 pages
- **Requirements:**
  - Balanced engineering assessment of where the approach excels (e.g., open-vocabulary instruction following, low real-world labeling cost) and where it falls short:
    - Depth sensor dropouts on thin, black, or specular DLOs.
    - Single-view occlusion in dense tangles / multi-object pileups.
    - VLM spatial precision ceiling and latency preventing high-frequency closed-loop control.
    - Open-loop single-grasp scope (no post-grasp tension verification or bimanual regrasping).
    - Sample-size / lab-environment validity limits.

## Reproducibility and Practical Considerations

- **File:** `chapters/07_discussion/03_reproducibility.tex`
- **Label:** `sec:disc_reproducibility`
- **Target length:** 1 page
- **Requirements:**
  - Discuss seed sensitivity, simulator determinism, VLM checkpoint/API version drift (if using a hosted model), and prompt fragility.
  - Note practical deployment/safety considerations (collision margins, emergency stops, human-in-the-loop fallback) and data/energy efficiency trade-offs.

---

# Conclusion and Future Work

- **File:** `chapters/08_conclusion/index.tex`
- **Label:** `chap:conclusion`
- **Target length:** 1 short paragraph + `\input` lines
- **Requirements:** Frame the closing synthesis briefly and end with `\input` lines for child sections.

## Summary of Thesis Contributions

- **File:** `chapters/08_conclusion/01_summary.tex`
- **Label:** `sec:conc_summary`
- **Target length:** 1-1.5 pages
- **Requirements:**
  - Concisely restate the problem, proposed pipeline, and headline quantitative takeaways (strictly consistent with Chapter 6).
  - Do not introduce new results, citations, or unverified claims.

## Future Work

- **File:** `chapters/08_conclusion/02_future_work.tex`
- **Label:** `sec:conc_future_work`
- **Target length:** 1-1.5 pages
- **Requirements:**
  - Organize 4-5 concrete, technically motivated next steps tied directly to Section `\ref{sec:disc_limitations}` limitations:
    - Closed-loop visual servoing / bimanual DLO manipulation and untangling.
    - Multi-view or active perception and depth-completion models for thin/reflective DLOs.
    - Tactile/force-torque sensing for slip detection and post-grasp verification.
    - Distilling VLM spatial knowledge into fast lightweight policies or Vision-Language-Action (VLA) models.
    - Real-to-sim-to-real iteration using real failure rollouts to tighten domain randomization bounds.

---

# Appendix

- **File:** `chapters/09_appendix/index.tex`
- **Label:** `chap:appendix`
- **Target length:** 1 short paragraph + `\input` lines
- **Requirements:** Brief guide to supplemental reference tables and verbatim prompts. End with `\input` lines for child sections. (Note: place `\appendix` in `$MAIN_FILE` before inputting this file if your LaTeX class uses lettered appendix chapters.)

## Prompt Templates

- **File:** `chapters/09_appendix/01_prompt_templates.tex`
- **Label:** `sec:app_prompts`
- **Requirements:** Include verbatim system prompt, user prompt templates, visual-prompt legend, and JSON output schema inside `lstlisting` or `verbatim` blocks.

## Domain Randomization Parameters

- **File:** `chapters/09_appendix/02_randomization_parameters.tex`
- **Label:** `sec:app_dr_params`
- **Requirements:** Complete table listing every randomized visual and physical parameter, distribution type (uniform/normal/categorical), min/max bounds, and units.

## Hyperparameters and Training Details

- **File:** `chapters/09_appendix/03_hyperparameters.tex`
- **Label:** `sec:app_hyperparams`
- **Requirements:** Complete table of training/fine-tuning settings (optimizer, learning rate, batch size, epochs, LoRA rank/alpha if applicable, inference temperature/top-p/max tokens, seed values) and software package versions.

## Additional Experimental Results

- **File:** `chapters/09_appendix/04_additional_results.tex`
- **Label:** `sec:app_results`
- **Requirements:** Per-object raw trial logs, secondary confusion/failure matrices, and extra qualitative examples omitted from Chapter 6 for brevity.
