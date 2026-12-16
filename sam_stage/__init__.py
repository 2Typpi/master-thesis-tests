"""SAM stage of the baseline pipeline (VLM point -> mask). Runs in the separate ``sam`` conda env (``sam_stage/requirements.txt``).

Import rule: this package imports only numpy, PIL, torch/ultralytics and the standard library, never ``vlm_eval``, ``panda_cable_pile``,
Warp or Newton. The ``vlm_eval`` side (``mujoco`` env) may import ``sam_stage.cache`` (numpy only) to read the masks this stage wrote.
Keep this file empty of imports.

    SAM=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/sam/bin/python
    $SAM -m sam_stage --mode smoke
    $SAM -m sam_stage --mode experiment
    $SAM -m sam_stage --mode results vlm_eval/results/<results>.jsonl
    $SAM -m sam_stage --mode viz vlm_eval/results/<results>.jsonl [--sample 12] [--scenes 0 60] [--out DIR]
"""
