"""Frozen constants of the VLM-evaluation dataset. Change anything here => bump DATASET_VERSION and regenerate."""

DATASET_VERSION = 'v1'
MASTER_SEED = 20251128
N_SCENES = 150

# (name, min cables, max cables, number of scenes); 25% / 25% / 35% / 15% of 150 (hard cap: 20 cables = palette size)
TIERS = (
    ('T1_3-5', 3, 5, 38),
    ('T2_6-10', 6, 10, 37),
    ('T3_11-15', 11, 15, 53),
    ('T4_16-20', 16, 20, 22),
)
assert sum(t[3] for t in TIERS) == N_SCENES

ATTEMPT_SEED_STRIDE = 1000  # seed of attempt a for scene i: i + a * stride
MAX_ATTEMPTS = 6

# Simulation / render configuration (written into every meta.json; the sim replay must use the same one).
SIM = {
    'robot': 'so101',
    'layout': 'random',
    'shapes': '',  # all shapes
    'camera_light': 'lit',
    'camera_table': True,
    'settle_cap_s': 5.0,  # settle timer; the controller's rest test may fire earlier
    'rest_lin': 0.005,  # [m/s]   (package default)
    'rest_ang': 0.5,  # [rad/s] (package default 0.05 is stricter than anything visible, see plan)
}

# Colours that may be asked for in P1/P3/P4: no confusable neighbour (see palette_check.py). Others are distractors.
PROMPT_COLORS = ('red', 'blue', 'green', 'black', 'white', 'orange', 'yellow', 'purple', 'pink', 'cyan', 'brown',
                 'lavender', 'olive', 'salmon')
MIN_VISIBLE_PX = 500  # a prompted cable must show at least this many pixels in the instance map

# QC: scenes are captured when the settle timer ends; residual motion is recorded in gt.json but never filters a scene.
# The VLM only ever sees rgb.png + the wrapped prompt, so none of this reaches it.

DATA_DIR = 'data/scenes_' + DATASET_VERSION
MANIFEST_DIR = 'vlm_eval/manifest'
