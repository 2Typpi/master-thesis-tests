# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared scene and simulation parameters."""

import numpy as np

# Robot-specific values (home pose, TCP offset, gripper convention, pile layout) live in robots.py.
# The Panda values are re-exported here for backward compatibility.
from .robots import PANDA

HOME_Q = list(PANDA.home_q)

PANDA_BASE = PANDA.scene.base_pos

PILE_CENTER = np.array(PANDA.scene.pile_center)

HAND_COLLISION_LINKS = list(PANDA.mirror_links)

TCP_OFFSET = PANDA.tcp_offset

FINGER_OPEN = PANDA.grip_open

FRAME_DT = 1.0 / 60.0

SIM_SUBSTEPS = 10

SIM_ITERATIONS = 10

SIM_DT = FRAME_DT / SIM_SUBSTEPS

CABLE_RADIUS = 0.004

CABLE_LENGTH = 0.5

# Shared material settings for every cable.
YOUNGS_MODULUS = 80000000.0
CABLE_BEND_SCALE = 0.1
CURL_BEND_SCALE = 0.01  # curled-shape cables are 10x easier to bend than the rest

# Procedural filler-cable settings. Weights are normalized over the shapes requested via --shapes.
SHAPE_WEIGHTS = {'straight': 1.0, 'wander': 1.0, 'arc': 1.0, 'sine': 1.0, 'curl': 1.0}
CURL_TURNS = (1.0, 2.5)
CURL_RADIUS_SCALE = (0.025, 0.06)  # multiplied by length / CABLE_LENGTH, with a cable-radius minimum
FILLER_LENGTH_SCALE = (0.8, 1.4)
STACKING_MARGIN = 0.012

CABLE_MU = 3.0

CABLE_KE = 1000000.0

CABLE_KD = 0.1

FRICTION_EPS = 0.001

STRETCH_DAMPING = 0.0001

BEND_DAMPING = 0.05

CONTACT_GAP = 0.004

HAND_MU = 3.0

# --- Cable box (static tray that keeps the pile in one place; sizes per robot live in ScenePreset) ---
BOX_WALL_THICKNESS = 0.012  # [m]
BOX_FIT_MARGIN = 0.002  # [m] extra gap between a fitted cable's surface and the inner wall face
BOX_DROPOFF_CLEARANCE = 0.04  # [m] the drop-off point must be at least this far outside the box

HAND_KE = 10000.0
GRIP_TARGET_NORMAL_FORCE = 25.0  # N normal force per finger

# --- RGB-D camera defaults (overridable through Panda(args) / _setup_rgbd_camera) ---
CAMERA_POSITION = (0.1, 0.0, 0.5)
CAMERA_QUAT_XYZW = (0.0, 0.0, 0.0, 1.0)  # identity: looks straight down (-z)
CAMERA_FOV_Y_DEG = 55.0  # VERTICAL field of view (Newton convention)
CAMERA_SIZE = (960, 960)  # (width, height)
CAMERA_LIGHT_DIRECTION = (-0.57735026, 0.57735026, -0.57735026)
CAMERA_TABLE_COLOR = (0.55, 0.5, 0.42)
CAMERA_BOX_COLOR = (0.35, 0.28, 0.2)

# --- Visual attributes of cables, independent of the simulator role ---
# 'neutral': seeded per-cable colours, uncorrelated with role.
# 'uniform': every cable has the same colour (topology-only prompts).
RENDER_MODES = ('neutral', 'uniform')
CABLE_PALETTE = {
    'red': (0.85, 0.10, 0.10),
    'blue': (0.15, 0.25, 0.85),
    'green': (0.10, 0.65, 0.15),
    'black': (0.08, 0.08, 0.08),
    'white': (0.95, 0.95, 0.95),
    'orange': (0.95, 0.38, 0.06),
    'yellow': (0.95, 0.78, 0.08),
    'purple': (0.55, 0.22, 0.78),
    'pink': (0.94, 0.32, 0.58),
    'cyan': (0.05, 0.72, 0.78),
    'lime': (0.55, 0.82, 0.12),
    'brown': (0.48, 0.27, 0.12),
    'navy': (0.08, 0.14, 0.42),
    'teal': (0.04, 0.48, 0.42),
    'magenta': (0.78, 0.10, 0.65),
    'mint': (0.55, 0.95, 0.72),
    'maroon': (0.45, 0.05, 0.12),
    'olive': (0.45, 0.48, 0.08),
    'lavender': (0.72, 0.65, 0.95),
    'salmon': (0.98, 0.55, 0.50),
}
UNIFORM_COLOR_NAME = 'white'
