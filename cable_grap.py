# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A robot arm (SO-101 or Franka Panda, see --robot) grasps and lifts a cable in Newton.

Run headless, for example::
    python cable_grap.py --viewer null --num-frames 900

Implementation is split into the :mod:`panda_cable_pile` package by responsibility.

Examples::
    python cable_grap.py --spawn pile --num-cables 5 --target cable_2 --shapes curl,arc
    python cable_grap.py --layout fixed --spawn full
    python cable_grap.py --spawn pile --shapes curl --robot so101
"""

import newton.examples

from panda_cable_pile import Panda
from panda_cable_pile.robots import ROBOTS, DEFAULT_ROBOT


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=900)
    parser.add_argument("--robot", choices=sorted(ROBOTS), default=DEFAULT_ROBOT, help="which arm to simulate")
    parser.add_argument("--grasp", choices=["friction", "sticky"], default="friction")
    parser.add_argument("--grasp-source", choices=["truth", "camera"], default="truth", help="grasp point from the simulator state, or from a pixel + the camera depth channel")
    parser.add_argument("--show-grasp-point", action="store_true", help="save a copy of the camera RGB with the grasp pixel marked (<rgbd-dir>/settled_rgb_grasp.png)")
    parser.add_argument("--spawn", choices=["full", "pile"], default="full", help="full includes A/B/C and a free cable; pile creates fillers only")
    parser.add_argument("--layout", choices=["random", "fixed"], default="random", help="randomizes pose and chain placement, or uses the original fixed layout")
    parser.add_argument("--shapes", default="", help="comma-separated filler shapes: straight,wander,arc,sine,curl (default: all)")
    parser.add_argument("--target", default=None, help="cable name to pull in pile mode, e.g. cable_2 (default: cable_0)")
    parser.add_argument("--num-cables", type=int, default=6, help="total cables in full mode; filler count in pile mode")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--settle-time", type=float, default=2.0, help="cap [s] on waiting for the pile to rest")
    parser.add_argument("--unlink-control", action="store_true", help="control run: B and C are not hooked into A")
    parser.add_argument("--filter-mirrors", action="store_true", help="control run: hand cannot touch cables")
    parser.add_argument("--render-mode", choices=["neutral", "uniform"], default="neutral", help="cable colours seen by the camera (neutral: seeded per-cable colours; uniform: all cables white)")
    parser.add_argument("--rgbd-dir", default="rgbd_out", help="where the settled RGB-D capture is written")
    parser.add_argument("--camera-height", type=float, default=None, help="camera z [m] (default 0.8)")
    parser.add_argument("--camera-fov", type=float, default=None, help="VERTICAL field of view [deg] (default 55)")
    parser.add_argument("--camera-size", type=lambda s: tuple(int(v) for v in s.lower().split("x")), default=None, help="WxH, e.g. 1280x960")
    parser.add_argument("--camera-light", choices=["ambient", "lit", "lit-shadows"], default=None)
    parser.add_argument("--camera-table", action="store_true", default=None, help="render the ground plane as a table")
    viewer, args = newton.examples.init(parser)
    example = Panda(viewer, args)
    newton.examples.run(example, args)
