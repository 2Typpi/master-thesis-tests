# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Top-level Panda cable-pile simulation and frame stepping."""

import numpy as np
import warp as wp

import newton

from .camera import RGBDCameraMixin
from .constants import CABLE_RADIUS, FRAME_DT, SIM_SUBSTEPS, SIM_DT, RENDER_MODES
from .controller import ControllerMixin
from .robots import ROBOTS, DEFAULT_ROBOT
from .kernels import _snapshot_hand_poses, _update_hand_mirrors, _drive_attached, _capsule_xforms
from .scene import SceneMixin

class Panda(SceneMixin, ControllerMixin, RGBDCameraMixin):
    def __init__(self, viewer, args=None):
        self.viewer = viewer
        self.args = args
        robot_name = getattr(args, 'robot', None) or DEFAULT_ROBOT
        assert robot_name in ROBOTS, f'robot must be one of {tuple(ROBOTS)}'
        self.robot = ROBOTS[robot_name]
        self.grasp = getattr(args, 'grasp', 'friction')
        self.grasp_source = getattr(args, 'grasp_source', 'truth')  # 'truth' = simulator state, 'camera' = pixel + depth
        self.show_grasp_point = getattr(args, 'show_grasp_point', False)  # draw the grasp pixel on the saved camera image
        assert self.grasp_source in ('truth', 'camera'), self.grasp_source
        self.spawn_mode = getattr(args, 'spawn', 'full')
        assert self.spawn_mode in ('full', 'pile'), self.spawn_mode
        min_cables = 1 if self.spawn_mode == 'pile' else 4
        requested_cables = getattr(args, 'num_cables', 6)
        if requested_cables < min_cables:
            raise ValueError(f'--num-cables must be at least {min_cables} for --spawn {self.spawn_mode}')
        self.num_cables = requested_cables
        self.layout = getattr(args, 'layout', 'random')
        assert self.layout in ('random', 'fixed'), self.layout
        self.shapes = tuple(s.strip() for s in getattr(args, 'shapes', '').split(',') if s.strip()) if isinstance(getattr(args, 'shapes', ''), str) else tuple(getattr(args, 'shapes', ()))
        self.target_name = getattr(args, 'target', None) or ('cable_0' if self.spawn_mode == 'pile' else None)
        self.target_name_explicit = getattr(args, 'target', None) is not None
        self.target_name_index = -1
        if self.spawn_mode == 'full' and self.target_name:
            raise ValueError('--target is only available with --spawn pile')
        if self.spawn_mode == 'pile' and self.target_name:
            if not self.target_name.startswith('cable_') or not self.target_name[6:].isdigit():
                raise ValueError(f'pile target must be named cable_N, got {self.target_name!r}')
            self.target_name_index = int(self.target_name[6:])
            if self.target_name_index >= self.num_cables:
                raise ValueError(f'target {self.target_name!r} is outside --num-cables={self.num_cables}')
        self.seed = getattr(args, 'seed', 0)
        self.settle_time = getattr(args, 'settle_time', 2.0)
        if self.spawn_mode == 'pile':
            self.settle_time = max(self.settle_time, 4.0)
        self.filter_mirrors = getattr(args, 'filter_mirrors', False)
        self.render_mode = getattr(args, 'render_mode', 'neutral')
        assert self.render_mode in RENDER_MODES, f'render_mode must be one of {RENDER_MODES}'
        self.camera_options = {k: getattr(args, k) for k in ('camera_height', 'camera_fov', 'camera_light', 'camera_table', 'camera_size') if getattr(args, k, None) is not None}
        self.unlink_control = getattr(args, 'unlink_control', False)
        self.device = viewer.device if hasattr(viewer, 'device') else wp.get_device()
        self._build_panda()
        self._setup_ik()
        self.reset(self.seed)
        self.viewer.set_model(self.model)
        self.viewer.picking_enabled = False
        self.viewer.set_camera(wp.vec3(*self.robot.scene.viewer_camera), pitch=-28.0, yaw=135.0)

    def reset(self, seed: int | None=None):
        """Rebuild the pile for ``seed`` and restart the controller."""
        if seed is not None:
            self.seed = seed
        rng = np.random.default_rng(self.seed)
        self.joint_q_ik.assign(np.array([self.robot.home_q], dtype=np.float32))
        self.set_arm(self.robot.grip_open)
        self._build_cables(rng)
        self._init_controller()

    def apply_command(self, tcp, yaw, width):
        """Arm side of the step: IK to the commanded TCP pose, fingers to ``width``."""
        wp.launch(_snapshot_hand_poses, dim=len(self.hand_bodies), inputs=[self.state.body_q, self.hand_bodies, self.hand_prev_q])
        self.cmd = (np.asarray(tcp, dtype=float), yaw, width)
        self.solve_ik(self.cmd[0], yaw)
        self.set_arm(width)

    def advance_physics(self):
        """Cable side of the step: sweep the mirrors and run the VBD substeps."""
        for sub in range(SIM_SUBSTEPS):
            wp.launch(_update_hand_mirrors, dim=len(self.hand_bodies), inputs=[self.state.body_q, self.hand_bodies, self.hand_prev_q, (sub + 1) / SIM_SUBSTEPS, self.cable_state_0.body_q, self.mirror_bodies])
            if self.attached is not None:
                seg_body, local = self.attached
                wp.launch(_drive_attached, dim=1, inputs=[self.state.body_q, self.hand_body, local, self.cable_state_0.body_q, self.cable_state_0.body_qd, seg_body])
            self.cable_state_0.clear_forces()
            self.cable_model.collide(self.cable_state_0, self.cable_contacts)
            if self.PHASES[self.phase_idx][0] == 'close':
                body0, body1, _, _, force_on_body1, count = self.cable_solver.collect_rigid_contact_forces(
                    self.cable_state_0, self.cable_contacts, SIM_DT
                )
                self.update_grip_force(
                    body0.numpy(),
                    body1.numpy(),
                    force_on_body1.numpy(),
                    self.cable_contacts.rigid_contact_normal.numpy(),
                    int(count.numpy()[0]),
                )
            self.cable_solver.step(self.cable_state_0, self.cable_state_1, self.cable_control, self.cable_contacts, SIM_DT)
            self.cable_state_0, self.cable_state_1 = (self.cable_state_1, self.cable_state_0)

    def step(self):
        if self.PHASES[self.phase_idx][0] == 'settle':
            self.apply_command(*self.cmd)
        else:
            self.apply_command(*self.controller_command())
        self.advance_physics()
        if self.settled_at is not None and (not self.rgbd_saved):
            self.save_settled_rgbd()
        self.sim_time += FRAME_DT
        self.frame += 1
        self.phase_time += FRAME_DT
        self._advance_phase()

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state)
        for k, c in enumerate(self.cables):
            xf, sc, col = self.capsule_buffers[k]
            wp.launch(_capsule_xforms, dim=len(c['bodies']), inputs=[self.cable_state_0.body_q, c['bodies'][0], 0.5 * c['seg'], xf])
            self.viewer.log_capsules(f"/cables/{c['name']}", '/geometry/capsule', xf, sc, col, None)
        self.viewer.end_frame()

    def test_final(self):
        q = self.cable_state_0.body_q.numpy()
        qd = self.cable_state_0.body_qd.numpy()
        assert np.isfinite(q).all() and np.isfinite(qd).all(), 'non-finite cable state'
        for c in self.cables:
            p = q[c['bodies'], :3]
            seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
            assert (np.abs(seg - c['seg']) < 0.1 * c['seg']).all(), f"{c['name']}: segment length off by >10%"
            assert p[:, 2].min() > -0.02, f"{c['name']} went through the ground"
