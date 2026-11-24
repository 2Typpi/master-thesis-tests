# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Robot and cable-pile model construction."""

import numpy as np
import warp as wp
import newton
import newton.ik as ik

from .constants import (
    CABLE_RADIUS, YOUNGS_MODULUS, CABLE_BEND_SCALE, CURL_BEND_SCALE,
    CABLE_MU, CABLE_KE, CABLE_KD, BEND_DAMPING, STRETCH_DAMPING,
    CONTACT_GAP, HAND_MU, HAND_KE,
    SIM_ITERATIONS, FRICTION_EPS, SHAPE_WEIGHTS, FILLER_LENGTH_SCALE,
    STACKING_MARGIN, LAYOUT_YAW_JITTER,
    LAYOUT_XY_JITTER, FREE_REACH_JITTER,
    CABLE_PALETTE, UNIFORM_COLOR_NAME,
)
from .geometry import chain_points, free_cable_points, random_cable_points, shape_points, _zero_mass
from .kernels import quat_to_vec4
from .robots import SEGMENT_LENGTH

class SceneMixin:
    def _build_panda(self):
        """Build the robot model (name kept for history; it loads whichever ``self.robot`` is selected)."""
        robot = self.robot
        builder = newton.ModelBuilder()
        robot.load(builder, wp.transform(robot.scene.base_pos, wp.quat_identity()))
        builder.joint_q[:len(robot.home_q)] = robot.home_q
        builder.add_ground_plane()
        self._panda_builder = builder
        self.hand_body = next((i for i, l in enumerate(builder.body_label) if l.endswith(robot.hand_body_suffix)))
        self.model = builder.finalize()
        self.state = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)

    def _setup_ik(self):
        robot = self.robot
        assert robot.ik_mode == 'pose6d', f'unsupported ik_mode {robot.ik_mode!r}'
        self.pos_obj = ik.IKObjectivePosition(link_index=self.hand_body, link_offset=wp.vec3(*robot.tcp_offset), target_positions=wp.array([wp.vec3(0.0, 0.0, 0.5)], dtype=wp.vec3))
        self.rot_obj = ik.IKObjectiveRotation(link_index=self.hand_body, link_offset_rotation=wp.quat_identity(), target_rotations=wp.array([wp.vec4(1.0, 0.0, 0.0, 0.0)], dtype=wp.vec4), weight=robot.ik_rot_weight)
        self.limit_obj = ik.IKObjectiveJointLimit(joint_limit_lower=self.model.joint_limit_lower, joint_limit_upper=self.model.joint_limit_upper)
        self.joint_q_ik = wp.array(np.array([robot.home_q], dtype=np.float32), dtype=wp.float32)
        self.ik_iters = 24
        self.ik_solver = ik.IKSolver(model=self.model, n_problems=1, objectives=[self.pos_obj, self.rot_obj, self.limit_obj], lambda_initial=0.1, jacobian_mode=ik.IKJacobianType.ANALYTIC)

    def hand_rotation(self, yaw_a: float) -> wp.quat:
        """Tool orientation for ``yaw_a`` (robot-specific convention)."""
        return self.robot.hand_rotation(yaw_a)

    def yaw_for_cable_direction(self, direction_xy) -> float:
        """Hand angle that makes the gripper open perpendicular to a cable running along ``direction_xy``."""
        return self.robot.yaw_for_cable_direction(direction_xy)

    def select_yaw_branch(self, tcp: np.ndarray, yaw_a: float) -> float:
        """Pick the equivalent yaw (shifted by multiples of ``yaw_period``) whose wrist roll is closest to the current one.

        Only for grippers with ``yaw_period`` set; returns ``yaw_a`` unchanged otherwise (Panda path).
        """
        r = self.robot
        if r.yaw_period is None:
            return yaw_a
        base = r.scene.base_pos
        azimuth = float(np.arctan2(tcp[1] - base[1], tcp[0] - base[0]))
        cur = float(self.joint_q_ik.numpy()[0][r.roll_dof])
        lo, hi = (r.roll_limits[0] + 0.25, r.roll_limits[1] - 0.25)  # margin covers the ~0.1 rad azimuth-model error
        best = None
        for k in range(-4, 5):
            for m in (-1, 0, 1):
                roll = yaw_a + k * r.yaw_period - azimuth - r.roll_offset + 2.0 * np.pi * m
                if lo <= roll <= hi and (best is None or abs(roll - cur) < abs(best - cur)):
                    best = roll
        if best is None:  # no branch inside the limits; fall back to the nearest allowed roll
            best = float(np.clip(yaw_a - azimuth - r.roll_offset, lo, hi))
        return best + azimuth + r.roll_offset

    def solve_ik(self, tcp: np.ndarray, yaw_a: float, iters: int | None=None):
        yaw_a = self.select_yaw_branch(tcp, yaw_a)
        self.pos_obj.set_target_positions(wp.array([wp.vec3(*tcp)], dtype=wp.vec3))
        self.rot_obj.set_target_rotations(wp.array([quat_to_vec4(self.hand_rotation(yaw_a))], dtype=wp.vec4))
        self.ik_solver.step(self.joint_q_ik, self.joint_q_ik, iterations=iters or self.ik_iters)

    def tcp_position(self) -> np.ndarray:
        xf = wp.transform(*self.state.body_q.numpy()[self.hand_body])
        return np.array(wp.transform_point(xf, wp.vec3(*self.robot.tcp_offset)))

    def set_arm(self, finger_width: float):
        """Write IK solution + gripper command into the robot model and update FK."""
        q = self.joint_q_ik.numpy()[0].copy()
        for dof in self.robot.gripper_dofs:
            q[dof] = finger_width
        self.model.joint_q.assign(q)
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)

    def _add_cable(self, builder, pts, label, youngs_modulus=YOUNGS_MODULUS, bend_scale=None):
        stretch, bend = newton.utils.create_cable_stiffness_from_elastic_moduli(youngs_modulus, CABLE_RADIUS)
        bend *= CABLE_BEND_SCALE if bend_scale is None else bend_scale
        bodies, _ = builder.add_rod(positions=[wp.vec3(*p) for p in pts], radius=CABLE_RADIUS, bend_stiffness=bend, bend_damping=BEND_DAMPING, stretch_stiffness=stretch, stretch_damping=STRETCH_DAMPING, label=label)
        seg = float(np.mean(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        return (bodies, seg)

    def _cable_attrs(self, attr_rng) -> dict:
        """Choose seeded visual attributes, independently of simulator role."""
        names = list(CABLE_PALETTE)
        drawn = names[int(attr_rng.integers(len(names)))]
        name = UNIFORM_COLOR_NAME if self.render_mode == 'uniform' else drawn
        return {'colour_name': name, 'rgb': CABLE_PALETTE[name]}

    def _build_cables(self, rng):
        sc = self.robot.scene
        center = np.array(sc.pile_center)
        n_seg = sc.cable_segments
        specs = []
        self.grasp_info = {}
        if self.spawn_mode == 'pile' and self.unlink_control:
            raise ValueError('--unlink-control only applies to --spawn full')
        if self.spawn_mode == 'full':
            chain_rng = np.random.default_rng([self.seed, 3])
            chain, _ = chain_points(*sc.chain_origin, R=sc.chain_R, tail=sc.chain_tail, body_ab=sc.chain_body_ab, tail_c=sc.chain_tail_c, seg=SEGMENT_LENGTH)
            if self.layout == 'random':
                yaw = chain_rng.uniform(-LAYOUT_YAW_JITTER, LAYOUT_YAW_JITTER)
                offset = chain_rng.uniform(-LAYOUT_XY_JITTER, LAYOUT_XY_JITTER, 2)
                mirror = -1.0 if chain_rng.integers(2) else 1.0
                origin = np.asarray(sc.chain_origin) + offset
                for key in chain:
                    points = chain[key].copy()
                    points[:, :2] -= np.asarray(sc.chain_origin)
                    points[:, 0] *= mirror
                    points[:, :2] = points[:, :2] @ np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]).T
                    chain[key] = points + np.array([origin[0], origin[1], 0.0])
            if self.unlink_control:
                chain['B'] = chain['B'] + np.array([sc.unlink_shift, 0.0, 0.0])
                chain['C'] = chain['C'] + np.array([sc.unlink_shift, 0.0, 0.0])
            free_reach = sc.free_reach
            free_center = center + np.array(sc.free_offset)
            if self.layout == 'random':
                free_reach += chain_rng.uniform(-FREE_REACH_JITTER, FREE_REACH_JITTER)
                free_center += chain_rng.uniform(-LAYOUT_XY_JITTER, LAYOUT_XY_JITTER, 2)
            free_pts = free_cable_points(free_center, length=sc.cable_length, n_segments=n_seg, reach=free_reach)
            chain_points_by_label = (chain['A'], chain['B'], chain['C'], free_pts)
            chain_labels = ('cable_A', 'cable_B', 'cable_C', 'cable_free')
            specs.extend((points, label, None, None, None) for points, label in zip(chain_points_by_label, chain_labels))
            self.grasp_info = {'knot': self._grasp_from_tail(chain['A'], -1), 'free': self._grasp_from_tail(free_pts, -1)}

        filler_count = self.num_cables if self.spawn_mode == 'pile' else max(0, self.num_cables - 4)
        requested_shapes = self.shapes or tuple(SHAPE_WEIGHTS)
        unknown = set(requested_shapes) - set(SHAPE_WEIGHTS)
        if unknown:
            raise ValueError(f'unknown shapes {sorted(unknown)}; choose from {sorted(SHAPE_WEIGHTS)}')
        if filler_count and not requested_shapes:
            raise ValueError('at least one shape must be selected')
        shape_weights = np.array([SHAPE_WEIGHTS[k] for k in requested_shapes], dtype=float)
        if not np.isfinite(shape_weights).all() or np.any(shape_weights <= 0.0):
            raise ValueError('shape weights must be finite and positive')
        shape_weights /= shape_weights.sum()
        # Generate the target first so its graspable tail can be kept clear of other cables.
        target_idx = self.target_name_index if self.spawn_mode == 'pile' else -1
        order = ([target_idx] + [k for k in range(filler_count) if k != target_idx]) if target_idx >= 0 else list(range(filler_count))
        target_grasp_xy = None
        keep_clear_xy = [info['point'][:2] for info in self.grasp_info.values()]
        placed_points = [spec[0] for spec in specs if spec[1] in ('cable_A', 'cable_B', 'cable_C', 'cable_free')]
        cursor = 0.078 if self.spawn_mode == 'full' else CABLE_RADIUS + 0.002
        filler_specs = {}
        for k in order:
            cable_rng = np.random.default_rng([self.seed, 2, k])
            length = sc.cable_length * float(cable_rng.uniform(*FILLER_LENGTH_SCALE)) if self.layout == 'random' else sc.cable_length
            spread = sc.pile_spread if self.spawn_mode == 'pile' else sc.random_spread
            kind = str(cable_rng.choice(requested_shapes, p=shape_weights))
            accepted = None
            for _ in range(50):
                z0 = 0.09 + 0.014 * k if self.layout == 'fixed' and not self.shapes else cursor + STACKING_MARGIN
                if self.layout == 'fixed' and not self.shapes:
                    points = random_cable_points(cable_rng, center, z0=z0, length=length, spread=sc.random_spread, noise_sigma=0.12)
                    extent, params = 0.0, {'kind': 'wander', 'noise_sigma': 0.12}
                else:
                    points, extent, params = shape_points(kind, cable_rng, center, z0, length, spread)
                    if params.get('fallback_from'):
                        kind = params['kind']
                if self.layout == 'fixed' and not self.shapes:
                    accepted = (points, extent, params)
                    break
                target_clear = k == target_idx or target_grasp_xy is None or np.min(np.linalg.norm(points[:, :2] - target_grasp_xy, axis=1)) > 0.06
                named_clear = not keep_clear_xy or all(np.min(np.linalg.norm(points[:, :2] - point, axis=1)) > 0.06 for point in keep_clear_xy)
                layer_clear = all(
                    np.min(np.linalg.norm(points[:, None, :2] - other[None, :, :2], axis=2)) > 0.018
                    for other in placed_points
                )
                if target_clear and named_clear and layer_clear:
                    accepted = (points, extent, params)
                    break
            if accepted is None:
                accepted = (points, extent, params)
            points, extent, params = accepted
            params['kind'] = kind
            if self.layout == 'fixed' and not self.shapes:
                params = {'kind': 'wander', 'noise_sigma': 0.12}
            else:
                params = {**params, 'kind': kind}
            if k == target_idx:
                points = self._place_reachable_target(points, sc, cable_rng)
                target_grasp_xy = points[-4, :2].copy()
            else:
                points[:, :2] += cable_rng.uniform(-spread, spread, 2)
            if self.layout != 'fixed' or self.shapes:
                placed_points.append(points)
            if self.layout == 'fixed' and not self.shapes:
                cursor = 0.09 + 0.014 * k
            else:
                cursor += max(extent, 0.002) + STACKING_MARGIN
            bend_scale = CURL_BEND_SCALE if kind == 'curl' else CABLE_BEND_SCALE
            filler_specs[k] = (points, f'cable_{k}', None, bend_scale, {'kind': kind, **params})
        specs.extend(filler_specs[k] for k in range(filler_count))
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.ke = CABLE_KE
        builder.default_shape_cfg.kd = CABLE_KD
        builder.default_shape_cfg.mu = CABLE_MU
        builder.rigid_gap = CONTACT_GAP
        self.cables = []
        attr_rng = np.random.default_rng([self.seed, 1])  # separate stream: colours must not change the pile layout
        for pts, label, custom_modulus, bend_scale, shape in specs:
            modulus = custom_modulus if custom_modulus is not None else YOUNGS_MODULUS
            bodies, seg = self._add_cable(builder, pts, label, modulus, bend_scale)
            self.cables.append({'name': label, 'bodies': bodies, 'seg': seg, 'pts0': pts, 'shape': shape, 'attrs': self._cable_attrs(attr_rng)})
        self._add_hand_mirrors(builder)
        builder.add_ground_plane()
        builder.color()
        cable_body_ids = {int(body) for cable in self.cables for body in cable['bodies']}
        for shape_id, body_id in enumerate(builder.shape_body):
            if int(body_id) not in cable_body_ids:
                builder.shape_flags[shape_id] &= ~int(newton.ShapeFlags.VISIBLE)
        self.cable_model = builder.finalize()
        self._setup_rgbd_camera()
        self.cable_solver = newton.solvers.SolverVBD(self.cable_model, iterations=SIM_ITERATIONS, friction_epsilon=FRICTION_EPS)
        self.cable_state_0 = self.cable_model.state()
        self.cable_state_1 = self.cable_model.state()
        self.cable_control = self.cable_model.control()
        self.cable_contacts = self.cable_model.contacts()
        inv_mass = self.cable_model.body_inv_mass.numpy()
        self.dynamic_cable_bodies = [b for c in self.cables for b in c['bodies'] if inv_mass[b] > 0.0]
        self.capsule_buffers = []
        for c in self.cables:
            n = len(c['bodies'])
            self.capsule_buffers.append((wp.empty(n, dtype=wp.transform), wp.full(n, wp.vec3(CABLE_RADIUS, CABLE_RADIUS, 0.5 * c['seg']), dtype=wp.vec3), wp.full(n, wp.vec3(*c['attrs']['rgb']), dtype=wp.vec3)))
        self.sim_time = 0.0
        self.frame = 0

    @staticmethod
    def _place_reachable_target(points, scene, rng):
        """Place the selected cable's grasp tail near the pile center and pull it outward."""
        points = points.copy()
        arm_xy = np.asarray(scene.base_pos[:2], dtype=float)
        pile_center = np.asarray(scene.pile_center, dtype=float)
        outward = pile_center - arm_xy
        outward /= max(np.linalg.norm(outward), 1e-9)
        start_radius = 0.215 if scene.cable_length < 0.2 else 0.53
        target_xy = arm_xy + start_radius * outward + rng.uniform(-0.008, 0.008, 2)
        pull_direction = -outward
        direction = points[-4, :2] - points[-7, :2]
        direction /= max(np.linalg.norm(direction), 1e-9)
        delta = np.arctan2(pull_direction[1], pull_direction[0]) - np.arctan2(direction[1], direction[0])
        rotation = np.array([[np.cos(delta), -np.sin(delta)], [np.sin(delta), np.cos(delta)]])
        offsets = points[:, :2] - points[-4, :2]
        grasp_index = len(points) - 4
        pivot = offsets[grasp_index]
        points[:, :2] = (offsets - pivot) @ rotation.T + target_xy + pivot @ rotation.T
        return points

    @staticmethod
    def _grasp_from_tail(pts: np.ndarray, end_index: int) -> dict:
        """Grasp ~3 segments behind the tip; pull direction continues along the tail."""
        i_tip = len(pts) - 1 if end_index == -1 else 0
        step = -1 if end_index == -1 else 1
        i_grasp = i_tip + 3 * step
        i_ref = i_tip + 6 * step
        point = pts[i_grasp].copy()
        direction = pts[i_grasp] - pts[i_ref]
        direction[2] = 0.0
        direction /= np.linalg.norm(direction)
        return {'point': point, 'dir': direction, 'index': i_grasp}

    def _add_hand_mirrors(self, builder):
        panda = self._panda_builder
        panda_q = self.state.body_q.numpy()
        mirror_shapes, hand_bodies, mirror_bodies = ([], [], [])
        finger_mirrors = []
        hand_cfg = builder.default_shape_cfg.copy()
        hand_cfg.mu = HAND_MU
        hand_cfg.ke = HAND_KE
        for suffix in self.robot.mirror_links:
            pb = next((i for i, l in enumerate(panda.body_label) if l.endswith(suffix)))
            mirror = builder.add_body(xform=wp.transform(*panda_q[pb]), is_kinematic=True, label=f'mirror_{suffix}')
            for sh in range(panda.shape_count):
                if panda.shape_body[sh] != pb or not panda.shape_flags[sh] & int(newton.ShapeFlags.COLLIDE_SHAPES):
                    continue
                st = int(panda.shape_type[sh])
                if st == int(newton.GeoType.MESH):
                    st = int(newton.GeoType.CONVEX_MESH)
                mirror_shapes.append(builder.add_shape(mirror, st, xform=panda.shape_transform[sh], scale=panda.shape_scale[sh], src=panda.shape_source[sh], cfg=hand_cfg))
            _zero_mass(builder, mirror)
            hand_bodies.append(pb)
            mirror_bodies.append(mirror)
            if suffix in self.robot.finger_links:
                finger_mirrors.append(mirror)
        for i, a in enumerate(mirror_shapes):
            for b in mirror_shapes[i + 1:]:
                builder.add_shape_collision_filter_pair(a, b)
        if self.filter_mirrors:
            for c in self.cables:
                for body in c['bodies']:
                    for cs in builder.body_shapes[body]:
                        for ms in mirror_shapes:
                            builder.add_shape_collision_filter_pair(cs, ms)
        self.hand_bodies = wp.array(hand_bodies, dtype=int)
        self.mirror_bodies = wp.array(mirror_bodies, dtype=int)
        self.finger_mirrors = finger_mirrors
        self.hand_prev_q = wp.array(panda_q[hand_bodies], dtype=wp.transform)
        self.mirror_shapes = mirror_shapes
