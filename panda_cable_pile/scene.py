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
    STACKING_MARGIN,
    CABLE_PALETTE, UNIFORM_COLOR_NAME,
    BOX_WALL_THICKNESS, BOX_FIT_MARGIN, BOX_DROPOFF_CLEARANCE,
)
from .geometry import random_cable_points, shape_points, _zero_mass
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
        if self.box_enabled:
            self._add_box_walls(builder)  # cosmetic here: the robot model is never collided, but the viewer draws it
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

    def _cable_attrs(self, drawn: str) -> dict:
        """Resolve a preselected visual colour while respecting uniform render mode."""
        name = UNIFORM_COLOR_NAME if self.render_mode == 'uniform' else drawn
        return {'colour_name': name, 'rgb': CABLE_PALETTE[name]}

    def _box_inner_rect(self):
        """Inner (lo, hi) corners [x, y] of the box."""
        sc = self.robot.scene
        half = 0.5 * np.asarray(sc.box_inner, dtype=float)
        c = np.asarray(sc.box_center, dtype=float)
        return c - half, c + half

    def _add_box_walls(self, builder):
        """Add the four static walls (body -1) around the inner rectangle; the ground plane is the floor. Returns the shape ids."""
        sc = self.robot.scene
        lo, hi = self._box_inner_rect()
        c = 0.5 * (lo + hi)
        size = hi - lo
        t = 0.5 * BOX_WALL_THICKNESS
        h = 0.5 * sc.box_wall_height
        # (centre x, centre y, half x, half y): the long walls span the corners, the short ones fit between them
        walls = (
            (c[0], lo[1] - t, 0.5 * size[0] + 2.0 * t, t),
            (c[0], hi[1] + t, 0.5 * size[0] + 2.0 * t, t),
            (lo[0] - t, c[1], t, 0.5 * size[1]),
            (hi[0] + t, c[1], t, 0.5 * size[1]),
        )
        return [
            builder.add_shape_box(-1, xform=wp.transform(wp.vec3(x, y, h), wp.quat_identity()), hx=hx, hy=hy, hz=h, label=f'box_wall_{i}')
            for i, (x, y, hx, hy) in enumerate(walls)
        ]

    def _check_dropoff_outside_box(self):
        """The released cable must not land on a wall: the drop-off point has to be clear of the box's outer rectangle."""
        sc = self.robot.scene
        if sc.dropoff_offset is None:
            return
        lo, hi = self._box_inner_rect()
        outer_lo, outer_hi = lo - BOX_WALL_THICKNESS, hi + BOX_WALL_THICKNESS
        p = np.asarray(sc.base_pos[:2], dtype=float) + np.asarray(sc.dropoff_offset, dtype=float)
        gap = float(np.linalg.norm(np.maximum(np.maximum(outer_lo - p, p - outer_hi), 0.0)))
        if gap < BOX_DROPOFF_CLEARANCE:
            raise ValueError(f'drop-off {np.round(p, 3)} is only {gap:.3f} m from the box (outer {np.round(outer_lo, 3)}..{np.round(outer_hi, 3)}); need {BOX_DROPOFF_CLEARANCE} m. Move dropoff_offset or the box.')

    def _fit_points_to_box(self, points, grasp_index=None):
        """Translate a cable's xy minimally so it lies inside the inner rectangle (z unchanged); ``None`` if it cannot fit.

        With ``grasp_index`` the point the arm will grasp is first pushed ``box_grasp_clearance`` away from the walls,
        so the open jaws and the hand fit between it and a wall; the cable must still fit afterwards.
        """
        lo, hi = self._box_inner_rect()
        m = CABLE_RADIUS + BOX_FIT_MARGIN
        need = self.robot.scene.box_grasp_clearance
        points = points.copy()
        if grasp_index is not None:
            g = points[grasp_index, :2]
            points[:, :2] += np.maximum(lo + need - g, 0.0) + np.minimum(hi - need - g, 0.0)
        flo, fhi = lo + m, hi - m
        pmin, pmax = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
        if np.any(pmax - pmin > fhi - flo):
            return None
        points[:, :2] += np.maximum(flo - pmin, 0.0) + np.minimum(fhi - pmax, 0.0)
        if grasp_index is not None:
            g = points[grasp_index, :2]
            if float(np.min(np.concatenate([g - lo, hi - g]))) < need - 1e-9:
                return None
        return points

    def _build_cables(self):
        sc = self.robot.scene
        center = np.array(sc.pile_center)
        self.box_shapes = []
        if self.box_enabled:
            self._check_dropoff_outside_box()
            center = 0.5 * sum(self._box_inner_rect())  # fillers are generated around the box centre
        specs = []
        filler_count = self.num_cables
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
        # Generate cables in stable index order; the selected target must not affect the pile layout.
        order = range(filler_count)
        placed_points = []
        cursor = CABLE_RADIUS + 0.002
        filler_specs = {}
        for k in order:
            cable_rng = np.random.default_rng([self.seed, 2, k])
            length = sc.cable_length * float(cable_rng.uniform(*FILLER_LENGTH_SCALE)) if self.layout == 'random' else sc.cable_length
            spread = sc.pile_spread
            kind = str(cable_rng.choice(requested_shapes, p=shape_weights))
            accepted = None
            last_fit = None  # most recent candidate that fit the box, used if none passes the clearance checks
            for _ in range(50):
                z0 = 0.09 + 0.014 * k if self.layout == 'fixed' and not self.shapes else cursor + STACKING_MARGIN
                if self.layout == 'fixed' and not self.shapes:
                    points = random_cable_points(cable_rng, center, z0=z0, length=length, spread=spread, noise_sigma=0.12)
                    extent, params = 0.0, {'kind': 'wander', 'noise_sigma': 0.12}
                else:
                    points, extent, params = shape_points(kind, cable_rng, center, z0, length, spread)
                    if params.get('fallback_from'):
                        kind = params['kind']
                if self.box_enabled:
                    # Move it into the box first, so the clearance checks below see the final xy; redraw if its shape does not fit.
                    points = self._fit_points_to_box(points, len(points) - 4)
                    if points is None:
                        continue
                last_fit = (points, extent, params)
                if self.layout == 'fixed' and not self.shapes:
                    accepted = (points, extent, params)
                    break
                layer_clear = all(
                    np.min(np.linalg.norm(points[:, None, :2] - other[None, :, :2], axis=2)) > 0.018
                    for other in placed_points
                )
                if layer_clear:
                    accepted = (points, extent, params)
                    break
            if accepted is None:
                if last_fit is None:
                    raise ValueError(f'cable_{k}: no shape fit the box {np.round(np.diff(self._box_inner_rect(), axis=0)[0], 3)} m in 50 tries; enlarge box_inner or shorten the cables')
                accepted = last_fit
            points, extent, params = accepted
            params['kind'] = kind
            if self.layout == 'fixed' and not self.shapes:
                params = {'kind': 'wander', 'noise_sigma': 0.12}
            else:
                params = {**params, 'kind': kind}
            jittered = points.copy()
            jittered[:, :2] += cable_rng.uniform(-spread, spread, 2)
            if self.box_enabled:
                jittered = self._fit_points_to_box(jittered, len(points) - 4)
            if jittered is not None:  # Keep the accepted position if the jittered cable no longer fits the box.
                points = jittered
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
        palette_names = list(CABLE_PALETTE)
        if len(specs) <= len(palette_names):
            # A seeded shuffle gives each cable a unique colour whenever the palette can accommodate them.
            drawn_colours = list(attr_rng.permutation(palette_names)[:len(specs)])
        else:
            # Preserve seeded random colour assignment when unique colours are impossible.
            drawn_colours = [palette_names[int(attr_rng.integers(len(palette_names)))] for _ in specs]
        for (pts, label, custom_modulus, bend_scale, shape), drawn_colour in zip(specs, drawn_colours):
            modulus = custom_modulus if custom_modulus is not None else YOUNGS_MODULUS
            bodies, seg = self._add_cable(builder, pts, label, modulus, bend_scale)
            self.cables.append({'name': label, 'bodies': bodies, 'seg': seg, 'pts0': pts, 'shape': shape, 'attrs': self._cable_attrs(drawn_colour)})
        if self.box_enabled:
            self.box_shapes = self._add_box_walls(builder)  # before the mirrors, which may filter against the walls
        self._add_hand_mirrors(builder)
        builder.add_ground_plane()
        builder.color()
        cable_body_ids = {int(body) for cable in self.cables for body in cable['bodies']}
        box_shape_ids = set(self.box_shapes)
        for shape_id, body_id in enumerate(builder.shape_body):
            if int(body_id) not in cable_body_ids and shape_id not in box_shape_ids:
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
        if self.box_filter_hand:  # default: the hand collides with the walls (kinematic vs static, so it only produces contacts)
            for wall in self.box_shapes:
                for ms in mirror_shapes:
                    builder.add_shape_collision_filter_pair(wall, ms)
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
