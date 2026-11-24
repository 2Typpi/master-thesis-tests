# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cable centerline generation and geometry helpers."""

import numpy as np
import warp as wp
import newton

from .constants import CABLE_RADIUS, CABLE_LENGTH, CABLE_SEGMENTS, CURL_TURNS, CURL_RADIUS_SCALE
from .robots import SEGMENT_LENGTH


def _resample(points: np.ndarray, n_segments: int) -> np.ndarray:
    """Resample a polyline into ``n_segments`` equal-length segments."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, s[-1], n_segments + 1)
    return np.stack([np.interp(targets, s, points[:, k]) for k in range(3)], axis=1)


def _resample_by_length(points, seg_target):
    points = np.asarray(points, float)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(round(s[-1] / seg_target)))
    t = np.linspace(0.0, s[-1], n + 1)
    return np.stack([np.interp(t, s, points[:, k]) for k in range(3)], axis=1)


def eye_helix(S, t, c, R, rise, turns=1.0, n=400):
    """Helix starting at S; its axis is ``cross(t, c)`` and rises ``rise`` per turn."""
    S, t, c = (np.asarray(v, float) for v in (S, t, c))
    axis = np.cross(t, c)
    centre = S + R * c
    phi = np.linspace(0.0, turns * 2 * np.pi, n)[:, None]
    pts = centre - R * c * np.cos(phi) + R * t * np.sin(phi) + axis * rise * phi / (2 * np.pi)
    return pts


def line(a, b, n=60):
    a, b = (np.asarray(a, float), np.asarray(b, float))
    return a + (b - a) * np.linspace(0, 1, n)[:, None]


def chain_points(x0, y0, r=CABLE_RADIUS, R=0.03, tail=0.2, body_ab=0.11, tail_c=0.12, seg=SEGMENT_LENGTH):
    """Three interlocked cables A-B-C along +y. A's tail tip is its LAST point (graspable, pulled -y)."""
    rise = 3.0 * r
    zA, zB, zC = (r, 4.0 * r, 8.0 * r)
    SA = np.array([x0, y0, zA])
    eyeA = eye_helix(SA, t=[0, 1, 0], c=[0, 0, 1], R=R, rise=rise)
    A = np.vstack([eyeA[::-1], line(SA, SA + [0, -tail, 0])])
    SB1 = np.array([x0 + R, y0 + R, zB])
    eyeB1 = eye_helix(SB1, t=[0, -1, 0], c=[-1, 0, 0], R=R, rise=rise)
    if np.cross([0, -1, 0], [-1, 0, 0])[2] < 0:
        eyeB1 = eye_helix(SB1, t=[0, -1, 0], c=[-1, 0, 0], R=R, rise=-rise)
    ys2 = y0 + R + body_ab
    SB2 = np.array([x0 + R, ys2, zB])
    eyeB2 = eye_helix(SB2, t=[0, 1, 0], c=[0, 0, 1], R=R, rise=rise)
    B = np.vstack([eyeB1[::-1], line(SB1, SB2), eyeB2])
    SC = np.array([x0 + 2 * R, ys2 + R, zC])
    eyeC = eye_helix(SC, t=[0, -1, 0], c=[-1, 0, 0], R=R, rise=rise if np.cross([0, -1, 0], [-1, 0, 0])[2] > 0 else -rise)
    C = np.vstack([eyeC[::-1], line(SC, SC + [0, tail_c, 0])])
    out = {'A': _resample_by_length(A, seg), 'B': _resample_by_length(B, seg), 'C': _resample_by_length(C, seg)}
    eye_len = 2 * np.pi * R
    n_eye = int(round(eye_len / seg))
    return (out, n_eye)


def free_cable_points(center: np.ndarray, length: float=CABLE_LENGTH, n_segments: int=CABLE_SEGMENTS, reach: float=0.2) -> np.ndarray:
    """Straight cable along y with its +y end exposed (``reach`` past the centre)."""
    ys = np.linspace(center[1] + reach - length, center[1] + reach, n_segments + 1)
    return np.stack([np.full_like(ys, center[0]), ys, np.full_like(ys, CABLE_RADIUS + 0.001)], axis=1)


def random_cable_points(rng: np.random.Generator, center: np.ndarray, z0: float, length: float=CABLE_LENGTH, n_segments: int | None=None, spread: float=0.07, noise_sigma: float=0.12) -> np.ndarray:
    """Gently curved cable dropped from ``z0`` with a random pose."""
    if n_segments is None:
        n_segments = max(2, int(round(length / SEGMENT_LENGTH)))
    start = np.array([center[0], center[1]]) + rng.uniform(-spread, spread, 2)
    heading = rng.uniform(0, 2 * np.pi)
    step = length / n_segments
    pts = [np.array([start[0], start[1], z0])]
    for _ in range(n_segments):
        heading += rng.normal(0.0, noise_sigma)
        pts.append(pts[-1] + step * np.array([np.cos(heading), np.sin(heading), 0.0]))
    pts = np.array(pts)
    pts[:, :2] -= pts[:, :2].mean(axis=0) - np.array(center)
    return pts


def _rotate_xy(points, heading):
    c, s = np.cos(heading), np.sin(heading)
    return points @ np.array([[c, -s], [s, c]]).T


def shape_points(kind, rng, center, z0, length, spread):
    """Build a procedural filler cable; return ``(points, vertical_extent, parameters)``."""
    center = np.asarray(center, dtype=float) + rng.uniform(-spread, spread, 2)
    heading = float(rng.uniform(0.0, 2.0 * np.pi))
    params = {'heading': heading}
    if kind == 'wander':
        sigma = float(rng.uniform(0.05, 0.3))
        pts = random_cable_points(rng, center, z0, length=length, spread=spread, noise_sigma=sigma)
        pts[:, :2] += center - pts[:, :2].mean(axis=0)
        params['noise_sigma'] = sigma
    elif kind == 'straight':
        pts = line([0, 0], [length, 0], n=max(3, int(round(length / SEGMENT_LENGTH))) + 1)
        pts = np.column_stack([_rotate_xy(pts, heading) + center, np.full(len(pts), z0)])
        pts[:, :2] += rng.uniform(-spread, spread, 2)
        params['wobble'] = float(rng.uniform(0.0, 0.025))
        if params['wobble']:
            phase = rng.uniform(0, 2 * np.pi)
            direction = np.array([-np.sin(heading), np.cos(heading)])
            pts[:, :2] += (params['wobble'] * np.sin(np.linspace(0, 2*np.pi, len(pts)) + phase))[:, None] * direction
    elif kind == 'arc':
        radius = float(rng.uniform(0.03, 0.10) * length / CABLE_LENGTH)
        radius = max(radius, length / (1.8 * np.pi))
        angle = min(length / radius, 1.8 * np.pi)
        radius = length / angle
        theta = np.linspace(-angle / 2, angle / 2, max(20, int(length / SEGMENT_LENGTH) * 4))
        raw = np.column_stack([radius * np.sin(theta), radius * (1.0 - np.cos(theta))])
        pts = np.column_stack([_rotate_xy(raw, heading) + center, np.full(len(theta), z0)])
        pts[:, :2] += rng.uniform(-spread, spread, 2)
        params.update(radius=radius, angle=angle)
    elif kind == 'sine':
        amplitude = float(rng.uniform(0.015, 0.05) * length / CABLE_LENGTH)
        wavelength = float(rng.uniform(0.16, 0.35) * length / CABLE_LENGTH)
        x = np.linspace(-length / 2, length / 2, max(20, int(length / SEGMENT_LENGTH) * 4))
        raw = np.column_stack([x, amplitude * np.sin(2 * np.pi * x / wavelength)])
        raw = _resample_by_length(np.column_stack([raw, np.zeros(len(x))]), SEGMENT_LENGTH)[:, :2]
        pts = np.column_stack([_rotate_xy(raw, heading) + center, np.full(len(raw), z0)])
        pts[:, :2] += rng.uniform(-spread, spread, 2)
        params.update(amplitude=amplitude, wavelength=wavelength)
    elif kind == 'curl':
        radius = float(rng.uniform(*CURL_RADIUS_SCALE) * length / CABLE_LENGTH)
        radius = max(radius, 3.0 * CABLE_RADIUS)
        tail_length = 8 * SEGMENT_LENGTH
        if length - tail_length < 2 * np.pi * radius:
            radius = min(radius, max(3.0 * CABLE_RADIUS, (length - tail_length) / (2 * np.pi)))
        if length - tail_length < 2 * np.pi * radius:
            points, extent, fallback = shape_points('arc', rng, center, z0, length, spread)
            fallback['kind'] = 'arc'
            fallback['fallback_from'] = 'curl'
            return points, extent, fallback
        available = max(0.0, length - tail_length)
        turns = min(float(rng.uniform(*CURL_TURNS)), available / (2 * np.pi * radius))
        if turns < 0.5:
            # The cable is too short for a meaningful coil while preserving its graspable tail.
            points, extent, fallback = shape_points('arc', rng, center, z0, length, spread)
            fallback['kind'] = 'arc'
            fallback['fallback_from'] = 'curl'
            return points, extent, fallback
        handedness = int(rng.choice((-1, 1)))
        # The helix axis is vertical; pitch >= 3 radii separates neighboring turns.
        rise_per_turn = max(3.0 * radius, 0.004)
        coil_length_per_turn = np.hypot(2 * np.pi * radius, rise_per_turn)
        coil_len = min(turns * coil_length_per_turn, available)
        effective_turns = coil_len / coil_length_per_turn
        t = np.array([np.cos(heading), np.sin(heading), 0.0])
        c = handedness * np.array([-np.sin(heading), np.cos(heading), 0.0])
        start = np.array([center[0], center[1], z0])
        coil = eye_helix(start, t, c, radius, handedness * rise_per_turn, turns=effective_turns, n=max(80, int(length / SEGMENT_LENGTH) * 8))
        tangent = np.asarray(coil[-1, :2] - coil[-2, :2])
        tangent /= np.linalg.norm(tangent)
        end = coil[-1].copy()
        tail_end = end.copy()
        tail_end[:2] += tangent * tail_length
        tail = line(end, tail_end, n=max(9, int(round(tail_length / SEGMENT_LENGTH)) + 1))
        pts = np.vstack([coil, tail[1:]])
        params.update(radius=radius, turns=effective_turns, rise_per_turn=rise_per_turn, handedness=handedness, tail_length=tail_length)
    else:
        raise ValueError(f'unknown cable shape {kind!r}')
    pts = _resample_by_length(pts, SEGMENT_LENGTH)
    extent = float(pts[:, 2].max() - pts[:, 2].min())
    return pts, extent, params


def _zero_mass(builder: newton.ModelBuilder, body: int) -> None:
    builder.body_mass[body] = 0.0
    builder.body_inv_mass[body] = 0.0
    builder.body_inertia[body] = wp.mat33(0.0)
    builder.body_inv_inertia[body] = wp.mat33(0.0)
