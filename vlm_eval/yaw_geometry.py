"""Shared geometry helpers for image-based cable-yaw estimation and replay."""
import numpy as np

MIN_POINTS = 4
TANGENT_SPAN = 3  # bodies on each side of the nearest body


def axis_angle(d) -> float:
    """Direction of a 2D vector as an angle in [0, pi) (a cable has no sign)."""
    return float(np.arctan2(d[1], d[0]) % np.pi)


def angle_error_deg(a: float, b: float) -> float:
    """Smallest difference between two undirected directions, in degrees (0..90)."""
    d = abs(a - b) % np.pi
    return float(np.degrees(min(d, np.pi - d)))


def principal_direction(xy: np.ndarray) -> np.ndarray | None:
    """First principal axis of (N, 2) points, None if the cloud is degenerate."""
    if len(xy) < MIN_POINTS:
        return None
    c = xy - xy.mean(axis=0)
    w, v = np.linalg.eigh(c.T @ c)
    if w[1] < 1e-12:
        return None
    return v[:, 1]


def truth_tangent(polyline: np.ndarray, point_xy: np.ndarray) -> np.ndarray:
    """Chord over +/-TANGENT_SPAN bodies around the body nearest to ``point_xy``."""
    k = int(np.argmin(np.linalg.norm(polyline[:, :2] - point_xy, axis=1)))
    d = polyline[min(k + TANGENT_SPAN, len(polyline) - 1), :2] - polyline[max(k - TANGENT_SPAN, 0), :2]
    return d / max(float(np.linalg.norm(d)), 1e-12)
