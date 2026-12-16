"""MobileSAM point prompt on a crop (ultralytics). numpy + ultralytics only, see ``sam_stage/__init__`` for the import rule."""
from pathlib import Path

import numpy as np

DEFAULT_CKPT = Path.home() / 'models' / 'sam' / 'mobile_sam.pt'
DEFAULT_CROP = 320  # px; square window around the prompt, clamped to the image


def load_model(ckpt: Path | str = DEFAULT_CKPT):
    from ultralytics import SAM
    return SAM(str(ckpt))


def crop_box(h: int, w: int, u: int, v: int, crop: int | None) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of a ``crop`` x ``crop`` window around pixel (u, v), shifted (not shrunk) to stay inside the image."""
    if crop is None or crop >= min(h, w):
        return 0, 0, w, h
    x0 = int(np.clip(u - crop // 2, 0, w - crop))
    y0 = int(np.clip(v - crop // 2, 0, h - crop))
    return x0, y0, x0 + crop, y0 + crop


def segment(model, rgb: np.ndarray, point_px: tuple[int, int], crop: int | None = DEFAULT_CROP) -> dict:
    """One positive point prompt on a crop around it. ``rgb``: (H, W, 3) uint8, ``point_px``: (u, v) in full-image pixels.

    Returns ``mask`` (H, W) bool in full-image coordinates, ``score`` (SAM confidence, 0 when SAM returned nothing), ``crop_box``.
    The ultralytics predictor returns only its best mask, not the three multimask candidates.
    """
    h, w = rgb.shape[:2]
    u, v = int(point_px[0]), int(point_px[1])
    x0, y0, x1, y1 = crop_box(h, w, u, v, crop)
    res = model(np.ascontiguousarray(rgb[y0:y1, x0:x1]), points=[[u - x0, v - y0]], labels=[1], verbose=False)[0]
    mask = np.zeros((h, w), dtype=bool)
    score = 0.0
    if res.masks is not None and len(res.masks.data):
        mask[y0:y1, x0:x1] = res.masks.data[0].cpu().numpy().astype(bool)
        score = float(res.boxes.conf[0])
    return {'mask': mask, 'score': score, 'crop_box': (x0, y0, x1, y1)}
