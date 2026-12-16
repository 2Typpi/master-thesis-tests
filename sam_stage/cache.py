"""On-disk mask cache: the only interface between the SAM stage (``sam`` env) and the replay (``mujoco`` env). numpy only.

Layout: ``<scene_dir>/<cache_name>/u<U>_v<V>.npz`` plus ``<scene_dir>/<cache_name>/INFO.json`` (checkpoint, crop, versions).
A mask depends only on the image and the prompt pixel, so the key is the pixel: shared by all prompts, VLMs and re-runs.
"""
import json
from pathlib import Path

import numpy as np

CACHE_NAME = 'sam_mobile'  # folder per scene; a different checkpoint gets a different name so nothing is mixed


def path_for(scene_dir: Path | str, u: int, v: int, cache_name: str = CACHE_NAME) -> Path:
    return Path(scene_dir) / cache_name / f'u{int(u)}_v{int(v)}.npz'


def save(path: Path, mask: np.ndarray, score: float, crop_box: tuple[int, int, int, int], point: tuple[int, int]) -> None:
    """Write atomically (tmp file + rename) so an interrupted run never leaves a half-written entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.savez_compressed(f, mask=np.packbits(mask.ravel()), shape=np.array(mask.shape), score=np.float32(score),
                            crop_box=np.array(crop_box), point=np.array(point))
    tmp.replace(path)


def load(path: Path) -> dict | None:
    """``{'mask' (H, W) bool, 'score', 'crop_box', 'point'}`` or None when the entry does not exist."""
    if not Path(path).exists():
        return None
    with np.load(path) as z:
        h, w = (int(x) for x in z['shape'])
        mask = np.unpackbits(z['mask'], count=h * w).reshape(h, w).astype(bool)
        return {'mask': mask, 'score': float(z['score']), 'crop_box': tuple(int(x) for x in z['crop_box']),
                'point': tuple(int(x) for x in z['point'])}


def write_info(scene_dir: Path | str, info: dict, cache_name: str = CACHE_NAME) -> None:
    p = Path(scene_dir) / cache_name / 'INFO.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info, indent=2))
