"""Image windows for the two-stage VLM pipeline: pick a window of the original image, resize it to a size Qwen2.5-VL sees 1:1, and map
points from the resized window back to pixels of the ORIGINAL image.

Qwen2.5-VL reports absolute coordinates in the (28-px-aligned) image it actually receives. Every image we send therefore has sides that
are multiples of 28 (``QWEN_PATCH``), and a ``Window`` remembers where it came from, so ``to_original`` never depends on guessing how the
server resized the picture.

    $PY -m vlm_eval.crop        # self-check: crop -> point -> back to the original, error must be < 1 px
"""
import io
from dataclasses import dataclass

from PIL import Image

QWEN_PATCH = 28
FULL_SIDE = 952          # 34 * 28: the largest multiple of 28 not above the 960 px scenes
MIN_OUT_SIDE = 896       # crops are upscaled to at least this (32 * 28). Measured with Ollama + qwen2.5vl:3b: an image smaller than
                         # 896 px is silently upscaled to 896 and the reply comes in THAT space (ratio = 896 / sent side); from 896 up it is 1:1
MIN_CROP_PX = 160        # never zoom into less than this many original pixels (a tiny box would just be blur)
PAD_FRAC = 0.20          # box padding on each side, relative to the longer box side
MAX_BOX_FRAC = 0.70      # a box covering more of the image than this (per side) is no zoom: use the full image instead


@dataclass(frozen=True)
class Window:
    """Source rectangle (original px, x1/y1 exclusive) and the size it is resized to."""
    x0: float
    y0: float
    x1: float
    y1: float
    out_w: int
    out_h: int
    fallback: str | None = None  # why the full image was used instead of a crop (None = a real crop)

    def to_original(self, px: float, py: float) -> tuple[float, float]:
        return self.x0 + px * (self.x1 - self.x0) / self.out_w, self.y0 + py * (self.y1 - self.y0) / self.out_h

    def to_window(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.x0) * self.out_w / (self.x1 - self.x0), (y - self.y0) * self.out_h / (self.y1 - self.y0)

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1

    def as_dict(self) -> dict:
        return {'x0': round(self.x0, 2), 'y0': round(self.y0, 2), 'x1': round(self.x1, 2), 'y1': round(self.y1, 2),
                'out_w': self.out_w, 'out_h': self.out_h, 'fallback': self.fallback}

    def render(self, img: Image.Image) -> Image.Image:
        return img.crop((round(self.x0), round(self.y0), round(self.x1), round(self.y1))).resize((self.out_w, self.out_h), Image.BICUBIC)


def full_window(size: tuple[int, int], fallback: str | None = None) -> Window:
    """The whole image, resized to FULL_SIDE (or the largest multiple of 28 that fits, for other sizes)."""
    w, h = size
    s = min(FULL_SIDE, max(QWEN_PATCH, min(w, h) // QWEN_PATCH * QWEN_PATCH))
    return Window(0, 0, w, h, s if w == h else round(w * s / min(w, h) / QWEN_PATCH) * QWEN_PATCH,
                  s if w == h else round(h * s / min(w, h) / QWEN_PATCH) * QWEN_PATCH, fallback)


def crop_window(box_px: list[float], size: tuple[int, int]) -> Window:
    """Square, padded window around a stage-1 box (x1, y1, x2, y2 in original px). Falls back to the full image (``fallback`` says why)
    for a malformed box or one that is too large to be a zoom."""
    w, h = size
    full = lambda why: full_window(size, why)
    if not (isinstance(box_px, (list, tuple)) and len(box_px) == 4 and all(isinstance(v, (int, float)) for v in box_px)):
        return full('bad_box')
    x1, y1, x2, y2 = box_px
    x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return full('empty_box')
    if (x2 - x1) > MAX_BOX_FRAC * w or (y2 - y1) > MAX_BOX_FRAC * h:
        return full('box_too_large')
    side = max(max(x2 - x1, y2 - y1) * (1 + 2 * PAD_FRAC), MIN_CROP_PX)
    side = min(side, w, h)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x0 = min(max(cx - side / 2, 0), w - side)  # shift (not shrink) so the window stays inside the image
    y0 = min(max(cy - side / 2, 0), h - side)
    out = min(FULL_SIDE, max(MIN_OUT_SIDE, round(side / QWEN_PATCH) * QWEN_PATCH))
    return Window(x0, y0, x0 + side, y0 + side, out, out)


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


def _selfcheck():
    import random
    rng = random.Random(0)
    for _ in range(2000):
        bx = rng.uniform(0, 900)
        by = rng.uniform(0, 900)
        box = [bx, by, bx + rng.uniform(5, 300), by + rng.uniform(5, 300)]
        win = crop_window(box, (960, 960))
        assert win.out_w % QWEN_PATCH == 0 and win.out_h % QWEN_PATCH == 0, win
        assert 0 <= win.x0 and win.x1 <= 960 + 1e-6 and 0 <= win.y0 and win.y1 <= 960 + 1e-6, win
        x, y = rng.uniform(win.x0, win.x1), rng.uniform(win.y0, win.y1)
        back = win.to_original(*win.to_window(x, y))
        assert abs(back[0] - x) < 1e-6 and abs(back[1] - y) < 1e-6
    f = full_window((960, 960))
    assert (f.out_w, f.out_h) == (952, 952) and abs(f.to_original(476, 476)[0] - 480) < 1e-9
    assert crop_window([0, 0, 900, 900], (960, 960)).fallback == 'box_too_large'
    assert crop_window([10, 10, 10, 10], (960, 960)).fallback == 'empty_box'
    assert crop_window(None, (960, 960)).fallback == 'bad_box'
    # pixel-level: a marker drawn at a known original pixel is found at the mapped crop pixel
    img = Image.new('RGB', (960, 960))
    img.putpixel((500, 400), (255, 255, 255))
    win = crop_window([450, 350, 550, 450], (960, 960))
    px, py = win.to_window(500.5, 400.5)
    assert win.render(img).getpixel((min(int(px), win.out_w - 1), min(int(py), win.out_h - 1))) != (0, 0, 0)
    print('crop self-check ok')


if __name__ == '__main__':
    _selfcheck()
