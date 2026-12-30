"""Two-stage VLM grasp point: (1) bounding box of the target on the whole image, (2) the usual point prompt on a zoomed crop of that box.

    PY=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python
    $PY -m vlm_eval.two_stage data/scenes_v2 --base-url http://localhost:11434/v1 --scenes 0 1 2 3 4 --dump /tmp/two_stage_dump
    $PY -m vlm_eval.two_stage data/scenes_v2 --base-url http://localhost:11434/v1          # all scenes, resumable

Every image sent to the VLM has sides that are multiples of 28 (stage 1: the scene resized to 952 px; stage 2: a padded square crop
resized to >= 896 px, because Ollama rescales anything smaller itself: see crop.MIN_OUT_SIDE), so Qwen2.5-VL's absolute coordinates are exact for what it saw. Both answers are mapped back to pixels of the
ORIGINAL image (``crop.Window``); the final point is written as ``parsed.grasp_point_xy`` (0..1000 of the original image), the same
schema as run_vlm, so score_hits / replay_grasps / plot_scores work on the output unchanged. Extra fields per row: ``stage1``
(raw reply, box in original px), ``crop`` (window), ``stage2`` (raw reply, point in crop px). Scores of the box itself: score_boxes.

P5 / P6 go through stage 1 too: reply without JSON -> non_grasp_query, JSON without a box -> object_not_found (stage 2 is skipped).
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

from .crop import Window, crop_window, full_window, png_bytes
from .make_prompt_table import rows_for_scene
from .prompts import build_bbox_prompt, build_minimal_prompt
from .run_vlm import DEFAULT_BASE_URL, BackendUnavailable, OpenAIBackend, find_scenes, load_done, minimal_to_result, parse_json_reply

NO_POINT = {'target_object': None, 'grasp_point_xy': None, 'cable_tangent_deg': None}


def parse_bbox_reply(parsed: dict | None) -> tuple[str, list[float] | None]:
    """Stage-1 reply -> (status, box in the sent image's px). ok = a box; object_not_found = JSON without a box; non_grasp_query = prose."""
    if not isinstance(parsed, dict):
        return 'non_grasp_query', None
    box = parsed.get('bbox_2d')
    if isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
        return 'ok', [float(v) for v in box]
    return 'object_not_found', None


def run_row(row: dict, backend: OpenAIBackend, dump: Path | None) -> dict:
    """Both stages for one (scene, prompt) row -> the fields to merge into the result row."""
    img = Image.open(row['image']).convert('RGB')
    W, H = img.size
    full = full_window(img.size)
    stage1_prompt = build_bbox_prompt(row['prompt_id'], row['color'])
    raw1 = backend.chat(stage1_prompt, png_bytes(full.render(img)))
    parsed1, _ = parse_json_reply(raw1)
    status1, box_sent = parse_bbox_reply(parsed1)
    stage1 = {'prompt': stage1_prompt, 'raw_response': raw1, 'status': status1, 'size_sent': [full.out_w, full.out_h], 'bbox_px': None}
    out = {'stage1': stage1, 'crop': None, 'stage2': None, 'parse_error': None}
    if status1 != 'ok':
        out['parsed'] = {'status': status1, **NO_POINT, 'message': f'stage 1: {status1}'}
        return out

    (x1, y1), (x2, y2) = full.to_original(box_sent[0], box_sent[1]), full.to_original(box_sent[2], box_sent[3])
    stage1['bbox_px'] = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
    win = crop_window(stage1['bbox_px'], img.size)
    out['crop'] = win.as_dict()

    _, stage2_prompt = build_minimal_prompt(row['prompt_id'], row['color'])
    raw2 = backend.chat(stage2_prompt, png_bytes(win.render(img)))
    parsed2, _ = parse_json_reply(raw2)
    res = minimal_to_result(parsed2, (win.out_w, win.out_h))
    out['stage2'] = {'prompt': stage2_prompt, 'raw_response': raw2, 'size_sent': [win.out_w, win.out_h], 'point_crop_px': res.get('point_2d_px')}
    if res.get('point_2d_px'):
        ox, oy = win.to_original(*res['point_2d_px'])
        res['point_2d_px'] = [round(ox, 1), round(oy, 1)]
        res['grasp_point_xy'] = [round(1000 * ox / W, 1), round(1000 * oy / H, 1)]
        res['message'] = f'two-stage: box {stage1["bbox_px"]}, point {res["point_2d_px"]} px of {W}x{H} (original image)'
    out['parsed'] = res
    if dump is not None:
        draw_debug(dump / f'{row["scene_id"]}_{row["prompt_id"]}.png', img, row, stage1['bbox_px'], win, res.get('point_2d_px'), out['stage2']['point_crop_px'])
    return out


def draw_debug(path: Path, img: Image.Image, row: dict, box, win: Window, point, point_crop):
    """Left: original image with the stage-1 box (red), the crop window (yellow), the valid cable(s) from the ground truth (green) and
    the final point (cyan). Right: the crop as the VLM saw it, with the point it returned."""
    gt = json.loads((Path(row['image']).parent / 'gt.json').read_text())
    left = img.copy()
    d = ImageDraw.Draw(left)
    W, H = img.size
    for c in gt['cables']:
        if c['index'] in row['valid_cable_indices']:
            d.line([(x * W / 1000, y * H / 1000) for x, y in c['pixel_polyline_norm1000']], fill=(0, 255, 0), width=2)
    d.rectangle(box, outline=(255, 0, 0), width=2)
    d.rectangle((win.x0, win.y0, win.x1, win.y1), outline=(255, 220, 0), width=2)
    if point:
        d.ellipse((point[0] - 6, point[1] - 6, point[0] + 6, point[1] + 6), outline=(0, 255, 255), width=3)
    right = win.render(img)
    if point_crop:
        ImageDraw.Draw(right).ellipse((point_crop[0] - 6, point_crop[1] - 6, point_crop[0] + 6, point_crop[1] + 6), outline=(0, 255, 255), width=3)
    right = right.resize((H, round(win.out_h * H / win.out_w)))
    canvas = Image.new('RGB', (W + right.width, H))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (W, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('scenes_dir', help='folder containing scene_XXX subfolders')
    ap.add_argument('--base-url', default=os.environ.get('VLM_BASE_URL', DEFAULT_BASE_URL), help='OpenAI-compatible server incl. /v1 (Ollama: http://localhost:11434/v1)')
    ap.add_argument('--api-key', default=os.environ.get('VLM_API_KEY'))
    ap.add_argument('--model', default=os.environ.get('VLM_MODEL'), help='default = first model the server lists')
    ap.add_argument('--prompts', nargs='*', default=None, help='prompt ids to run, e.g. P1 P2 (default: all)')
    ap.add_argument('--scenes', type=int, nargs='*', default=None, help='scene indices (default: all)')
    ap.add_argument('--limit', type=int, default=None, help='stop after N rows (smoke test)')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--max-tokens', type=int, default=1024)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--timeout', type=float, default=300.0, help='seconds per request')
    ap.add_argument('--out', default=None, help='JSONL path (default: vlm_eval/results/<folder>__<model>__twostage.jsonl)')
    ap.add_argument('--dump', default=None, help='folder for debug images (box, crop, GT cable, point), one per row')
    ap.add_argument('--dry-run', action='store_true', help='print the stage-1 prompt of the first rows, contact no server')
    a = ap.parse_args()

    root = Path(a.scenes_dir)
    rows = []
    for d in find_scenes(root, a.scenes):
        rows += [r for r in rows_for_scene(d) if a.prompts is None or r['prompt_id'] in a.prompts]
    if not rows:
        sys.exit(f'no scenes/prompts found under {root} (needs scene_* folders with a DONE marker)')
    for r in rows:
        r['prompt_style'] = 'two_stage'
        r['prompt_text'] = build_bbox_prompt(r['prompt_id'], r['color'])
        r['wrapped_prompt'] = build_minimal_prompt(r['prompt_id'], r['color'])[1]  # the stage-2 prompt; stage 1 is in row['stage1']['prompt']

    if a.dry_run:
        for r in rows[:a.limit or 3]:
            print(f'{r["scene_id"]} {r["prompt_id"]}\n  stage 1: {r["prompt_text"]}\n  stage 2: {r["wrapped_prompt"]}')
        print(f'{len(rows)} rows; stage 1 image {full_window((960, 960)).out_w} px')
        return

    backend = OpenAIBackend(a.base_url, a.api_key, a.model, a.max_tokens, a.temperature, a.timeout)
    out = Path(a.out) if a.out else Path(__file__).parent / 'results' / f'{root.name}__{re.sub(r"[^A-Za-z0-9._-]+", "_", backend.model)}__twostage.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    dump = Path(a.dump) if a.dump else None

    done = load_done(out)
    todo = [r for r in rows if (r['scene_id'], r['prompt_id']) not in done]
    n_done = len(rows) - len(todo)
    if a.limit:
        todo = todo[:a.limit]
    print(f'{len(rows)} rows total, {n_done} already done, {len(todo)} to run (2 requests each) -> {backend.label}\nwriting {out}', flush=True)

    lock, abort, stats = threading.Lock(), threading.Event(), Counter()
    n = len(todo)

    def work(row: dict):
        if abort.is_set():
            return
        res = {**row, 'backend': 'openai', 'model': f'{backend.model}+bbox-crop', 'raw_response': None, 'parsed': None, 'parse_error': None, 'error': None}
        t0 = time.time()
        try:
            res.update(run_row(row, backend, dump))
        except BackendUnavailable as e:
            abort.set()
            print(f'\n{e}; stopping. Re-run to resume.', file=sys.stderr, flush=True)
            return
        except Exception as e:  # HTTP error, timeout -> recorded, retried on the next run
            res['error'] = f'{type(e).__name__}: {e}'.strip()
        res['latency_s'] = round(time.time() - t0, 2)
        with lock:
            with out.open('a') as f:
                f.write(json.dumps(res) + '\n')
            stats['error' if res['error'] else 'ok'] += 1
            crop = res.get('crop') or {}
            print(f'[{sum(stats.values())}/{n}] {row["scene_id"]} {row["prompt_id"]} {res["latency_s"]}s '
                  f'{res["error"] or (res["parsed"] or {}).get("status")}{" (full-image fallback: " + crop["fallback"] + ")" if crop.get("fallback") else ""}', flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print(f'done: {dict(stats)} -> {out}')
    if abort.is_set() or stats['error']:
        sys.exit(1)


if __name__ == '__main__':
    main()
