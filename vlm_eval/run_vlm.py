"""Run every scene of a folder (rgb.png + prompts P1-P6) through a VLM backend and log the answers as JSONL.

Backends: ``openai`` (default; remote/local OpenAI-compatible server, sends the wrapped JSON prompt) and ``florence2`` (runs
Florence-2 locally via transformers, sends the Florence prompt from prompts.FLORENCE_PROMPTS, converts boxes to the same JSON).

    PY=/home/mwuerstle@corp.exxcellent.de/miniconda3/envs/mujoco/bin/python
    $PY -m vlm_eval.run_vlm data/scenes_v1 --base-url http://localhost:8000/v1
    VLM_BASE_URL=https://host/v1 VLM_API_KEY=... VLM_MODEL=qwen $PY -m vlm_eval.run_vlm data/scenes_v1 --workers 4
    $PY -m vlm_eval.run_vlm data/scenes_v1 --backend florence2 [--model florence-community/Florence-2-large] [--device cuda]
    $PY -m vlm_eval.run_vlm data/scenes_v1 --dry-run --limit 3        # no server / model needed

openai endpoint: --base-url > $VLM_BASE_URL > http://localhost:8000/v1 (vLLM, llama.cpp, Ollama, LM Studio, hosted APIs all speak this).
Output: append-only JSONL (one row per scene x prompt, incl. ground truth for later scoring). Re-running resumes: rows that
succeeded are skipped, failed ones are retried. If the server is unreachable the run stops without writing error rows.
"""
import argparse
import base64
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .make_prompt_table import rows_for_scene
from .prompts import build_minimal_prompt

DEFAULT_BASE_URL = 'http://localhost:8000/v1'


def find_scenes(root: Path, indices: list[int] | None) -> list[Path]:
    dirs = sorted(d for d in root.glob('scene_*') if (d / 'DONE').exists())
    if indices is not None:
        dirs = [d for d in dirs if int(d.name.split('_')[1]) in indices]
    return dirs


def parse_json_reply(text: str) -> tuple[dict | None, str | None]:
    """First JSON object in the reply (tolerates ``` fences and surrounding prose)."""
    t = re.sub(r'```(?:json)?', '', text).strip()
    start = t.find('{')
    if start < 0:
        return None, 'no JSON object in reply'
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[start:])
    except json.JSONDecodeError as e:
        return None, f'invalid JSON: {e}'
    return (obj, None) if isinstance(obj, dict) else (None, 'JSON is not an object')


def png_size(path: str) -> tuple[int, int]:
    """(width, height) from the PNG IHDR chunk (no PIL needed)."""
    with open(path, 'rb') as f:
        head = f.read(24)
    return int.from_bytes(head[16:20], 'big'), int.from_bytes(head[20:24], 'big')


def minimal_to_result(parsed: dict | None, size: tuple[int, int]) -> dict:
    """Qwen-native reply ({"point_2d": [x, y]} / {"bbox_2d": [...]}, pixels) -> the planner schema (grasp_point_xy in 0..1000).
    point -> grasp; JSON with a null/absent point -> object_not_found; no JSON at all (prose) -> non_grasp_query."""
    w, h = size
    if isinstance(parsed, dict):
        pt = parsed.get('point_2d')
        box = parsed.get('bbox_2d')
        if not pt and isinstance(box, list) and len(box) == 4:
            pt = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        if isinstance(pt, list) and len(pt) == 2 and all(isinstance(v, (int, float)) for v in pt):
            return {'status': 'grasp', 'target_object': parsed.get('label'), 'cable_tangent_deg': None,
                    'grasp_point_xy': [round(1000 * pt[0] / w, 1), round(1000 * pt[1] / h, 1)], 'point_2d_px': pt,
                    'message': f'point_2d {pt} px of {w}x{h}'}
        return {'status': 'object_not_found', 'target_object': None, 'grasp_point_xy': None, 'cable_tangent_deg': None,
                'message': 'no point returned'}
    return {'status': 'non_grasp_query', 'target_object': None, 'grasp_point_xy': None, 'cable_tangent_deg': None,
            'message': 'reply without JSON'}


def build_payload_bytes(text: str, png: bytes, model: str, max_tokens: int, temperature: float) -> dict:
    b64 = base64.b64encode(png).decode()
    return {'model': model, 'temperature': temperature, 'max_tokens': max_tokens,
            'messages': [{'role': 'user', 'content': [
                {'type': 'text', 'text': text},
                {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{b64}'}}]}]}


def build_payload(row: dict, model: str, max_tokens: int, temperature: float) -> dict:
    return build_payload_bytes(row['wrapped_prompt'], Path(row['image']).read_bytes(), model, max_tokens, temperature)


def pick_model(base_url: str, headers: dict, timeout: float) -> str:
    r = requests.get(f'{base_url}/models', headers=headers, timeout=timeout)
    r.raise_for_status()
    models = [m['id'] for m in r.json().get('data', [])]
    if not models:
        raise RuntimeError(f'{base_url}/models lists no models; pass --model')
    if len(models) > 1:
        print(f'note: server offers {models}; using {models[0]} (pass --model to choose)', file=sys.stderr)
    return models[0]


class BackendUnavailable(Exception):
    """The server cannot be reached at all: stop the run instead of logging an error row per request."""


class OpenAIBackend:
    def __init__(self, base_url: str, api_key: str | None, model: str | None, max_tokens: int, temperature: float, timeout: float):
        self.base_url = base_url.rstrip('/')
        self.headers = {'Authorization': f'Bearer {api_key}'} if api_key else {}
        self.max_tokens, self.temperature, self.timeout = max_tokens, temperature, timeout
        if model is None:
            try:
                model = pick_model(self.base_url, self.headers, 30)
            except requests.RequestException as e:
                sys.exit(f'cannot reach VLM at {self.base_url}: {e}\n(set --base-url / $VLM_BASE_URL, or pass --model to skip discovery)')
        self.model = model
        self.label = f'{self.base_url} model={model}'

    def chat_payload(self, payload: dict) -> str:
        try:
            r = requests.post(f'{self.base_url}/chat/completions', headers=self.headers, timeout=self.timeout, json=payload)
            r.raise_for_status()
        except requests.ConnectionError as e:
            raise BackendUnavailable(f'VLM unreachable at {self.base_url} ({e})') from e
        except requests.HTTPError as e:
            raise RuntimeError(f'{e} {e.response.text[:300] if e.response is not None else ""}'.strip()) from e
        return r.json()['choices'][0]['message']['content'] or ''

    def chat(self, text: str, png: bytes) -> str:
        """One request: prompt text + one PNG -> raw reply (used by the two-stage pipeline)."""
        return self.chat_payload(build_payload_bytes(text, png, self.model, self.max_tokens, self.temperature))

    def query(self, row: dict) -> dict:
        raw = self.chat_payload(build_payload(row, self.model, self.max_tokens, self.temperature))
        parsed, parse_error = parse_json_reply(raw)
        if row.get('prompt_style') == 'minimal':
            parsed, parse_error = minimal_to_result(parsed, png_size(row['image'])), None  # prose / null point are valid answers here
        return {'raw_response': raw, 'parsed': parsed, 'parse_error': parse_error, 'base_url': self.base_url}


class Florence2Backend:
    workers = 1  # one local model instance, not thread-safe

    def __init__(self, model: str | None, device: str | None, trust_remote_code: bool, num_beams: int, max_tokens: int):
        from .florence2 import DEFAULT_MODEL, Florence2
        self.model = model or DEFAULT_MODEL
        self.impl = Florence2(self.model, device, trust_remote_code, num_beams, max_tokens)
        self.label = f'florence2 model={self.model} device={self.impl.device}'

    def query(self, row: dict) -> dict:
        from .florence2 import boxes_to_result
        text, bboxes, labels, size = self.impl.ground(row['image'], row['florence_task'], row['florence_text'])
        parsed, extra = boxes_to_result(bboxes, labels, size, row['florence_text'])
        return {'raw_response': text, 'parsed': parsed, 'parse_error': None, 'device': self.impl.device, **extra}


def load_done(path: Path) -> set[tuple[str, str]]:
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get('error'):
                    done.add((r['scene_id'], r['prompt_id']))
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('scenes_dir', help='folder containing scene_XXX subfolders')
    ap.add_argument('--backend', choices=['openai', 'florence2'], default='openai')
    ap.add_argument('--base-url', default=os.environ.get('VLM_BASE_URL', DEFAULT_BASE_URL), help='openai backend: base URL incl. /v1')
    ap.add_argument('--api-key', default=os.environ.get('VLM_API_KEY'))
    ap.add_argument('--model', default=os.environ.get('VLM_MODEL'), help='openai: default = first model the server lists; florence2: HF model id / local path')
    ap.add_argument('--prompt-style', choices=['wrapped', 'minimal'], default='wrapped',
                    help="openai backend: 'wrapped' = full JSON planner prompt; 'minimal' = one short request in Qwen's point_2d format (results go to <...>__minimal.jsonl)")
    ap.add_argument('--prompts', nargs='*', default=None, help='prompt ids to run, e.g. P1 P2 (default: all)')
    ap.add_argument('--scenes', type=int, nargs='*', default=None, help='scene indices (default: all)')
    ap.add_argument('--limit', type=int, default=None, help='stop after N requests (for smoke tests)')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--max-tokens', type=int, default=1024)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--timeout', type=float, default=300.0, help='seconds per request')
    ap.add_argument('--out', default=None, help='JSONL path (default: vlm_eval/results/<folder>__<model>.jsonl)')
    ap.add_argument('--device', default=None, help='florence2: cuda / cpu (default: cuda if available)')
    ap.add_argument('--num-beams', type=int, default=3, help='florence2')
    ap.add_argument('--trust-remote-code', action='store_true', help='florence2: for the original microsoft/Florence-2-* checkpoints')
    ap.add_argument('--dry-run', action='store_true', help='build requests, print the first one, contact no server')
    a = ap.parse_args()

    root = Path(a.scenes_dir)
    florence = a.backend == 'florence2'

    rows = []
    for d in find_scenes(root, a.scenes):
        rows += [r for r in rows_for_scene(d) if a.prompts is None or r['prompt_id'] in a.prompts]
    if a.prompt_style == 'minimal':
        if florence:
            sys.exit('--prompt-style minimal only applies to the openai backend')
        for r in rows:
            r['prompt_text'], r['wrapped_prompt'] = build_minimal_prompt(r['prompt_id'], r['color'])
            r['prompt_style'] = 'minimal'
    if not rows:
        sys.exit(f'no scenes/prompts found under {root} (needs scene_* folders with a DONE marker)')

    if a.dry_run:
        rows = rows[:a.limit or 3]
        if florence:
            print(f'{len(rows)} requests would run through Florence-2 (locally):')
            for r in rows:
                print(f'  {r["scene_id"]} {r["prompt_id"]}: {r["florence_task"]}{r["florence_text"]}')
        else:
            base = a.base_url.rstrip('/')
            p = build_payload(rows[0], a.model or '<model>', a.max_tokens, a.temperature)
            print(f'{len(rows)} requests would go to {base}/chat/completions; first: {rows[0]["scene_id"]} {rows[0]["prompt_id"]}, '
                  f'payload {len(json.dumps(p)) / 1e3:.0f} kB\n--- prompt ---\n{rows[0]["wrapped_prompt"]}')
        return

    if florence:
        backend = Florence2Backend(a.model, a.device, a.trust_remote_code, a.num_beams, a.max_tokens)
        workers = 1
    else:
        backend = OpenAIBackend(a.base_url, a.api_key, a.model, a.max_tokens, a.temperature, a.timeout)
        workers = a.workers
    out = Path(a.out) if a.out else Path(__file__).parent / 'results' / f'{root.name}__{re.sub(r"[^A-Za-z0-9._-]+", "_", backend.model)}{"__minimal" if a.prompt_style == "minimal" else ""}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)

    done = load_done(out)
    todo = [r for r in rows if (r['scene_id'], r['prompt_id']) not in done]
    n_done = len(rows) - len(todo)
    if a.limit:
        todo = todo[:a.limit]
    print(f'{len(rows)} requests total, {n_done} already done, {len(todo)} to send -> {backend.label}\nwriting {out}', flush=True)

    lock, abort, stats = threading.Lock(), threading.Event(), Counter()
    n = len(todo)

    def work(row: dict):
        if abort.is_set():
            return
        res = {**row, 'backend': a.backend, 'model': backend.model, 'raw_response': None, 'parsed': None, 'parse_error': None, 'error': None}
        t0 = time.time()
        try:
            res.update(backend.query(row))
        except BackendUnavailable as e:
            abort.set()
            print(f'\n{e}; stopping. Re-run to resume.', file=sys.stderr, flush=True)
            return
        except Exception as e:  # HTTP error, timeout, model failure -> recorded, retried on the next run
            res['error'] = f'{type(e).__name__}: {e}'.strip()
        res['latency_s'] = round(time.time() - t0, 2)
        with lock:
            with out.open('a') as f:
                f.write(json.dumps(res) + '\n')
            stats['error' if res['error'] else 'parse_fail' if res['parse_error'] else 'ok'] += 1
            print(f'[{sum(stats.values())}/{n}] {row["scene_id"]} {row["prompt_id"]} {res["latency_s"]}s '
                  f'{res["error"] or res["parse_error"] or (res["parsed"] or {}).get("status")}', flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, todo))
    print(f'done: {dict(stats)} -> {out}')
    if abort.is_set() or stats['error']:
        sys.exit(1)


if __name__ == '__main__':
    main()
