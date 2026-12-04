"""Florence-2 backend: runs the model locally (transformers) and converts its boxes into the grasp-planner JSON of run_vlm.

Florence-2 takes a task token + short phrase (see prompts.FLORENCE_PROMPTS) and returns boxes without scores or a status.
Mapping into the common result format:
  * no box              -> status "object_not_found"
  * >= 1 box            -> status "grasp"; grasp_point_xy = centre of the SMALLEST box, normalised to 0..1000
  * cable_tangent_deg   -> always null (a box carries no orientation, so P4 cannot be scored on the angle)
  * "non_grasp_query"   -> never produced (Florence-2 cannot refuse; P5 measures exactly that)
All boxes are kept in ``extra['florence']['bboxes_norm1000']``.

Needs (not in the Newton/Warp env): torch, transformers>=4.56 (native Florence2ForConditionalGeneration). The original
``microsoft/Florence-2-*`` checkpoints need ``--trust-remote-code`` plus timm and einops; pin a revision if you do that.
"""
from pathlib import Path

DEFAULT_MODEL = 'florence-community/Florence-2-large'


def box_area(b: list) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def pick_box(norm_boxes: list) -> list | None:
    """The box the grasp point is taken from: the smallest one (the large boxes tend to span the whole cable cluster)."""
    return min(norm_boxes, key=box_area, default=None)


def box_centre(b: list) -> list:
    return [round((b[0] + b[2]) / 2), round((b[1] + b[3]) / 2)]


def boxes_to_result(bboxes: list, labels: list, size: tuple[int, int], phrase: str) -> tuple[dict, dict]:
    """Pixel boxes [x1, y1, x2, y2] -> (parsed JSON in the planner schema, extra info stored with the row)."""
    w, h = size
    norm = [[round(1000 * x1 / w, 1), round(1000 * y1 / h, 1), round(1000 * x2 / w, 1), round(1000 * y2 / h, 1)] for x1, y1, x2, y2 in bboxes]
    extra = {'florence': {'phrase': phrase, 'bboxes_norm1000': norm, 'labels': list(labels)}}
    if not norm:
        return ({'status': 'object_not_found', 'target_object': None, 'grasp_point_xy': None, 'cable_tangent_deg': None,
                 'message': f'Florence-2 returned no box for "{phrase}"'}, extra)
    box = pick_box(norm)
    label = next((lb for lb, b in zip(labels, norm) if b == box), None) or phrase
    return ({'status': 'grasp', 'target_object': label, 'grasp_point_xy': box_centre(box),
             'cable_tangent_deg': None, 'message': f'centre of the smallest of {len(norm)} box(es) for "{phrase}"'}, extra)


class Florence2:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None, trust_remote_code: bool = False,
                 num_beams: int = 3, max_new_tokens: int = 1024):
        try:
            import torch
            from transformers import AutoProcessor
        except ImportError as e:
            raise SystemExit(f'florence2 backend needs torch + transformers>=4.56 ({e}); install them in a separate env, not the mujoco one') from e
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.dtype = torch.float16 if self.device.startswith('cuda') else torch.float32
        if trust_remote_code:
            from transformers import AutoModelForCausalLM as Model
        else:
            try:
                from transformers import Florence2ForConditionalGeneration as Model
            except ImportError as e:
                raise SystemExit('transformers has no native Florence-2 (needs >=4.56): upgrade it, or use --trust-remote-code '
                                 'with microsoft/Florence-2-large (+ timm, einops)') from e
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        self.model = Model.from_pretrained(model_id, torch_dtype=self.dtype, trust_remote_code=trust_remote_code).to(self.device).eval()
        self.num_beams, self.max_new_tokens = num_beams, max_new_tokens

    def ground(self, image_path, task: str, phrase: str) -> tuple[str, list, list, tuple[int, int]]:
        """-> (generated text, pixel boxes, labels, (w, h))."""
        from PIL import Image
        image = Image.open(Path(image_path)).convert('RGB')
        inputs = self.processor(text=task + phrase, images=image, return_tensors='pt').to(self.device, self.dtype)
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, num_beams=self.num_beams, do_sample=False)
        text = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(text, task=task, image_size=image.size)[task]
        return text, parsed.get('bboxes', []), parsed.get('labels', []), image.size
