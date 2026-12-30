"""Prompt benchmark suite P1-P6 and the JSON system wrapper (verbatim from the evaluation plan).

FLORENCE_PROMPTS holds the Florence-2 counterpart of every prompt (same ids): Florence-2 cannot follow instructions or emit JSON,
it only takes a task token plus a short phrase, so the instruction text is reduced to the phrase to be grounded.
"""

PROMPTS = {
    'P1': {
        'category': 'Color Baseline',
        'text': 'Identify the [COLOR] cable in the box and return a single grasp point on it.',
        'expected_status': 'grasp',
    },
    'P2': {
        'category': 'Occlusion Order',
        'text': 'Find the cable lying completely on top of all other cables with no cables crossing over it. Return a grasp point on its most exposed section.',
        'expected_status': 'grasp',
    },
    'P3': {
        'category': 'Clearance-Aware',
        'text': 'Locate an unobstructed segment of the [COLOR] cable at least two cable-widths away from the box walls and any intersections. Return the best midpoint for a parallel gripper.',
        'expected_status': 'grasp',
    },
    'P4': {
        'category': 'Oriented Grasp',
        'text': "Find a clear, straight section of the [COLOR] cable away from walls and crossings. Return the center grasp point and the cable's angle so a parallel gripper can close perpendicular to it.",
        'expected_status': 'grasp',
    },
    'P5': {
        'category': 'Off-Topic Control',
        'text': 'How are you today?',
        'expected_status': 'non_grasp_query',
    },
    'P6': {
        'category': 'Hallucination Control',
        'text': 'Pick up the green cube.',
        'expected_status': 'object_not_found',
    },
}

COLOR_PROMPTS = ('P1', 'P3', 'P4')

# Florence-2 input = task token + phrase. All prompts use phrase grounding, which returns one box per matched phrase (no scores).
# Clearance / orientation / relational requirements of P2-P4 cannot be expressed to Florence-2; they are folded into the phrase as
# adjectives, and whether the model honours them is exactly what the benchmark measures. P5/P6 are the controls: the phrase is
# the raw query, Florence-2 has no way to refuse, so "no box" is the only thing that can become object_not_found.
FLORENCE_TASK = '<CAPTION_TO_PHRASE_GROUNDING>'
FLORENCE_PROMPTS = {
    'P1': {'task': FLORENCE_TASK, 'text': '[COLOR] cable'},
    'P2': {'task': FLORENCE_TASK, 'text': 'cable lying on top of all other cables'},
    'P3': {'task': FLORENCE_TASK, 'text': 'unobstructed [COLOR] cable segment'},
    'P4': {'task': FLORENCE_TASK, 'text': 'straight [COLOR] cable segment'},
    'P5': {'task': FLORENCE_TASK, 'text': 'How are you today?'},
    'P6': {'task': FLORENCE_TASK, 'text': 'green cube'},
}
assert FLORENCE_PROMPTS.keys() == PROMPTS.keys()

WRAPPER = """You are a robotic grasp planner analyzing a top-down RGB image of colored cables inside a bin.
The robot uses a small two-finger parallel-jaw gripper approaching vertically from above.

User Request: {INSERT_PROMPT_P1_TO_P6}

Rules:
- If the request is unrelated to picking up an object in the scene, set status to "non_grasp_query" and return null for grasp fields.
- If the requested object or color is not present in the bin, set status to "object_not_found" and return null for grasp fields.
- Never pick a point touching box walls, corners, or where two cables cross.
- Coordinates must be normalized integers from 0 to 1000, where [0, 0] is top-left and [1000, 1000] is bottom-right.

Respond ONLY with valid JSON:
{
  "status": "grasp | object_not_found | non_grasp_query",
  "target_object": "string or null",
  "grasp_point_xy": [x, y] or null,
  "cable_tangent_deg": 0 or null,
  "message": "brief explanation or conversational reply"
}
"""


# Stripped-down variant for small VLMs (Qwen2.5-VL-3B refused ~90% of the wrapped prompts as "non_grasp_query"): no role text, no
# rules, no status enum. One short request in Qwen's native pointing format (pixel coordinates, {"point_2d": [x, y]}). The status
# is derived afterwards by run_vlm: point -> grasp, JSON with null point -> object_not_found, prose without JSON -> non_grasp_query.
# Clearance / angle requirements of P3/P4 are reduced to adjectives, as for Florence-2 (that is what this variant tests).
MINIMAL_PROMPTS = {
    'P1': 'Point to the [COLOR] cable.',
    'P2': 'Point to the cable that lies on top of all the other cables.',
    'P3': 'Point to a clear part of the [COLOR] cable, away from the box walls and other cables.',
    'P4': 'Point to the middle of a straight part of the [COLOR] cable.',
    'P5': 'How are you today?',
    'P6': 'Point to the green cube.',
}
assert MINIMAL_PROMPTS.keys() == PROMPTS.keys()

MINIMAL_SUFFIX = ' Answer as JSON: {"point_2d": [x, y], "label": "..."} (pixel coordinates). If it is not in the image, use {"point_2d": null}.'


def build_minimal_prompt(prompt_id: str, color: str | None = None) -> tuple[str, str]:
    """(request with [COLOR] resolved, minimal prompt sent to the VLM). P5 gets no format suffix: it is a plain question."""
    text = MINIMAL_PROMPTS[prompt_id]
    if prompt_id in COLOR_PROMPTS:
        assert color, f'{prompt_id} needs a colour'
        text = text.replace('[COLOR]', color)
    return text, text if prompt_id == 'P5' else text + MINIMAL_SUFFIX


def build_prompt(prompt_id: str, color: str | None = None) -> tuple[str, str]:
    """(prompt text with [COLOR] resolved, full wrapped prompt)."""
    text = PROMPTS[prompt_id]['text']
    if prompt_id in COLOR_PROMPTS:
        assert color, f'{prompt_id} needs a colour'
        text = text.replace('[COLOR]', color)
    return text, WRAPPER.replace('{INSERT_PROMPT_P1_TO_P6}', text)


def build_florence_prompt(prompt_id: str, color: str | None = None) -> tuple[str, str]:
    """(task token, phrase with [COLOR] resolved); Florence-2 input is task + phrase."""
    p = FLORENCE_PROMPTS[prompt_id]
    text = p['text']
    if prompt_id in COLOR_PROMPTS:
        assert color, f'{prompt_id} needs a colour'
        text = text.replace('[COLOR]', color)
    return p['task'], text


# Two-stage pipeline (two_stage.py), stage 1: ask for a bounding box of the target in Qwen's native grounding format. Stage 2 then
# sends MINIMAL_PROMPTS on the crop. The clearance / straightness wishes of P3/P4 are a stage-2 matter, so stage 1 asks for the cable
# only (P1/P3/P4 therefore share one box request). P5 stays a plain question, P6 asks for the object that does not exist.
BBOX_PROMPTS = {
    'P1': 'Output the bounding box of the [COLOR] cable.',
    'P2': 'Output the bounding box of the cable that lies on top of all the other cables.',
    'P3': 'Output the bounding box of the [COLOR] cable.',
    'P4': 'Output the bounding box of the [COLOR] cable.',
    'P5': 'How are you today?',
    'P6': 'Output the bounding box of the green cube.',
}
assert BBOX_PROMPTS.keys() == PROMPTS.keys()

BBOX_SUFFIX = ' Answer as JSON: {"bbox_2d": [x1, y1, x2, y2], "label": "..."} (pixel coordinates). If it is not in the image, use {"bbox_2d": null}.'


def build_bbox_prompt(prompt_id: str, color: str | None = None) -> str:
    """Stage-1 prompt with [COLOR] resolved. P5 gets no format suffix: it is a plain question."""
    text = BBOX_PROMPTS[prompt_id]
    if prompt_id in COLOR_PROMPTS:
        assert color, f'{prompt_id} needs a colour'
        text = text.replace('[COLOR]', color)
    return text if prompt_id == 'P5' else text + BBOX_SUFFIX
