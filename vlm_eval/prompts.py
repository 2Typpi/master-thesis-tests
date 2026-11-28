"""Prompt benchmark suite P1-P6 and the JSON system wrapper (verbatim from the evaluation plan)."""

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


def build_prompt(prompt_id: str, color: str | None = None) -> tuple[str, str]:
    """(prompt text with [COLOR] resolved, full wrapped prompt)."""
    text = PROMPTS[prompt_id]['text']
    if prompt_id in COLOR_PROMPTS:
        assert color, f'{prompt_id} needs a colour'
        text = text.replace('[COLOR]', color)
    return text, WRAPPER.replace('{INSERT_PROMPT_P1_TO_P6}', text)
