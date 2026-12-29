"""Parsing helpers for model output. Generic text handling, not part of the method: what the
prompts ask for and how a response is scored stay in the notebook."""

import json
import re


def parse_json_block(text):
    """The first {...} block in a model response, parsed, or None. Models wrap their JSON in prose
    or fences often enough that a bare json.loads on the whole response is unreliable; this pulls
    the outermost brace span and tolerates a parse failure by returning None rather than raising,
    so one malformed response never takes a batch down."""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None
