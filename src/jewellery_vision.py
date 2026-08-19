"""Vision helper: asks Claude to look at a jewellery reference photo and describe it,
so the description can be dropped straight into a Kling image-generation prompt."""
import base64
import json
import os

import anthropic

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(PROJECT_DIR, ".env")

_MEDIA_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
}

_MODEL = "claude-opus-5"


def load_anthropic_key():
    with open(ENV_PATH) as f:
        for line in f:
            line = line.strip()
            if line.startswith("ANTHROPIC_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("ANTHROPIC_API_KEY not found in .env")


def guess_media_type(filename):
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return _MEDIA_TYPES.get(ext, "image/png")


def analyze_jewellery(image_bytes, media_type, allowed_kinds, api_key=None):
    """Ask Claude to identify a single jewellery piece in a reference photo.

    Returns {"kind": one of allowed_kinds, "description": short design phrase}.
    """
    client = anthropic.Anthropic(api_key=api_key or load_anthropic_key())
    b64 = base64.standard_b64encode(image_bytes).decode("utf-8")

    instruction = (
        "This photo shows a single piece of jewellery, isolated on its own (not worn by "
        "anyone). Identify what it is and describe it for use in an AI image-generation "
        "prompt: the metal color, the stone type/color, and the overall design style — "
        "e.g. 'diamond flower-cluster, thin delicate gold chain'. Keep the description "
        "under 15 words, written so it can be dropped directly into the sentence "
        "'<<<image_1>>> is {description}'. Do not include the word 'jewellery' or restate "
        "the kind."
    )

    response = client.messages.create(
        model=_MODEL,
        max_tokens=300,
        output_config={
            "effort": "low",
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": allowed_kinds},
                        "description": {"type": "string"},
                    },
                    "required": ["kind", "description"],
                    "additionalProperties": False,
                },
            },
        },
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": b64,
                        },
                    },
                    {"type": "text", "text": instruction},
                ],
            }
        ],
    )

    text = next(b.text for b in response.content if b.type == "text")
    result = json.loads(text)
    return {"kind": result["kind"], "description": result["description"].strip()}


def filter_valid_indices(indices, num_references):
    """Drop any index that isn't a valid, in-range reference position, and dedupe while
    preserving first-seen order. `indices` is untrusted (may come straight from a model
    response), `num_references` is the count of references available for this turn —
    valid positions are 1..num_references inclusive."""
    seen = set()
    valid = []
    for i in indices:
        if isinstance(i, bool) or not isinstance(i, int):
            continue
        if 1 <= i <= num_references and i not in seen:
            seen.add(i)
            valid.append(i)
    return valid


def decide_reattachment(instruction, references, api_key=None):
    """Ask Claude whether a chat-turn edit instruction implies pulling one or more of the
    original jewellery reference photos back in as extra context, based only on their
    already-captured text metadata (kind, description, placement) — no image pixels involved.

    `references`: list of {index, kind, description, placement} for the original jewellery
    photos (index is the reference's stable 1-based position).

    Returns {"indices": [int, ...], "note": short human-readable string}. `indices` may
    contain hallucinated/out-of-range values and should be passed through
    `filter_valid_indices` before use.
    """
    client = anthropic.Anthropic(api_key=api_key or load_anthropic_key())

    ref_lines = []
    for ref in references:
        desc = ref["description"] or "(no description)"
        ref_lines.append(f"{ref['index']}. {ref['kind']} — {desc}, placement: {ref['placement']}")

    instruction_text = (
        "You are deciding, for one follow-up edit instruction in a jewellery-photo editing "
        "chat, whether any of the original jewellery reference photos should be reattached as "
        "extra context for this edit, in addition to the current image (which is always "
        "included regardless of your answer).\n\n"
        "Reference photos:\n" + "\n".join(ref_lines) + "\n\n"
        f"New instruction: \"{instruction.strip()}\"\n\n"
        "Return the indices of any reference photos that should be reattached because the "
        "instruction implies a specific jewellery design/detail shown in that photo (e.g. "
        "\"match the earrings to the reference more closely\" implies the earrings reference). "
        "If the instruction doesn't need a jewellery reference (e.g. a pose, lighting, "
        "expression, or background change), return an empty list.\n"
        "Also return a short note (under 15 words) telling the user what will be used this "
        "turn, e.g. 'Using your earring reference photo + the current image' or "
        "'Using only the current image'."
    )

    response = client.messages.create(
        model=_MODEL,
        max_tokens=300,
        output_config={
            "effort": "low",
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "indices": {"type": "array", "items": {"type": "integer"}},
                        "note": {"type": "string"},
                    },
                    "required": ["indices", "note"],
                    "additionalProperties": False,
                },
            },
        },
        messages=[{"role": "user", "content": instruction_text}],
    )

    text = next(b.text for b in response.content if b.type == "text")
    result = json.loads(text)
    return {"indices": result["indices"], "note": result["note"].strip()}
