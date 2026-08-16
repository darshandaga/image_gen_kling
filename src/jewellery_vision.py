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
