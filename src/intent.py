"""Plain-language classification steps used to drive the chat flow: which flow an opening
message or menu reply implies, and whether a reply to the jewellery-item summary confirms it
or corrects specific items. The two `classify_*` functions call Claude (text-only); the rest
are pure and unit-tested without network calls."""
import json

import anthropic

from . import jewellery_vision as jvision
from .prompts import JEWELLERY_TYPES

_MODEL = "claude-opus-5"


def _client(api_key=None):
    return anthropic.Anthropic(api_key=api_key or jvision.load_anthropic_key())


def classify_flow_intent(message, api_key=None):
    """Given a free-text message (the opening chat message, or a reply to the two-choice
    menu), decide which flow it implies. Returns 'flow1', 'flow2', or 'unclear'."""
    client = _client(api_key)
    instruction = (
        "A user is chatting with a jewellery photo-generation assistant that offers two flows:\n"
        "1. Put jewellery on a brand-new, generated Indian model.\n"
        "2. Put jewellery on a specific model photo the user provides themselves.\n\n"
        f"Message: \"{message.strip()}\"\n\n"
        "Decide which flow this message implies, if any. Reply 'flow1' if it clearly means "
        "option 1 (including a literal '1' or phrases like 'new model', 'generate a model'), "
        "'flow2' if it clearly means option 2 (including a literal '2' or phrases like 'my own "
        "photo', 'existing model', 'this photo of her'), or 'unclear' if the message is a "
        "greeting, off-topic, or doesn't clearly pick one of the two."
    )
    response = client.messages.create(
        model=_MODEL,
        max_tokens=50,
        output_config={
            "effort": "low",
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {"flow": {"type": "string", "enum": ["flow1", "flow2", "unclear"]}},
                    "required": ["flow"],
                    "additionalProperties": False,
                },
            },
        },
        messages=[{"role": "user", "content": instruction}],
    )
    text = next(b.text for b in response.content if b.type == "text")
    flow = json.loads(text).get("flow")
    return flow if flow in ("flow1", "flow2") else "unclear"


def classify_model_photo_index(reply, n, api_key=None):
    """Given the user's reply to "which image is the model photo?" (out of `n` images
    attached together in one message, referred to by attachment order), decide which one they
    mean. Returns a 1-based index in range 1..n, or None if the reply doesn't clearly identify
    a single in-range image."""
    client = _client(api_key)
    instruction = (
        f"A user attached {n} images together in one message — a mix of jewellery photos and "
        "exactly one photo of the model who will wear the jewellery — and was asked which "
        f"numbered image (1 through {n}, in attachment order) is the model photo.\n\n"
        f"User's reply: \"{reply.strip()}\"\n\n"
        "Decide which image number they mean (e.g. 'the second one', 'image 3', 'the last "
        "photo'). Return that number, or 0 if the reply doesn't clearly identify a single "
        "image in range."
    )
    response = client.messages.create(
        model=_MODEL,
        max_tokens=20,
        output_config={
            "effort": "low",
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {"index": {"type": "integer"}},
                    "required": ["index"],
                    "additionalProperties": False,
                },
            },
        },
        messages=[{"role": "user", "content": instruction}],
    )
    text = next(b.text for b in response.content if b.type == "text")
    idx = json.loads(text).get("index")
    return idx if isinstance(idx, int) and not isinstance(idx, bool) and 1 <= idx <= n else None


def classify_variation_pick(reply, n, api_key=None):
    """Given the user's reply after `n` generated image variations were presented (numbered 1
    through n in presentation order) and asked to pick one to continue refining, decide which
    one they mean. Returns a 1-based index in range 1..n, or None if the reply doesn't clearly
    pick a single in-range variation (e.g. it's an unrelated instruction or question)."""
    client = _client(api_key)
    instruction = (
        f"A user was shown {n} generated image variations, numbered 1 through {n} in the order "
        "they were presented, and asked to pick one to continue refining.\n\n"
        f"User's reply: \"{reply.strip()}\"\n\n"
        "Decide which variation number they mean (e.g. 'pick variation 1', 'the second one', "
        "'I like #3', 'go with the last one'). Return that number, or 0 if the reply doesn't "
        "clearly pick a single variation in range — for example if it's an unrelated question "
        "or a request to change something rather than a pick."
    )
    response = client.messages.create(
        model=_MODEL,
        max_tokens=20,
        output_config={
            "effort": "low",
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {"index": {"type": "integer"}},
                    "required": ["index"],
                    "additionalProperties": False,
                },
            },
        },
        messages=[{"role": "user", "content": instruction}],
    )
    text = next(b.text for b in response.content if b.type == "text")
    idx = json.loads(text).get("index")
    return idx if isinstance(idx, int) and not isinstance(idx, bool) and 1 <= idx <= n else None


def classify_item_confirmation(reply, items, api_key=None):
    """Given the user's reply to the jewellery-item summary and the current working item
    list ({index, kind, description}), decide whether the reply confirms the list as-is or
    corrects one or more items.

    Returns {"confirmed": bool, "corrections": [{"index", "kind", "description"}, ...]}.
    Each correction gives the item's full corrected state (existing values carried over for
    anything the reply didn't mention), so callers can just overwrite by index. `confirmed`
    is only True when there are no corrections and the reply is a plain confirmation.
    """
    client = _client(api_key)
    allowed_kinds = list(JEWELLERY_TYPES.keys())
    item_lines = [
        f"{it['index']}. {it['kind']} — {it['description'] or '(no description)'}" for it in items
    ]
    instruction = (
        "A user was shown a summary of auto-detected jewellery items and asked to confirm or "
        "correct it before generation proceeds.\n\nCurrent items:\n" + "\n".join(item_lines) +
        f"\n\nUser's reply: \"{reply.strip()}\"\n\n"
        "Decide: does this reply correct one or more items (e.g. 'image 2 is actually a "
        "bracelet', 'the first one is earrings not a necklace')? For every item it corrects, "
        "output its index, the corrected kind (must be exactly one of: "
        f"{', '.join(allowed_kinds)}), and the corrected description — if the reply doesn't "
        "give a new description for that item, repeat back its existing description "
        "unchanged. If the reply is a plain confirmation with no corrections (e.g. 'yes', "
        "'looks good', 'confirm', 'correct'), set confirmed to true and return an empty "
        "corrections list. If the reply is ambiguous — neither a clear confirmation nor a "
        "clear correction — set confirmed to false and return an empty corrections list."
    )
    response = client.messages.create(
        model=_MODEL,
        max_tokens=500,
        output_config={
            "effort": "low",
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "confirmed": {"type": "boolean"},
                        "corrections": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "index": {"type": "integer"},
                                    "kind": {"type": "string", "enum": allowed_kinds},
                                    "description": {"type": "string"},
                                },
                                "required": ["index", "kind", "description"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": ["confirmed", "corrections"],
                    "additionalProperties": False,
                },
            },
        },
        messages=[{"role": "user", "content": instruction}],
    )
    text = next(b.text for b in response.content if b.type == "text")
    result = json.loads(text)
    corrections = result.get("corrections") or []
    return {
        "confirmed": bool(result.get("confirmed")) and not corrections,
        "corrections": corrections,
    }


def filter_valid_corrections(corrections, num_items):
    """Drop any correction with an out-of-range/hallucinated index or an unrecognized kind,
    and dedupe by index while preserving first-seen order. `corrections` is untrusted (may
    come straight from a model response); `num_items` is the count of working items —
    valid positions are 1..num_items inclusive."""
    allowed_kinds = set(JEWELLERY_TYPES.keys())
    seen = set()
    valid = []
    for c in corrections:
        if not isinstance(c, dict):
            continue
        idx = c.get("index")
        kind = c.get("kind")
        if isinstance(idx, bool) or not isinstance(idx, int):
            continue
        if not (1 <= idx <= num_items):
            continue
        if kind not in allowed_kinds:
            continue
        if idx in seen:
            continue
        seen.add(idx)
        valid.append({"index": idx, "kind": kind, "description": (c.get("description") or "").strip()})
    return valid


def apply_corrections(items, corrections):
    """Apply already-validated {index, kind, description} corrections onto the working item
    list, recomputing each corrected item's placement default for its (possibly new) kind.
    Returns a new list; items not mentioned in `corrections` are left unchanged."""
    by_index = {c["index"]: c for c in corrections}
    updated = []
    for item in items:
        c = by_index.get(item["index"])
        if c is None:
            updated.append(item)
        else:
            updated.append({
                **item,
                "kind": c["kind"],
                "description": c["description"],
                "placement": JEWELLERY_TYPES[c["kind"]],
            })
    return updated
