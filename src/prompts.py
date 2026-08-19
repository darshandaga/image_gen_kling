"""Prompt templates and builders for the jewellery image-generation flows.

Pure text logic, no Streamlit/API dependencies, so it can be tested in isolation.
"""

# Jewellery type -> default placement instruction. These are real, usable prompt
# fragments (not meta-instructions), so if the user never touches them the
# assembled prompt is still coherent and specific.
JEWELLERY_TYPES = {
    "Necklace / Pendant": "around her neck, with the pendant resting just below the collarbone",
    "Earrings (pair)": (
        "on BOTH ears as a matching pair (mirrored left and right) — style her hair so both "
        "earrings stay clearly visible, not hidden behind hair"
    ),
    "Bracelet": "on her wrist",
    "Bangle": "on her wrist, styled as a bangle",
    "Ring": "on her finger",
    "Maang Tikka": "on her forehead parting (maang tikka position)",
    "Nose ring": "on her nose",
    "Anklet": "on her ankle",
    "Other": "on her, in the most natural position for this type of jewellery",
}

# Recognized ways of saying "don't ask me, just decide" to the model-look question — matched
# after lowercasing/stripping so the phrase never gets embedded literally into the prompt.
SKIP_PHRASES = {
    "skip", "surprise me", "surprise", "none", "no", "nope", "nothing", "n/a", "na",
    "whatever", "you decide", "up to you", "your call", "anything",
}


def is_skip_phrase(text):
    """True if `text` is a recognized "let the model decide" reply to the model-look
    question, rather than an actual description to use."""
    return text.strip().lower().strip(".!? ") in SKIP_PHRASES


STYLE_BLOCK = (
    "CRITICAL SCALE REQUIREMENT: keep every jewellery piece at realistic, true-to-life size and "
    "proportion against her face/body — do not enlarge, exaggerate, or stack designs. Match each "
    "piece's exact design, metal color, and stone details to its reference image.\n"
    "LIGHTING: bright, even, soft front-facing beauty/studio lighting with a clean well-lit "
    "background, minimal harsh shadows, like a commercial jewellery advertisement. Sharp focus on "
    "jewellery details, editorial fashion photography style, high detail.\n"
    "FRAMING: head-and-shoulders portrait showing her ENTIRE face and all jewellery clearly, "
    "centered in frame with even margin above the head and below the shoulders."
)


def build_jewellery_lines(items):
    """items: list of {index, kind, description, placement} -> per-item prompt lines."""
    lines = []
    for it in items:
        if it["description"]:
            lines.append(f"<<<image_{it['index']}>>> is {it['description']} — place it {it['placement']}.")
        else:
            lines.append(f"<<<image_{it['index']}>>> is a jewellery piece — place it {it['placement']}.")
    return lines


def build_new_model_prompt(items, model_desc):
    """Jewellery items -> a prompt for generating a brand-new Indian model wearing them."""
    base_line = "A photorealistic beauty portrait of a beautiful Indian woman wearing traditional attire."
    if model_desc.strip():
        base_line += f" She is {model_desc.strip()}."
    base_line += (
        " Warm brown skin, dark hair styled elegantly, rich traditional Indian outfit that "
        "complements the jewellery."
    )
    return "\n".join([base_line] + build_jewellery_lines(items) + [STYLE_BLOCK])


def build_existing_model_prompt(items, model_index):
    """Jewellery items + the index of the user-supplied model photo -> a prompt that keeps
    the model's face/pose/outfit unchanged and only adds the jewellery."""
    model_line = (
        f"<<<image_{model_index}>>> is a photo of a woman. Keep her face, pose, hair, outfit, "
        "background, and lighting exactly the same — do not change her identity or the scene."
    )
    scale_line = (
        "CRITICAL SCALE REQUIREMENT: keep every jewellery piece at realistic, true-to-life size "
        "and proportion — do not enlarge, exaggerate, or stack designs. Match each piece's exact "
        "design, metal color, and stone details to its reference image, and match the jewellery's "
        "lighting and shadows to the lighting already present on the model photo."
    )
    return "\n".join([model_line] + build_jewellery_lines(items) + [scale_line])


def build_chat_edit_prompt(instruction, reference_items=None):
    """Build a chat-turn edit prompt. `reference_items` (if any) are jewellery reference
    photos reattached for this turn only, pre-renumbered to positions 1..len(reference_items);
    the current/latest image is always appended as the final image in that same list. With
    no reference_items, this is a plain single-image edit of the current image."""
    reference_items = reference_items or []
    current_image_index = len(reference_items) + 1
    lines = build_jewellery_lines(reference_items)
    lines.append(
        f"<<<image_{current_image_index}>>> is the current version of the image to edit. "
        f"Apply this edit: {instruction.strip()} "
        "Keep everything else in the image (subject identity, composition, jewellery, "
        "outfit) unchanged except for the requested edit."
    )
    return "\n".join(lines)


def build_turn_context(instruction, references, selected_indices, current_bytes):
    """Assemble a chat turn's prompt + matching image list from the reattachment decision.

    `references`: list of {index, kind, description, placement, bytes} for the original
    jewellery reference photos (stable 1-based `index`, as captured at upload time).
    `selected_indices`: already-validated reference indices to reattach this turn, in the
    order they should appear in the prompt/image list.
    `current_bytes`: the latest image, always appended last.

    Returns (prompt, images_bytes_list) — the image list always matches the prompt's
    <<<image_N>>> references for this turn (reattached references first, current image last).
    """
    by_index = {r["index"]: r for r in references}
    selected = [by_index[i] for i in selected_indices if i in by_index]
    renumbered = [
        {"index": pos + 1, "kind": r["kind"], "description": r["description"], "placement": r["placement"]}
        for pos, r in enumerate(selected)
    ]
    prompt = build_chat_edit_prompt(instruction, reference_items=renumbered)
    images_bytes_list = [r["bytes"] for r in selected] + [current_bytes]
    return prompt, images_bytes_list


def build_item_summary(items):
    """items: list of {index, kind, description} -> a human-readable chat message
    summarizing what was auto-detected, asking the user to confirm or correct it."""
    lines = []
    for it in items:
        line = f"image_{it['index']}: {it['kind']}"
        if it["description"]:
            line += f" — {it['description']}"
        lines.append(line)
    return (
        "Here's what I detected:\n" + "\n".join(lines) +
        "\n\nReply to confirm, or tell me what to correct "
        "(e.g. \"image 2 is actually a bracelet\")."
    )


def build_edit_prompt(instruction):
    """Free-text edit instruction -> a prompt for editing an uploaded source image."""
    return (
        f"<<<image_1>>> is the source image. Apply this edit: {instruction.strip()} "
        "Keep everything else in the image (subject identity, composition, jewellery, "
        "outfit) unchanged except for the requested edit."
    )
