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


def build_edit_prompt(instruction):
    """Free-text edit instruction -> a prompt for editing an uploaded source image."""
    return (
        f"<<<image_1>>> is the source image. Apply this edit: {instruction.strip()} "
        "Keep everything else in the image (subject identity, composition, jewellery, "
        "outfit) unchanged except for the requested edit."
    )
