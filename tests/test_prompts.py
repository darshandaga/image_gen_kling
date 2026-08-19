"""Unit tests for the pure chat-turn prompt-building logic (no network calls)."""
from src.prompts import (
    build_chat_edit_prompt,
    build_edit_prompt,
    build_item_summary,
    build_turn_context,
    is_skip_phrase,
)

NECKLACE = {"index": 1, "kind": "Necklace / Pendant", "description": "diamond flower-cluster", "placement": "around her neck"}
EARRINGS = {"index": 2, "kind": "Earrings (pair)", "description": "gold hoops", "placement": "on both ears"}
BANGLE = {"index": 3, "kind": "Bangle", "description": "", "placement": "on her wrist"}

REFERENCES = [
    {**NECKLACE, "bytes": b"necklace-bytes"},
    {**EARRINGS, "bytes": b"earrings-bytes"},
    {**BANGLE, "bytes": b"bangle-bytes"},
]


def test_chat_edit_prompt_with_no_references():
    prompt = build_chat_edit_prompt("make her smile")
    assert "<<<image_1>>> is the current version of the image to edit." in prompt
    assert "make her smile" in prompt
    assert "image_2" not in prompt


def test_chat_edit_prompt_with_one_reference():
    prompt = build_chat_edit_prompt("match the necklace to the reference", reference_items=[NECKLACE])
    assert "<<<image_1>>> is diamond flower-cluster — place it around her neck." in prompt
    assert "<<<image_2>>> is the current version of the image to edit." in prompt
    assert "match the necklace to the reference" in prompt


def test_chat_edit_prompt_with_multiple_references_and_no_description():
    # reference_items must already be renumbered to positions 1..N by the caller
    # (build_turn_context does this) — build_chat_edit_prompt itself does not renumber.
    renumbered_earrings = {**EARRINGS, "index": 1}
    renumbered_bangle = {**BANGLE, "index": 2}
    prompt = build_chat_edit_prompt(
        "make the earrings and bangle bigger",
        reference_items=[renumbered_earrings, renumbered_bangle],
    )
    assert "<<<image_1>>> is gold hoops — place it on both ears." in prompt
    assert "<<<image_2>>> is a jewellery piece — place it on her wrist." in prompt
    assert "<<<image_3>>> is the current version of the image to edit." in prompt


def test_turn_context_no_reattachment():
    prompt, images = build_turn_context("make her smile", REFERENCES, [], b"current-bytes")
    assert images == [b"current-bytes"]
    assert "<<<image_1>>> is the current version of the image to edit." in prompt
    assert "necklace" not in prompt.lower()


def test_turn_context_one_reattachment():
    prompt, images = build_turn_context(
        "match the earrings to the reference", REFERENCES, [2], b"current-bytes",
    )
    assert images == [b"earrings-bytes", b"current-bytes"]
    assert "<<<image_1>>> is gold hoops — place it on both ears." in prompt
    assert "<<<image_2>>> is the current version of the image to edit." in prompt


def test_turn_context_multiple_reattachments_preserve_selection_order():
    prompt, images = build_turn_context(
        "match both the earrings and necklace", REFERENCES, [2, 1], b"current-bytes",
    )
    assert images == [b"earrings-bytes", b"necklace-bytes", b"current-bytes"]
    assert "<<<image_1>>> is gold hoops — place it on both ears." in prompt
    assert "<<<image_2>>> is diamond flower-cluster — place it around her neck." in prompt
    assert "<<<image_3>>> is the current version of the image to edit." in prompt


def test_turn_context_ignores_indices_not_present_in_references():
    """build_turn_context trusts its `selected_indices` input is already validated, but should
    still not blow up or fabricate an entry for an index missing from `references`."""
    prompt, images = build_turn_context("edit", REFERENCES, [99], b"current-bytes")
    assert images == [b"current-bytes"]
    assert "image_2" not in prompt


def test_is_skip_phrase_matches_known_phrases_case_and_punctuation_insensitively():
    for text in ["skip", "Skip.", "SURPRISE ME", "none.", "  no  ", "surprise me!"]:
        assert is_skip_phrase(text), text


def test_is_skip_phrase_rejects_a_real_description():
    assert not is_skip_phrase("wearing a deep red silk saree, soft curled hair")


def test_build_edit_prompt_references_source_image_and_instruction():
    prompt = build_edit_prompt("add sunglasses")
    assert "<<<image_1>>> is the source image." in prompt
    assert "add sunglasses" in prompt
    assert "image_2" not in prompt


def test_build_item_summary_lists_each_item_with_description():
    items = [
        {"index": 1, "kind": "Necklace / Pendant", "description": "diamond flower-cluster"},
        {"index": 2, "kind": "Bangle", "description": ""},
    ]
    summary = build_item_summary(items)
    assert "image_1: Necklace / Pendant — diamond flower-cluster" in summary
    assert "image_2: Bangle" in summary
    assert "image_2: Bangle —" not in summary
