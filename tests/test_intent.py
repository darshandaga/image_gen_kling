"""Unit tests for the pure correction-validation and -application logic (no network calls)."""
from src.intent import apply_corrections, filter_valid_corrections

NECKLACE = {"index": 1, "kind": "Necklace / Pendant", "description": "diamond flower-cluster",
            "placement": "around her neck", "bytes": b"necklace-bytes"}
EARRINGS = {"index": 2, "kind": "Earrings (pair)", "description": "gold hoops",
            "placement": "on both ears", "bytes": b"earrings-bytes"}

ITEMS = [NECKLACE, EARRINGS]


def test_filter_valid_corrections_passes_through_valid_correction():
    corrections = [{"index": 2, "kind": "Bracelet", "description": "thin gold chain"}]
    assert filter_valid_corrections(corrections, 2) == corrections


def test_filter_valid_corrections_drops_out_of_range_index():
    corrections = [{"index": 5, "kind": "Bracelet", "description": ""}]
    assert filter_valid_corrections(corrections, 2) == []


def test_filter_valid_corrections_drops_unrecognized_kind():
    corrections = [{"index": 1, "kind": "Not A Real Kind", "description": ""}]
    assert filter_valid_corrections(corrections, 2) == []


def test_filter_valid_corrections_dedupes_by_index_keeping_first():
    corrections = [
        {"index": 1, "kind": "Bracelet", "description": "first"},
        {"index": 1, "kind": "Ring", "description": "second"},
    ]
    assert filter_valid_corrections(corrections, 2) == [
        {"index": 1, "kind": "Bracelet", "description": "first"},
    ]


def test_filter_valid_corrections_drops_non_dict_and_non_integer_index():
    corrections = ["not a dict", {"index": "1", "kind": "Bracelet", "description": ""}]
    assert filter_valid_corrections(corrections, 2) == []


def test_apply_corrections_updates_kind_description_and_placement():
    corrections = [{"index": 2, "kind": "Bracelet", "description": "thin gold chain"}]
    updated = apply_corrections(ITEMS, corrections)
    assert updated[0] == NECKLACE
    assert updated[1]["kind"] == "Bracelet"
    assert updated[1]["description"] == "thin gold chain"
    assert updated[1]["placement"] == "on her wrist"
    assert updated[1]["bytes"] == b"earrings-bytes"


def test_apply_corrections_leaves_unmentioned_items_unchanged():
    corrections = [{"index": 1, "kind": "Ring", "description": "solitaire"}]
    updated = apply_corrections(ITEMS, corrections)
    assert updated[1] == EARRINGS


def test_apply_corrections_with_no_corrections_is_a_no_op():
    assert apply_corrections(ITEMS, []) == ITEMS
