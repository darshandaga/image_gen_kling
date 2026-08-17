"""Unit tests for the reattachment index-validation guard (pure function, no API calls)."""
from src.jewellery_vision import filter_valid_indices


def test_filter_valid_indices_passes_through_valid_indices():
    assert filter_valid_indices([1, 2, 3], 3) == [1, 2, 3]


def test_filter_valid_indices_drops_out_of_range_indices():
    assert filter_valid_indices([0, 1, 4, 99], 3) == [1]


def test_filter_valid_indices_drops_non_integer_values():
    assert filter_valid_indices([1, "2", 2.5, None, True, 3], 3) == [1, 3]


def test_filter_valid_indices_dedupes_preserving_first_occurrence_order():
    assert filter_valid_indices([2, 1, 2, 3, 1], 3) == [2, 1, 3]


def test_filter_valid_indices_empty_input():
    assert filter_valid_indices([], 3) == []


def test_filter_valid_indices_no_references_available():
    assert filter_valid_indices([1, 2], 0) == []
