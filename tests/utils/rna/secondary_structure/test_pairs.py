# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule
#
# This file is part of MultiMolecule.
#
# MultiMolecule is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.
#
# MultiMolecule is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# For additional terms and clarifications, please refer to our License FAQ at:
# <https://multimolecule.danling.org/about/license-faq>.

from __future__ import annotations

import numpy as np
import pytest
import torch

from multimolecule.utils.rna.secondary_structure import pairs as pairs_utils
from tests.utils.rna.secondary_structure.conftest import as_list, as_tuple_list, make_indices, make_pairs


class TestPairMap:
    @pytest.mark.parametrize("pairs", [np.array([1, 2, 3]), [(0, 1, 2)], [(0, 2), (0, 3)], [(0, 2), (3, 2)]])
    def test_invalid_pairs(self, pairs) -> None:
        with pytest.raises(ValueError):
            pairs_utils.PairMap(pairs)

    def test_mapping(self) -> None:
        pairs = pairs_utils.PairMap([(0, 3), (1, 2)])
        assert 0 in pairs
        assert pairs[0] == 3
        assert dict(pairs.items()) == {0: 3, 1: 2, 2: 1, 3: 0}
        assert set(pairs) == set(pairs.keys()) == {0, 1, 2, 3}
        assert pairs.get(10, -1) == -1
        assert pairs.copy().pairs == [(0, 3), (1, 2)]
        assert pairs.to_list() == [3, 2, 1, 0]

    def test_loop_link(self) -> None:
        pairs = pairs_utils.PairMap([(3, 4)])
        assert pairs.is_loop_linked(2, 5)
        assert not pairs.is_loop_linked(0, 0)

    def test_empty(self) -> None:
        pairs = pairs_utils.PairMap([])
        assert pairs.pairs == []
        assert pairs.segments == []
        assert pairs.to_list() == []

    def test_length(self) -> None:
        pairs = pairs_utils.PairMap([(0, 2)], length=4)
        assert pairs.to_list() == [2, -1, 0, -1]
        with pytest.raises(ValueError):
            pairs_utils.PairMap([(0, 2)], length=2)
        with pytest.raises(ValueError):
            pairs.to_list(length=2)

    def test_crossing_segments(self) -> None:
        pairs = [(0, 6), (1, 5), (2, 8), (3, 7)]
        segments = pairs_utils.PairMap(pairs).segments
        assert segments == [[(0, 6), (1, 5)], [(2, 8), (3, 7)]]
        assert as_tuple_list(pairs_utils.segment_arrays_to_pairs(segments)) == pairs


@pytest.mark.parametrize(
    "pairs, expected",
    [
        pytest.param([[3, 1], [1, 3], [2, 0]], [(0, 2), (1, 3)], id="unsorted_with_swaps"),
        pytest.param([[0, 2], [0, 2], [1, 3]], [(0, 2), (1, 3)], id="duplicate_pairs"),
        pytest.param([[0, 2], [1, 3]], [(0, 2), (1, 3)], id="already_sorted"),
    ],
)
def test_normalize_pairs_consistency(backend: str, pairs, expected) -> None:
    normalized = pairs_utils.normalize_pairs(make_pairs(pairs, backend))
    assert as_tuple_list(normalized) == expected


def test_normalize_pairs_empty(backend: str) -> None:
    normalized = pairs_utils.normalize_pairs(make_pairs([], backend))
    if backend == "list":
        assert normalized == []
    else:
        assert normalized.shape == (0, 2)


@pytest.mark.parametrize("func", [pairs_utils.normalize_pairs, pairs_utils.sort_pairs])
def test_invalid_pair_shape(func, backend: str) -> None:
    pairs = make_indices([1, 2, 3], backend)
    with pytest.raises(ValueError):
        func(pairs)


def test_sort_pairs_consistency(backend: str) -> None:
    pairs = make_pairs([[2, 5], [0, 1], [2, 3]], backend)
    sorted_pairs = pairs_utils.sort_pairs(pairs)
    assert as_tuple_list(sorted_pairs) == [(0, 1), (2, 3), (2, 5)]


@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.uint16])
def test_sort_narrow_pairs(dtype) -> None:
    pairs = torch.tensor([[12, 13], [0, 1], [12, 14], [12, 13], [15, 16]], dtype=dtype)
    result = pairs_utils.sort_pairs(pairs)
    assert result.dtype == dtype
    assert result.tolist() == [[0, 1], [12, 13], [12, 13], [12, 14], [15, 16]]


def test_sort_pairs_empty(backend: str) -> None:
    sorted_pairs = pairs_utils.sort_pairs(make_pairs([], backend))
    if backend == "list":
        assert sorted_pairs == []
    else:
        assert sorted_pairs.shape == (0, 2)


def test_stem_roundtrip(backend: str) -> None:
    pairs = [(0, 4), (1, 3), (6, 9), (7, 8)]
    segments = pairs_utils.pairs_to_stem_segment_arrays(make_pairs(pairs, backend))
    assert tuple(map(as_list, segments)) == ([0, 6], [4, 9], [2, 2])
    assert as_tuple_list(pairs_utils.segment_arrays_to_pairs(segments)) == pairs


def test_gapped_stem(backend: str) -> None:
    pairs = make_pairs([(0, 7), (1, 6), (3, 4)], backend)
    stem = pairs_utils.pairs_to_stem_segment_arrays(pairs)
    assert tuple(map(as_list, stem)) == ([0], [7], [3])
    helices = pairs_utils.pairs_to_helix_segment_arrays(pairs)
    assert tuple(map(as_list, helices)) == ([0, 3], [7, 4], [2, 1])


@pytest.mark.parametrize("pairs", [[(0, 7), (1, 6), (3, 4)], [(2, 20), (3, 17), (4, 16), (5, 15)]])
def test_bulged_duplex_roundtrip(backend: str, pairs) -> None:
    segments = pairs_utils.pairs_to_duplex_segment_arrays(make_pairs(pairs, backend))
    assert as_list(segments[2]) == [0]
    assert as_list(segments[3]) == [len(pairs)]
    assert as_tuple_list(pairs_utils.segment_arrays_to_pairs(segments)) == pairs


@pytest.mark.parametrize(
    "convert, count",
    [
        (pairs_utils.pairs_to_stem_segment_arrays, 3),
        (pairs_utils.pairs_to_helix_segment_arrays, 3),
        (pairs_utils.pairs_to_duplex_segment_arrays, 4),
    ],
)
def test_empty_segments(backend: str, convert, count: int) -> None:
    segments = convert(make_pairs([], backend))
    assert len(segments) == count
    if backend == "list":
        assert segments == ([],) * count
    else:
        assert all(part.shape == (0,) for part in segments)
    assert pairs_utils.segment_arrays_to_pairs(segments).shape == (0, 2)


@pytest.mark.parametrize(
    "pairs",
    [np.array([1, 2, 3]), np.array([[0, 1, 2]]), [1, 2, 3], [(0, 1, 2)]],
    ids=["numpy_1d", "numpy_2d_bad", "list_1d", "list_2d_bad"],
)
def test_pairs_to_stem_segment_arrays_shape_errors(pairs) -> None:
    with pytest.raises(ValueError):
        pairs_utils.pairs_to_stem_segment_arrays(pairs)


@pytest.mark.parametrize(
    "mask, expected",
    [
        ([1], [(4, 6)]),
        (np.array([1]), [(4, 6)]),
        ([True, False], [(0, 3), (1, 2)]),
        (np.array([True, False]), [(0, 3), (1, 2)]),
    ],
)
def test_segment_list_mask(mask, expected) -> None:
    segments = [[(0, 3), (1, 2)], [(4, 6)]]
    assert as_tuple_list(pairs_utils.segment_arrays_to_pairs(segments, mask=mask)) == expected


def test_segment_arrays_to_pairs_mask_type_error() -> None:
    segments = [[(0, 1)]]
    with pytest.raises(TypeError):
        pairs_utils.segment_arrays_to_pairs(segments, mask="bad", empty=np.empty((0, 2), dtype=int))


def test_segment_arrays_to_pairs_torch_mask_filters() -> None:
    pairs = make_pairs([(0, 4), (1, 3), (6, 9), (7, 8)], "torch")
    segments = pairs_utils.pairs_to_stem_segment_arrays(pairs)
    mask = torch.tensor([True, False])
    out = pairs_utils.segment_arrays_to_pairs(segments, mask=mask)
    assert as_tuple_list(out) == [(0, 4), (1, 3)]


@pytest.mark.parametrize("backend", ["list", "numpy", "torch"], ids=["list", "numpy", "torch"])
def test_pairs_to_helix_segment_arrays_basic(backend: str) -> None:
    pairs_data = [(0, 5), (1, 4), (3, 8)]
    pairs = make_pairs(pairs_data, backend)
    start_i, start_j, lengths = pairs_utils.pairs_to_helix_segment_arrays(pairs)
    assert as_list(start_i) == [0, 3]
    assert as_list(start_j) == [5, 8]
    assert as_list(lengths) == [2, 1]


def test_pairs_to_helix_segment_arrays_errors() -> None:
    with pytest.raises(ValueError):
        pairs_utils.pairs_to_helix_segment_arrays(np.array([1, 2, 3]))
    with pytest.raises(ValueError):
        pairs_utils.pairs_to_helix_segment_arrays([[1, 2, 3]])
    with pytest.raises(TypeError):
        pairs_utils.pairs_to_helix_segment_arrays(object())


def test_self_pair_excluded(backend: str) -> None:
    segments = pairs_utils.pairs_to_duplex_segment_arrays(make_pairs([(2, 2)], backend))
    assert all(len(part) == 0 for part in segments)


@pytest.mark.parametrize(
    "mask, expected",
    [([1], [(3, 7)]), ([True, False], [(0, 5), (1, 4)]), (np.array([0]), [(0, 5), (1, 4)])],
)
def test_duplex_mask(backend: str, mask, expected) -> None:
    segments = pairs_utils.pairs_to_duplex_segment_arrays(make_pairs([(0, 5), (1, 4), (3, 7)], backend))
    assert as_tuple_list(pairs_utils.segment_arrays_to_pairs(segments, mask=mask)) == expected


def test_segment_list_to_pairs_empty_and_sorted() -> None:
    empty = pairs_utils.segment_list_to_pairs([], np.empty((0, 2), dtype=int))
    assert empty.shape == (0, 2)
    empty2 = pairs_utils.segment_list_to_pairs([[]], np.empty((0, 2), dtype=int))
    assert empty2.shape == (0, 2)

    segments = [[(2, 5), (3, 4)], [(0, 7)]]
    out = pairs_utils.segment_list_to_pairs(segments, np.empty((0, 2), dtype=int))
    assert as_tuple_list(out) == [(0, 7), (2, 5), (3, 4)]


def test_stem_segment_arrays_to_stem_segment_list_skips_zero() -> None:
    start_i = np.array([0, 3], dtype=int)
    start_j = np.array([5, 8], dtype=int)
    lengths = np.array([0, 2], dtype=int)
    segments = pairs_utils.stem_segment_arrays_to_stem_segment_list(start_i, start_j, lengths, tier=2)
    assert len(segments) == 1
    assert segments[0].start_5p == 3
    assert segments[0].tier == 2


def test_segment_arrays_to_pairs_tuple_type_errors() -> None:
    with pytest.raises(TypeError):
        pairs_utils.segment_arrays_to_pairs((object(), object(), object()), empty=np.empty((0, 2), dtype=int))
    with pytest.raises(TypeError):
        pairs_utils.segment_arrays_to_pairs((object(), object(), object(), object()), empty=np.empty((0, 2), dtype=int))


def test_pairs_to_stem_segment_arrays_type_error() -> None:
    with pytest.raises(TypeError):
        pairs_utils.pairs_to_stem_segment_arrays(object())


def test_normalize_pairs_list_empty_tuple() -> None:
    assert pairs_utils.normalize_pairs([()]) == []


def test_normalize_pairs_torch_sorted_and_duplicates() -> None:
    pairs = torch.tensor([[0, 3], [1, 2]], dtype=torch.long)
    assert torch.equal(pairs_utils.normalize_pairs(pairs), pairs)

    pairs_dups = torch.tensor([[0, 3], [0, 3], [1, 2]], dtype=torch.long)
    assert as_tuple_list(pairs_utils.normalize_pairs(pairs_dups)) == [(0, 3), (1, 2)]


def test_normalize_pairs_type_error() -> None:
    with pytest.raises(TypeError):
        pairs_utils.normalize_pairs(object())


def test_segment_arrays_to_pairs_torch_mask_indices_and_numpy_bool() -> None:
    pairs = make_pairs([(0, 4), (1, 3), (6, 9), (7, 8)], "torch")
    segments = pairs_utils.pairs_to_stem_segment_arrays(pairs)
    out = pairs_utils.segment_arrays_to_pairs(segments, mask=torch.tensor([1], dtype=torch.long))
    assert as_tuple_list(out) == [(6, 9), (7, 8)]

    out_bool = pairs_utils.segment_arrays_to_pairs(segments, mask=np.array([True, False]))
    assert as_tuple_list(out_bool) == [(0, 4), (1, 3)]


def test_segment_arrays_to_pairs_numpy_mask_variants() -> None:
    pairs_np = np.array([[0, 4], [1, 3], [6, 9], [7, 8]], dtype=int)
    segments = pairs_utils.pairs_to_stem_segment_arrays(pairs_np)
    out_bool = pairs_utils.segment_arrays_to_pairs(segments, mask=[True, False])
    assert as_tuple_list(out_bool) == [(0, 4), (1, 3)]

    out_idx = pairs_utils.segment_arrays_to_pairs(segments, mask=[1])
    assert as_tuple_list(out_idx) == [(6, 9), (7, 8)]


def test_segment_arrays_to_pairs_list_tuple_defaults() -> None:
    out = pairs_utils.segment_arrays_to_pairs(([0], [3], [2]))
    assert as_tuple_list(out) == [(0, 3), (1, 2)]

    pair_i, pair_j, seg_start, seg_len = pairs_utils.pairs_to_duplex_segment_arrays([(0, 5), (1, 4)])
    out_duplex = pairs_utils.segment_arrays_to_pairs((pair_i, pair_j, seg_start, seg_len))
    assert as_tuple_list(out_duplex) == [(0, 5), (1, 4)]


@pytest.mark.parametrize(
    "convert", [pairs_utils.pairs_to_stem_segment_arrays, pairs_utils.pairs_to_duplex_segment_arrays]
)
def test_empty_selection(convert, backend: str) -> None:
    pairs = make_pairs([(0, 4), (1, 3), (6, 9), (7, 8)], backend)
    out = pairs_utils.segment_arrays_to_pairs(convert(pairs), mask=[False, False])
    assert out.shape == (0, 2)


def test_empty_list_selection() -> None:
    segments_list = [[(0, 3)], [(5, 6)]]
    out = pairs_utils.segment_arrays_to_pairs(segments_list, mask=[False, False])
    assert out.shape == (0, 2)


def test_segment_arrays_to_pairs_zero_lengths() -> None:
    start_i = np.array([0], dtype=int)
    start_j = np.array([3], dtype=int)
    lengths = np.array([0], dtype=int)
    out = pairs_utils.segment_arrays_to_pairs((start_i, start_j, lengths))
    assert out.shape == (0, 2)

    pair_i = np.array([0], dtype=int)
    pair_j = np.array([3], dtype=int)
    seg_start = np.array([0], dtype=int)
    seg_len = np.array([0], dtype=int)
    out = pairs_utils.segment_arrays_to_pairs((pair_i, pair_j, seg_start, seg_len))
    assert out.shape == (0, 2)


@pytest.mark.parametrize("pairs", [torch.tensor([1, 2, 3]), np.array([[1, 2, 3]]), [1, 2, 3]])
def test_pair_conversion_shape(pairs) -> None:
    with pytest.raises(ValueError):
        pairs_utils.ensure_pairs_np(pairs)


def test_pair_conversion(backend: str) -> None:
    pairs = make_pairs([(1, 2)], backend)
    assert pairs_utils.ensure_pairs_list(pairs) == [(1, 2)]
    assert pairs_utils.ensure_pairs_np(pairs).tolist() == [[1, 2]]
    empty = make_pairs([], backend)
    assert pairs_utils.ensure_pairs_list(empty) == []
    assert pairs_utils.ensure_pairs_np(empty).shape == (0, 2)


def test_invalid_duplex() -> None:
    with pytest.raises(TypeError):
        pairs_utils.pairs_to_duplex_segment_arrays(object())
    with pytest.raises(ValueError):
        pairs_utils.pairs_to_duplex_segment_arrays(np.array([1, 2, 3]))
    with pytest.raises(ValueError):
        pairs_utils.pairs_to_duplex_segment_arrays([[1, 2, 3]])
    with pytest.raises(ValueError):
        pairs_utils.segment_arrays_to_pairs((np.array([0], dtype=int),), empty=np.empty((0, 2), dtype=int))
