# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule

# This file is part of MultiMolecule.

# MultiMolecule is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# MultiMolecule is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://multimolecule.danling.org/about/license-faq>.


from __future__ import annotations

import string

import numpy as np
import pytest
import torch

from multimolecule.utils.rna.secondary_structure import notations
from tests.utils.rna.secondary_structure.conftest import (
    CROSSING_PAIRS,
    as_list,
    as_numpy,
    as_set,
    as_tuple_list,
    make_pairs,
)


def _count_openers(dot_bracket: str) -> set[str]:
    openers = set("([{<" + string.ascii_uppercase)
    return {ch for ch in dot_bracket if ch in openers}


def test_pairs_to_dot_bracket_minimal_tiers() -> None:
    pairs = np.array([(0, 2), (1, 6), (3, 5), (4, 7)])
    dot_bracket = notations.pairs_to_dot_bracket(pairs, length=8)

    assert len(_count_openers(dot_bracket)) == 2
    got = as_set(notations.dot_bracket_to_pairs(dot_bracket))
    expected = {(0, 2), (1, 6), (3, 5), (4, 7)}
    assert got == expected


def test_dot_bracket_to_pairs_valid() -> None:
    dot_bracket = "A+.(a)_"
    pairs = notations.dot_bracket_to_pairs(dot_bracket)
    assert as_list(pairs) == [[0, 4], [3, 5]]


def test_dot_bracket_to_pairs_empty() -> None:
    empty = notations.dot_bracket_to_pairs("...")
    assert empty.shape == (0, 2)


@pytest.mark.parametrize("dot_bracket", [")", "1", "("])
def test_invalid_dot_bracket(dot_bracket: str) -> None:
    with pytest.raises(ValueError):
        notations.dot_bracket_to_pairs(dot_bracket)


def test_notations_type_errors() -> None:
    with pytest.raises(TypeError):
        notations.pairs_to_contact_map(object())
    with pytest.raises(TypeError):
        notations.contact_map_to_pairs(object())
    with pytest.raises(ValueError):
        notations.contact_map_to_pairs([[0, 1], [1, 0]], matching="exact")


def test_dot_bracket_contact_map_roundtrip() -> None:
    dot = "(())"
    contact_map = notations.dot_bracket_to_contact_map(dot)
    assert contact_map.dtype == bool
    assert notations.contact_map_to_dot_bracket(contact_map) == dot


class TestPairsToContactMap:
    def test_basic(self, backend: str) -> None:
        pairs = make_pairs([(2, 0), (1, 3)], backend)
        contact_map = notations.pairs_to_contact_map(pairs)
        expected = np.array(
            [
                [0, 0, 1, 0],
                [0, 0, 0, 1],
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ],
            dtype=bool,
        )
        assert np.array_equal(as_numpy(contact_map), expected)

    @pytest.mark.parametrize("length, expected", [(None, ""), (2, "..")])
    def test_empty_roundtrip(self, backend: str, length: int | None, expected: str) -> None:
        contacts = notations.pairs_to_contact_map(make_pairs([], backend), length=length)
        if backend == "list":
            assert isinstance(contacts, list)
        else:
            assert contacts.shape == (len(expected), len(expected))
        assert notations.contact_map_to_pairs(contacts).shape == (0, 2)
        assert notations.contact_map_to_dot_bracket(contacts) == expected

    @pytest.mark.parametrize(
        "pairs", [np.array([1, 2, 3]), torch.tensor([1, 2, 3]), [1, 2, 3]], ids=["numpy", "torch", "list"]
    )
    def test_shape_errors(self, pairs) -> None:
        with pytest.raises(ValueError):
            notations.pairs_to_contact_map(pairs)

    def test_self_pairing_error(self, backend: str) -> None:
        pairs = make_pairs([[1, 1], [0, 2]], backend)
        with pytest.raises(ValueError):
            notations.pairs_to_contact_map(pairs, length=3)

    def test_self_pairing_unsafe(self, backend: str) -> None:
        pairs = make_pairs([[1, 1], [0, 2]], backend)
        with pytest.warns(UserWarning):
            contact_map = notations.pairs_to_contact_map(pairs, length=3, unsafe=True)
        assert int(as_numpy(contact_map).sum()) == 2

    def test_self_only(self, backend: str) -> None:
        pairs = make_pairs([[1, 1]], backend)
        with pytest.warns(UserWarning):
            contact_map = notations.pairs_to_contact_map(pairs, unsafe=True)
        contact_map_np = as_numpy(contact_map)
        assert contact_map_np.shape == (2, 2)
        assert int(contact_map_np.sum()) == 0

    def test_out_of_bounds(self, backend: str) -> None:
        pairs = make_pairs([[0, 3]], backend)
        with pytest.raises(ValueError):
            notations.pairs_to_contact_map(pairs, length=3)


class TestContactMapToPairs:
    @pytest.mark.parametrize("dtype", [bool, float])
    def test_pair(self, backend, dtype):
        contacts = np.array([[0, 1], [1, 0]], dtype=dtype)
        if backend == "list":
            contacts = contacts.tolist()
        elif backend == "torch":
            contacts = torch.from_numpy(contacts)
        torch.testing.assert_close(notations.contact_map_to_pairs(contacts), torch.tensor([[0, 1]]))

    @pytest.mark.parametrize("dtype", [bool, float])
    def test_empty(self, array_backend, dtype):
        contacts = np.empty((0, 0), dtype=dtype)
        if array_backend == "torch":
            contacts = torch.from_numpy(contacts)
        torch.testing.assert_close(notations.contact_map_to_pairs(contacts), torch.empty((0, 2), dtype=torch.long))

    @pytest.mark.parametrize(
        "contacts",
        [
            pytest.param([[0, 1, 0], [1, 0, 0]], id="rectangular"),
            pytest.param([[0.0, float("nan")], [float("nan"), 0.0]], id="nan"),
            pytest.param([[0.0, 2.0], [2.0, 0.0]], id="out_of_range"),
        ],
    )
    def test_invalid_map(self, contacts):
        with pytest.raises(ValueError):
            notations.contact_map_to_pairs(contacts)

    @pytest.mark.parametrize(
        "contacts, expected",
        [
            pytest.param([[0, 1], [0, 0]], [[0, 1]], id="upper"),
            pytest.param([[1, 0], [0, 0]], [], id="diagonal"),
            pytest.param([[0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]], [[0, 2], [1, 3]], id="asymmetric"),
            pytest.param([[0.0, 0.8], [0.0, 0.0]], [[0, 1]], id="upper_scores"),
            pytest.param([[1.0, 0.8], [0.8, 0.0]], [[0, 1]], id="diagonal_scores"),
            pytest.param([[0.0, 0.9], [0.1, 0.0]], [[0, 1]], id="asymmetric_scores"),
            pytest.param([[0.0, 0.8, 0.9], [0.8, 0.0, 0.0], [0.9, 0.0, 0.0]], [[0, 2]], id="highest_score"),
        ],
    )
    def test_unsafe(self, contacts, expected):
        with pytest.raises(ValueError):
            notations.contact_map_to_pairs(contacts)
        with pytest.warns(UserWarning):
            pairs = notations.contact_map_to_pairs(contacts, unsafe=True)
        assert pairs.tolist() == expected

    @pytest.mark.parametrize("dtype", [bool, float])
    def test_tied_scores(self, dtype):
        scores = np.array([[0, 0.9, 0.9], [0.9, 0, 0], [0.9, 0, 0]], dtype=dtype)
        with pytest.raises(ValueError):
            notations.contact_map_to_pairs(scores)
        with pytest.warns(UserWarning):
            pairs = notations.contact_map_to_pairs(scores, unsafe=True)
        assert pairs.tolist() in ([[0, 1]], [[0, 2]])

    def test_threshold(self):
        scores = [[0.0, 0.4], [0.4, 0.0]]
        assert notations.contact_map_to_pairs(scores, threshold=0.5).tolist() == []
        assert notations.contact_map_to_pairs(scores, threshold=0.3).tolist() == [[0, 1]]
        with pytest.raises(ValueError):
            notations.contact_map_to_pairs(scores, threshold=1.5)

    @pytest.mark.parametrize("threshold, expected", [(0.57, [[0, 1]]), (0.58, [])])
    def test_asymmetric_logits(self, threshold, expected):
        # The mean probability of the two directed contacts is about 0.575.
        with pytest.warns(UserWarning):
            pairs = notations.contact_map_to_pairs([[0.0, 2.0], [-1.0, 0.0]], unsafe=True, threshold=threshold)
        assert pairs.tolist() == expected

    def test_near_threshold(self):
        scores = [[0.0, 0.4999999], [0.5000002, 0.0]]
        assert notations.contact_map_to_pairs(scores).tolist() == []


class TestContactMatching:
    @pytest.mark.parametrize("matching", ["greedy", "blossom"])
    def test_threshold_roundoff(self, matching: str) -> None:
        scores = torch.tensor([[0.0, 0.0, 0.9], [0.0, 0.0, 0.5], [0.9, 0.4999999, 0.0]])
        with pytest.raises(ValueError):
            notations.contact_map_to_pairs(scores, matching=matching)
        with pytest.warns(UserWarning):
            pairs = notations.contact_map_to_pairs(scores, matching=matching, unsafe=True)
        assert pairs.tolist() == [[0, 2]]

    @pytest.fixture
    def conflicting_contacts(self) -> np.ndarray:
        return np.array(
            [
                [0.0, 0.9, 0.8, 0.0],
                [0.9, 0.0, 0.0, 0.8],
                [0.8, 0.0, 0.0, 0.0],
                [0.0, 0.8, 0.0, 0.0],
            ]
        )

    @pytest.mark.parametrize(
        "device",
        ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
    )
    @pytest.mark.parametrize("dtype", [torch.bool, torch.float32])
    def test_pairs(self, conflicting_contacts: np.ndarray, device: str, dtype: torch.dtype) -> None:
        contact_map = torch.tensor(conflicting_contacts, dtype=dtype, device=device)
        before = contact_map.clone()
        with pytest.warns(UserWarning):
            greedy = notations.contact_map_to_pairs(contact_map, unsafe=True, matching="greedy")
            blossom = notations.contact_map_to_pairs(contact_map, unsafe=True, matching="blossom")
        assert greedy.device == contact_map.device
        assert greedy.dtype == torch.long
        if dtype == torch.bool:
            assert sorted(as_tuple_list(greedy)) in ([(0, 1)], CROSSING_PAIRS)
        else:
            assert greedy.tolist() == [[0, 1]]
        torch.testing.assert_close(blossom, torch.tensor(CROSSING_PAIRS, device=device))
        assert torch.equal(contact_map, before)

    def test_blossom_dot_bracket(self, conflicting_contacts: np.ndarray) -> None:
        with pytest.warns(UserWarning):
            dot_bracket = notations.contact_map_to_dot_bracket(conflicting_contacts, unsafe=True, matching="blossom")
        assert dot_bracket == "([)]"


def test_pairs_to_dot_bracket_roundtrip(backend: str) -> None:
    pairs = make_pairs(CROSSING_PAIRS, backend)
    dot_bracket = notations.pairs_to_dot_bracket(pairs, length=4)
    got = as_set(notations.dot_bracket_to_pairs(dot_bracket))
    assert got == {(0, 2), (1, 3)}


class TestPairsToDotBracket:
    def test_empty(self):
        assert notations.pairs_to_dot_bracket(np.empty((0, 2)), length=3) == "..."

    def test_invalid_shape(self):
        with pytest.raises(ValueError):
            notations.pairs_to_dot_bracket(np.array([1, 2, 3]), length=3)

    @pytest.mark.parametrize(
        "pairs, expected",
        [
            pytest.param([[1, 1]], "...", id="self"),
            pytest.param([[0, 4]], "...", id="out_of_bounds"),
            pytest.param([[0, 3], [0, 2]], "(.).", id="duplicate"),
        ],
    )
    def test_unsafe(self, pairs, expected):
        with pytest.raises(ValueError):
            notations.pairs_to_dot_bracket(pairs, length=len(expected))
        with pytest.warns(UserWarning):
            assert notations.pairs_to_dot_bracket(pairs, length=len(expected), unsafe=True) == expected


def test_bracket_alphabet_exhaustion() -> None:
    # Four punctuation pairs and 26 letter pairs each encode one crossing tier.
    count = 31
    pairs = [(idx, idx + count) for idx in range(count)]
    with pytest.raises(ValueError):
        notations.pairs_to_dot_bracket(pairs, length=count * 2)
    with pytest.warns(UserWarning):
        dot_bracket = notations.pairs_to_dot_bracket(pairs, length=count * 2, unsafe=True)
    recovered = as_set(notations.dot_bracket_to_pairs(dot_bracket))
    assert len(recovered) == count - 1
    assert recovered < set(pairs)
