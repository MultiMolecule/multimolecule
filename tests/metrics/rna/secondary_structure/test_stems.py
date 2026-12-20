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

import pytest
import torch

from multimolecule.metrics.rna.secondary_structure import RnaSecondaryStructureContext, stems
from multimolecule.utils.rna.secondary_structure import StemEdge, StemEdgeType, dot_bracket_to_contact_map
from tests.metrics.rna.secondary_structure.utils import (
    assert_precision_recall_curve_contract,
    context_from_dot_bracket,
    context_from_pred_target,
)


class TestBulgedStem:
    @pytest.mark.parametrize("pred", ["(.(.....))", "((.....).)"], ids=["5p", "3p"])
    def test_pair_overlap(self, pred: str) -> None:
        context = context_from_pred_target(pred, "((......))", "A" * 10)
        # Only the outer pair is shared.
        assert stems.stem_pairs_confusion(context).tolist() == [[0, 1], [1, 1]]
        assert stems.stem_pairs_f1(context).item() == pytest.approx(0.5)

    @pytest.mark.parametrize("score", [True, 0.85], ids=["boolean", "probability"])
    def test_curve_threshold(self, score: float | bool) -> None:
        target = torch.as_tensor(dot_bracket_to_contact_map("(.(.....))"))
        context = RnaSecondaryStructureContext(target * score, target, "A" * 10)
        _, _, thresholds = stems.stem_precision_recall_curve(context)
        assert thresholds.tolist() == pytest.approx([float(score)])

    def test_disjoint_stems(self) -> None:
        context = context_from_pred_target("(.(.....))", ".(......).", "A" * 10)
        assert stems.stem_f1(context).item() == 0.0


def test_stem_edge_adjacency() -> None:
    edges = [
        StemEdge(0, 1, 5, 6, StemEdgeType.START_START, tier=0),
        (1, 0, StemEdgeType.START_STOP),
    ]
    adjacency = stems.stem_edge_adjacency_by_type(edges, stem_count=2)
    assert adjacency[0][StemEdgeType.START_START] == {1}
    assert adjacency[1][StemEdgeType.START_STOP] == {0}


@pytest.mark.parametrize("edge", [(-1, 0, StemEdgeType.START_START), (0, 2, StemEdgeType.START_START), (0, 1, 999)])
def test_invalid_stem_edge(edge) -> None:
    with pytest.raises(ValueError):
        stems.stem_edge_adjacency_by_type([edge], stem_count=2)


@pytest.mark.parametrize(
    ("pred", "target", "expected"),
    [
        ("......", "......", [[0, 0], [0, 0]]),
        ("......", "((..))", [[0, 0], [2, 0]]),
        ("((..))", "......", [[0, 2], [0, 0]]),
        ("((..))", "((..))", [[0, 0], [0, 2]]),
    ],
)
def test_stem_pair_counts(pred, target, expected) -> None:
    context = context_from_pred_target(pred, target, "A" * 6)
    torch.testing.assert_close(stems.stem_pairs_confusion(context), torch.tensor(expected, dtype=torch.float32))


def test_partial_stem_overlap() -> None:
    context = context_from_pred_target("((..))(...)", "(....).....", "A" * 11)
    # One of two stems matches, but only one of three predicted pairs is correct.
    torch.testing.assert_close(stems.stem_confusion(context), torch.tensor([[0.0, 1.0], [0.0, 1.0]]))
    assert stems.stem_precision(context) == pytest.approx(1 / 2)
    assert stems.stem_recall(context) == 1
    assert stems.stem_f1(context) == pytest.approx(2 / 3)
    torch.testing.assert_close(stems.stem_pairs_confusion(context), torch.tensor([[0.0, 2.0], [0.0, 1.0]]))
    assert stems.stem_pairs_precision(context) == pytest.approx(1 / 3)
    assert stems.stem_pairs_recall(context) == 1
    assert stems.stem_pairs_f1(context) == pytest.approx(1 / 2)


@pytest.mark.parametrize("structure", ["......", "((..))"])
def test_stem_default_dtype(structure: str) -> None:
    context = context_from_dot_bracket(structure)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        assert stems.stem_confusion(context).dtype == torch.float64
        assert stems.stem_f1(context).dtype == torch.float64
    finally:
        torch.set_default_dtype(previous)


def test_ranked_stem_candidates() -> None:
    target = torch.as_tensor(dot_bracket_to_contact_map("((..))........"))
    scores = target.double() * 0.9
    scores[0, 3] = scores[3, 0] = 0.1  # Competes with the higher-scoring (0, 5) pair.
    scores[1, 4] = scores[4, 1] = 0.8000000001
    scores[6, 11] = scores[11, 6] = 0.9
    scores[7, 10] = scores[10, 7] = 0.8
    scores[12, 13] = scores[13, 12] = 1.0  # A singleton cannot form a candidate.
    context = RnaSecondaryStructureContext(scores, target, "A" * 14)
    precision, recall, thresholds = stems.stem_precision_recall_curve(context)
    assert thresholds.tolist() == [0.8, 0.8000000001]
    assert precision.tolist() == pytest.approx([0.5, 1, 1])
    assert recall.tolist() == pytest.approx([1, 1, 0])


@pytest.mark.parametrize(
    ("dot_bracket", "sequence"),
    [
        pytest.param("(([[))]]", "ACGAUGUC", id="positive"),
        pytest.param("....", "AAAA", id="empty"),
    ],
)
def test_stem_precision_recall_curve_contract(dot_bracket: str, sequence: str) -> None:
    context = context_from_dot_bracket(dot_bracket, sequence=sequence)
    assert_precision_recall_curve_contract(stems.stem_precision_recall_curve(context))
