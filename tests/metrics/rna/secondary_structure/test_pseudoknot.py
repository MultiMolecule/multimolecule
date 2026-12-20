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

from multimolecule.metrics.rna.secondary_structure import pseudoknot
from tests.metrics.rna.secondary_structure.utils import (
    assert_precision_recall_curve_contract,
    context_from_dot_bracket,
    context_from_pred_target,
)


def test_crossing_metrics_match_numeric_fixture(crossing_miss_context) -> None:
    expected_pair_confusion = torch.tensor([[0.0, 0.0], [2.0, 0.0]], dtype=torch.float32)
    expected_nt_confusion = torch.tensor([[0, 0], [4, 0]], dtype=torch.int64)
    expected_event_confusion = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
    expected_stem_confusion = torch.tensor([[0.0, 0.0], [2.0, 0.0]], dtype=torch.float32)
    device = crossing_miss_context.device

    assert torch.allclose(
        pseudoknot.crossing_pairs_confusion(crossing_miss_context), expected_pair_confusion.to(device)
    )
    assert torch.equal(
        pseudoknot.crossing_nucleotides_confusion(crossing_miss_context), expected_nt_confusion.to(device)
    )
    assert torch.allclose(crossing_miss_context.crossing_events_confusion, expected_event_confusion.to(device))
    assert torch.allclose(crossing_miss_context.crossing_stem_confusion, expected_stem_confusion.to(device))

    assert pseudoknot.crossing_pairs_precision(crossing_miss_context) == pytest.approx(0.0)
    assert pseudoknot.crossing_pairs_recall(crossing_miss_context) == pytest.approx(0.0)
    assert pseudoknot.crossing_pairs_f1(crossing_miss_context) == pytest.approx(0.0)
    assert pseudoknot.crossing_nucleotides_precision(crossing_miss_context) == pytest.approx(0.0)
    assert pseudoknot.crossing_nucleotides_recall(crossing_miss_context) == pytest.approx(0.0)
    assert pseudoknot.crossing_nucleotides_f1(crossing_miss_context) == pytest.approx(0.0)
    assert pseudoknot.crossing_events_precision(crossing_miss_context) == pytest.approx(0.0)
    assert pseudoknot.crossing_events_recall(crossing_miss_context) == pytest.approx(0.0)
    assert pseudoknot.crossing_events_f1(crossing_miss_context) == pytest.approx(0.0)
    assert pseudoknot.crossing_stem_precision(crossing_miss_context) == pytest.approx(0.0)
    assert pseudoknot.crossing_stem_recall(crossing_miss_context) == pytest.approx(0.0)
    assert pseudoknot.crossing_stem_f1(crossing_miss_context) == pytest.approx(0.0)


def test_bulged_crossing_scores() -> None:
    context = context_from_dot_bracket("(.(.[[..)).]]")
    assert pseudoknot.crossing_events_f1(context) == pytest.approx(1.0)
    assert pseudoknot.crossing_stem_f1(context) == pytest.approx(1.0)
    precision, recall, _ = pseudoknot.crossing_events_precision_recall_curve(context)
    assert precision[0] == recall[0] == 1


def test_shared_crossing_stem() -> None:
    context = context_from_dot_bracket("([)(])")
    assert context.crossing_events_confusion.tolist() == [[0, 0], [0, 2]]
    assert context.crossing_stem_confusion.tolist() == [[0, 0], [0, 3]]
    assert pseudoknot.crossing_events_f1(context) == 1


def test_missing_crossing_event() -> None:
    context = context_from_pred_target("([).].", "([)(])", "A" * 6)
    assert context.crossing_events_confusion.tolist() == [[0, 0], [1, 1]]
    assert pseudoknot.crossing_events_precision(context) == 1
    assert pseudoknot.crossing_events_recall(context) == pytest.approx(1 / 2)
    assert pseudoknot.crossing_events_f1(context) == pytest.approx(2 / 3)


def test_crossing_stem_candidates() -> None:
    # Two crossing stems and one nested stem have the same confidence.
    context = context_from_dot_bracket("(([[))]]((..))")
    precision, recall, thresholds = pseudoknot.crossing_stem_precision_recall_curve(context)
    assert thresholds.tolist() == [1]
    assert precision.tolist() == pytest.approx([2 / 3, 1])
    assert recall.tolist() == [1, 0]


@pytest.mark.parametrize(
    "metric",
    [
        pseudoknot.crossing_events_precision_recall_curve,
        pseudoknot.crossing_nucleotides_precision_recall_curve,
        pseudoknot.crossing_pairs_precision_recall_curve,
        pseudoknot.crossing_stem_precision_recall_curve,
    ],
)
@pytest.mark.parametrize(
    ("dot_bracket", "sequence"),
    [
        pytest.param("(([[))]]", "ACGAUGUC", id="positive"),
        pytest.param("....", "AAAA", id="empty"),
        pytest.param(".", "A", id="singleton"),
    ],
)
def test_crossing_precision_recall_curve_contract(metric, dot_bracket: str, sequence: str) -> None:
    context = context_from_dot_bracket(dot_bracket, sequence=sequence)
    assert_precision_recall_curve_contract(metric(context))
