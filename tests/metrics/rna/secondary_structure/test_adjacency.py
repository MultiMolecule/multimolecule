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

from multimolecule.metrics.rna.secondary_structure import adjacency
from tests.metrics.rna.secondary_structure.utils import context_from_pred_target


@pytest.mark.parametrize(
    ("pred", "target", "expected", "precision", "recall", "f1"),
    [
        ("((..))", "((..))", [[0, 0], [0, 1]], 1, 1, 1),
        ("......", "((..))", [[0, 0], [1, 0]], 0, 0, 0),
        # Removing an outer pair preserves both hairpin anchors and adds two external edges.
        ("((..))((....))", "((..)).(....).", [[0, 0], [2, 2]], 1, 1 / 2, 2 / 3),
        ("((..)).(....).", "((..))((....))", [[0, 2], [0, 2]], 1 / 2, 1, 2 / 3),
        # Removing the inner pair changes the second hairpin's anchor.
        ("((..))((....))", "((..))(......)", [[0, 1], [1, 1]], 1 / 2, 1 / 2, 1 / 2),
        # The internal loop touches two helices and the nested hairpin touches one.
        ("((..((...))..))", "((..((...))..))", [[0, 0], [0, 3]], 1, 1, 1),
        # A shared helix cannot rescue edges whose loop lost an anchor.
        ("((..((...))..))", "((...........))", [[0, 3], [1, 0]], 0, 0, 0),
        ("((...........))", "((..((...))..))", [[0, 1], [3, 0]], 0, 0, 0),
        # Only the first hairpin survives when the multiloop loses a branch.
        ("((..((...))..((...))..))", "((..((...))...........))", [[0, 4], [2, 1]], 1 / 5, 1 / 3, 1 / 4),
        ("((.((..)).((..)).))", "((.((..)).((..)).))", [[0, 0], [0, 5]], 1, 1, 1),
    ],
)
def test_loop_helix_edges(pred, target, expected, precision, recall, f1) -> None:
    context = context_from_pred_target(pred, target, sequence="A" * len(pred))
    torch.testing.assert_close(context.loop_helix_edges_confusion, torch.tensor(expected, dtype=torch.float32))
    assert adjacency.loop_helix_edges_precision(context) == pytest.approx(precision)
    assert adjacency.loop_helix_edges_recall(context) == pytest.approx(recall)
    assert adjacency.loop_helix_edges_f1(context) == pytest.approx(f1)


def test_no_edges(pr_empty_context) -> None:
    torch.testing.assert_close(pr_empty_context.loop_helix_edges_confusion, torch.zeros(2, 2))
    assert torch.isnan(adjacency.loop_helix_edges_precision(pr_empty_context))
    assert torch.isnan(adjacency.loop_helix_edges_recall(pr_empty_context))
    assert torch.isnan(adjacency.loop_helix_edges_f1(pr_empty_context))
