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

from multimolecule.metrics.rna.secondary_structure import topology
from tests.metrics.rna.secondary_structure.utils import context_from_dot_bracket, context_from_pred_target


@pytest.mark.parametrize(
    ("structure", "matches"),
    [
        pytest.param("....", 1, id="external-loop"),
        pytest.param("([)(])", 8, id="three-stems-three-helices-two-edges"),
    ],
)
def test_identical_topologies(structure: str, matches: int) -> None:
    context = context_from_dot_bracket(structure)
    torch.testing.assert_close(context.topology_confusion, torch.tensor([[0.0, 0.0], [0.0, matches]]))
    assert topology.topology_precision(context) == 1
    assert topology.topology_recall(context) == 1
    assert topology.topology_f1(context) == 1
    assert topology.topology_ged(context) == 0


def test_missing_crossing_partner() -> None:
    context = context_from_pred_target("((..))..", "(([[))]]", "A" * 8)
    # Only the retained stem and its helix match. The prediction adds two loops and their edges.
    torch.testing.assert_close(context.topology_confusion, torch.tensor([[0.0, 4.0], [2.0, 2.0]]))
    assert topology.topology_precision(context) == pytest.approx(1 / 3)
    assert topology.topology_recall(context) == pytest.approx(1 / 2)
    assert topology.topology_f1(context) == pytest.approx(2 / 5)
    assert topology.topology_ged(context) > 0
