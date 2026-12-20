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

from multimolecule.metrics.rna.secondary_structure import paired


def test_paired_nucleotides(noncanonical_context) -> None:
    # Predicted paired sites {1, 2, 3, 4}, reference {0, 1, 4, 5}.
    confusion = paired.paired_nucleotides_confusion(noncanonical_context)
    torch.testing.assert_close(confusion, torch.tensor([[0, 2], [2, 2]]))
    assert paired.paired_nucleotides_precision(noncanonical_context) == pytest.approx(0.5)
    assert paired.paired_nucleotides_recall(noncanonical_context) == pytest.approx(0.5)
    assert paired.paired_nucleotides_f1(noncanonical_context) == pytest.approx(0.5)
    assert paired.paired_nucleotides_mcc(noncanonical_context) == pytest.approx(-0.5)
