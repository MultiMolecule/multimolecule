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

from multimolecule.metrics.rna.secondary_structure import RnaSecondaryStructureContext, pair


@pytest.mark.parametrize("metric", [pair.binary_precision, pair.binary_recall, pair.binary_f1, pair.binary_mcc])
def test_logit_scores(metric) -> None:
    target = torch.zeros((6, 6), dtype=torch.bool)
    target[0, 5] = target[5, 0] = True
    logits = torch.where(target, 0.2, -2.0)
    with pytest.warns(UserWarning):
        context = RnaSecondaryStructureContext(logits, target, "AAAAAA")
    assert metric(context).item() == pytest.approx(1.0)


@pytest.mark.parametrize(
    "metric", [pair.binary_precision, pair.binary_recall, pair.binary_f1, pair.binary_mcc, pair.pair_exact_match]
)
def test_perfect_pairs(perfect_nested_context, metric) -> None:
    value = metric(perfect_nested_context)
    assert value.ndim == 0
    assert value.item() == pytest.approx(1.0)


def test_perfect_pair_error(perfect_nested_context) -> None:
    error = pair.pair_error_rate(perfect_nested_context)
    assert error.ndim == 0
    assert error.item() == 0.0
