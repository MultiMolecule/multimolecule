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

import math

import pytest
import torch

from multimolecule.metrics.rna.secondary_structure import functional


@pytest.mark.parametrize("metric", [functional.binary_f1_score, functional.binary_auroc, functional.binary_auprc])
def test_mismatched_shapes(metric) -> None:
    with pytest.raises(ValueError):
        metric(torch.tensor([0.1, 0.2]), torch.tensor([1]))


def test_empty_mcc() -> None:
    empty = torch.empty(0, dtype=torch.int64)
    assert torch.isnan(functional.binary_mcc(empty, empty))


def test_vector_f1() -> None:
    precision = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
    recall = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
    f1 = functional.f1_from_pr(precision, recall)
    assert torch.allclose(f1, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32))


@pytest.mark.parametrize("value", [0.0, 0.5, float("nan")])
@pytest.mark.parametrize("shape", [(), (1,)])
def test_singleton_f1(value: float, shape: tuple[int, ...]) -> None:
    score = torch.full(shape, value)
    torch.testing.assert_close(functional.f1_from_pr(score, score), score, equal_nan=True)


def test_binary_recall_semantics_when_no_positive_targets() -> None:
    # pred_pos > 0, target_pos == 0: recall = 0 (model predicted wrong things)
    preds = torch.tensor([1, 1, 0], dtype=torch.int64)
    targets = torch.zeros((3,), dtype=torch.int64)

    recall = functional.binary_recall(preds, targets)
    assert float(recall.item()) == 0.0

    p, r, f1, mcc = functional.binary_prf_mcc(preds, targets)
    assert float(p.item()) == 0.0
    assert float(r.item()) == 0.0
    assert float(f1.item()) == 0.0

    # pred_pos == 0, target_pos == 0: recall = NaN (no such structure, skip)
    empty_preds = torch.zeros((3,), dtype=torch.int64)
    recall_nan = functional.binary_recall(empty_preds, targets)
    assert math.isnan(float(recall_nan.item()))


def test_binary_auroc_auprc_nan_when_no_positive_targets() -> None:
    scores = torch.tensor([0.9, 0.1, 0.2], dtype=torch.float32)
    targets = torch.zeros((3,), dtype=torch.int64)

    auroc = functional.binary_auroc(scores, targets)
    auprc = functional.binary_auprc(scores, targets)

    assert math.isnan(float(auroc.item()))
    assert math.isnan(float(auprc.item()))
