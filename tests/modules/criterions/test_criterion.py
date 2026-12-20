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


import pytest
import torch
from danling import NestedTensor
from torch.nn import functional as F

from multimolecule.modules.criterions import CRITERIONS, Criterion
from multimolecule.modules.heads.config import HeadConfig


class TestCriterion:
    """Test the generic Criterion class."""

    def test_auto_detect_regression(self):
        """Test auto-detection of regression problem type"""
        config = HeadConfig(num_labels=1, problem_type=None)
        criterion = Criterion(config)

        logits = torch.randn(4, 1)
        labels = torch.randn(4, 1)  # Floating point labels

        loss = criterion(logits, labels)

        torch.testing.assert_close(loss, F.mse_loss(logits, labels))

    def test_auto_detect_binary(self):
        """Test auto-detection of binary problem type"""
        config = HeadConfig(num_labels=1, problem_type=None, loss={"reduction": "sum"})
        criterion = Criterion(config)

        logits = torch.randn(4, 1, dtype=torch.float64)
        labels = torch.tensor([0, 1, 0, -100])

        loss = criterion(logits, labels)

        expected = F.binary_cross_entropy_with_logits(logits[:3, 0], labels[:3].double(), reduction="sum")
        torch.testing.assert_close(loss, expected)

    def test_auto_detect_multilabel(self):
        """Test auto-detection of multilabel problem type"""
        config = HeadConfig(num_labels=5, problem_type=None)
        criterion = Criterion(config)

        logits = torch.randn(4, 5, dtype=torch.bfloat16)
        labels = torch.zeros(4, 5, dtype=torch.long)

        loss = criterion(logits, labels)

        torch.testing.assert_close(loss, F.multilabel_soft_margin_loss(logits, labels.bfloat16()))

    def test_auto_detect_multiclass(self):
        """Test auto-detection of multiclass problem type"""
        config = HeadConfig(num_labels=5, problem_type=None)
        criterion = Criterion(config)

        logits = torch.randn(4, 5)
        labels = torch.tensor([0, 1, 1, 0])

        loss = criterion(logits, labels)

        torch.testing.assert_close(loss, F.cross_entropy(logits, labels))

    def test_none_labels(self):
        """Test that None labels return None loss"""
        config = HeadConfig(num_labels=5, problem_type="multiclass")
        criterion = Criterion(config)

        logits = torch.randn(4, 5)
        loss = criterion(logits, None)

        assert loss is None

    def test_invalid_problem_type(self):
        """Test that invalid problem_type raises ValueError"""
        config = HeadConfig(num_labels=5, problem_type="invalid_type")
        criterion = Criterion(config)

        logits = torch.randn(4, 5)
        labels = torch.randint(0, 5, (4,))

        with pytest.raises(ValueError):
            criterion(logits, labels)

    def test_explicit_criterion_overrides_problem_type(self):
        config = HeadConfig(num_labels=1, problem_type="regression", criterion="rmse")

        criterion = CRITERIONS.build(config)

        logits = torch.tensor([[1.0], [3.0]])
        labels = torch.zeros_like(logits)
        torch.testing.assert_close(criterion(logits, labels), F.mse_loss(logits, labels).sqrt())

    @pytest.mark.parametrize(
        "problem_type, num_labels, ignored",
        [("binary", 1, -100), ("multiclass", 5, -100), ("multilabel", 3, -100), ("regression", 1, float("nan"))],
    )
    def test_all_ignored(self, problem_type, num_labels, ignored):
        criterion = Criterion(HeadConfig(problem_type=problem_type, num_labels=num_labels))
        logits = torch.randn(4, num_labels, requires_grad=True)
        shape = (4,) if problem_type == "multiclass" else logits.shape
        labels = torch.full(shape, ignored, dtype=torch.float if problem_type == "regression" else torch.long)

        loss = criterion(logits, labels)
        torch.testing.assert_close(loss, torch.tensor(0.0))
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    @pytest.mark.parametrize(
        "problem_type, num_labels, loss_fn",
        [
            ("binary", 1, F.binary_cross_entropy_with_logits),
            ("multiclass", 5, F.cross_entropy),
            ("multilabel", 3, F.multilabel_soft_margin_loss),
            ("regression", 2, F.mse_loss),
        ],
    )
    @pytest.mark.parametrize("nested", [True, False])
    def test_token_loss(self, problem_type, num_labels, loss_fn, nested):
        criterion = Criterion(HeadConfig(problem_type=problem_type, num_labels=num_labels))
        logits = torch.randn(2, 4, num_labels)
        if problem_type == "multiclass":
            labels = torch.randint(num_labels, (2, 4))
        else:
            labels = torch.randint(2, logits.shape).float()

        if nested:
            labels[0, 0] = float("nan") if problem_type == "regression" else -100
            labels[1, 2:] = 0
            valid = torch.tensor([[False, True, True, True], [True, True, False, False]])
            expected = loss_fn(logits[valid], labels[valid])
            logits = NestedTensor([logits[0], logits[1, :2]])
        else:
            expected = loss_fn(logits.flatten(0, 1), labels.flatten(0, 1))
        torch.testing.assert_close(criterion(logits, labels), expected)
