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

from multimolecule.modules.criterions import MSELoss, RMSELoss
from multimolecule.modules.criterions.generic import loss_terms
from multimolecule.modules.heads.config import HeadConfig


class TestMSELoss:
    """Test MSELoss (regression)."""

    @pytest.fixture
    def config(self):
        return HeadConfig(num_labels=1, problem_type="regression")

    @pytest.fixture
    def criterion(self, config):
        return MSELoss(config)

    @pytest.mark.parametrize("shape", [(4,), (2, 10)])
    @pytest.mark.parametrize("singleton_labels", [True, False])
    def test_input_shapes(self, criterion, shape, singleton_labels):
        logits = torch.randn((*shape, 1))
        labels = torch.randn(shape)
        actual_labels = labels.unsqueeze(-1) if singleton_labels else labels

        torch.testing.assert_close(criterion(logits, actual_labels), F.mse_loss(logits[..., 0], labels))

    def test_multi_output_regression(self):
        """Test regression with multiple outputs (num_labels > 1)"""
        config = HeadConfig(num_labels=3, problem_type="regression")
        criterion = MSELoss(config)

        logits = torch.randn(4, 3)
        labels = torch.randn(4, 3)

        loss = criterion(logits, labels)
        torch.testing.assert_close(loss, F.mse_loss(logits, labels))

    def test_nested_tensor(self, criterion):
        """Test with NestedTensor input"""
        logits = [torch.randn(5, 1), torch.randn(3, 1)]
        labels = [torch.randn(5, 1), torch.randn(3, 1)]

        loss = criterion(NestedTensor(logits), NestedTensor(labels))
        expected = F.mse_loss(torch.cat(logits), torch.cat(labels))
        torch.testing.assert_close(loss, expected)

    def test_custom_loss_params(self):
        """Test with custom loss parameters"""
        config = HeadConfig(num_labels=1, problem_type="regression", loss={"reduction": "sum"})
        criterion = MSELoss(config)

        logits = torch.randn(4, 1)
        labels = torch.randn(4, 1)

        loss = criterion(logits, labels)
        torch.testing.assert_close(loss, F.mse_loss(logits, labels, reduction="sum"))

    def test_ignore_nan(self):
        criterion = MSELoss(HeadConfig(num_labels=1, problem_type="regression"))
        logits = torch.tensor([0.5, 1.2, 3.4, 2.0])
        labels = torch.tensor([0.7, 1.0, float("nan"), float("nan")])

        loss = criterion(logits, labels)

        expected = torch.nn.functional.mse_loss(logits[:2], labels[:2])
        torch.testing.assert_close(loss, expected)

    def test_rmse(self):
        criterion = RMSELoss(HeadConfig(num_labels=1, problem_type="regression"))
        logits = torch.tensor([0.5, 1.2, 3.4])
        labels = torch.tensor([0.7, 1.0, 3.0])

        expected = torch.sqrt(torch.nn.functional.mse_loss(logits, labels))
        torch.testing.assert_close(criterion(logits, labels), expected)
        with loss_terms():
            torch.testing.assert_close(criterion(logits, labels).value(), expected)

    def test_dtype_conversion(self):
        """Test that dtype conversion works correctly"""
        config = HeadConfig(num_labels=1, problem_type="regression")
        criterion = MSELoss(config)

        logits = torch.randn(4, 1).float()
        labels = torch.randn(4, 1).double()

        loss = criterion(logits, labels)
        assert loss is not None
        assert loss.dtype == torch.float32

    def test_gradient_flow(self, criterion):
        """Test that gradients flow correctly"""
        logits = torch.randn(4, 1, requires_grad=True)
        labels = torch.randn(4, 1)

        loss = criterion(logits, labels)
        loss.backward()

        assert logits.grad is not None
        assert not torch.all(logits.grad == 0)

    def test_zero_loss(self, criterion):
        """Test that identical inputs produce near-zero loss"""
        logits = torch.randn(4, 1)
        labels = logits.clone()

        loss = criterion(logits, labels)
        assert loss is not None
        assert loss.item() < 1e-6

    def test_positive_loss(self, criterion):
        """Test that different inputs produce positive loss"""
        logits = torch.randn(4, 1)
        labels = torch.randn(4, 1)

        loss = criterion(logits, labels)
        assert loss is not None
        assert loss.item() >= 0
