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

from multimolecule.modules.criterions import CrossEntropyLoss
from multimolecule.modules.heads.config import HeadConfig


class TestCrossEntropyLoss:
    """Test CrossEntropyLoss (multiclass classification)."""

    @pytest.fixture
    def criterion(self):
        return CrossEntropyLoss(HeadConfig(num_labels=5, problem_type="multiclass"))

    @pytest.mark.parametrize("shape", [(1,), (4,), (2, 10)])
    def test_input_shapes(self, criterion, shape):
        logits = torch.randn((*shape, 5))
        labels = torch.randint(5, shape)
        expected = F.cross_entropy(logits.reshape(-1, 5), labels.reshape(-1))

        torch.testing.assert_close(criterion(logits, labels), expected)

    def test_strided_tokens(self, criterion):
        logits = torch.randn(3, 2, 5)
        labels = torch.randint(5, (3, 2))
        expected = F.cross_entropy(logits.transpose(1, 2), labels)
        torch.testing.assert_close(criterion(logits.transpose(0, 1), labels.T), expected)

    def test_nested_tensor(self, criterion):
        logits = [torch.randn(n, 5, requires_grad=True) for n in (5, 3)]
        labels = [torch.randint(0, 5, (n,)) for n in (5, 3)]

        loss = criterion(NestedTensor(logits), NestedTensor(labels))
        reference = F.cross_entropy(torch.cat(logits), torch.cat(labels))
        torch.testing.assert_close(loss, reference)
        gradients = torch.autograd.grad(loss, logits)
        expected = torch.autograd.grad(reference, logits)
        for gradient, expected_gradient in zip(gradients, expected):
            torch.testing.assert_close(gradient, expected_gradient)

    def test_ignore_index(self):
        criterion = CrossEntropyLoss(HeadConfig(num_labels=5, problem_type="multiclass", loss={"ignore_index": -7}))
        logits = torch.randn(2, 3, 5)
        labels = torch.tensor([[0, 1, 2], [-7, -7, -7]])

        expected = F.cross_entropy(logits[0], labels[0])
        torch.testing.assert_close(criterion(logits, labels), expected)
