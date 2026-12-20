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

from __future__ import annotations

import pytest
import torch
from danling import NestedTensor

from multimolecule.modules.layers import SymmetricConv2d, SymmetricConvTranspose2d


@pytest.mark.parametrize("conv", [SymmetricConv2d, SymmetricConvTranspose2d])
def test_symmetry(conv):
    layer = conv(4, 2, kernel_size=3, padding=1)
    output = layer(torch.randn(2, 4, 5, 5))
    assert output.shape == (2, 2, 5, 5)
    torch.testing.assert_close(output, output.transpose(-1, -2))


def test_transpose_output_size():
    layer = SymmetricConvTranspose2d(4, 2, kernel_size=2, stride=2)
    output = layer(torch.randn(2, 4, 3, 3), output_size=[7, 7])
    assert output.shape == (2, 2, 7, 7)
    torch.testing.assert_close(output, output.transpose(-1, -2))


@pytest.mark.parametrize("conv", [SymmetricConv2d, SymmetricConvTranspose2d])
def test_singleton_output(conv):
    layer = conv(1, 1, kernel_size=1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1)
    output = layer(torch.tensor([[[1.0, 3.0, 5.0]]]))
    expected = torch.tensor([[[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]]])
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("conv", [SymmetricConv2d, SymmetricConvTranspose2d])
def test_variable_sizes(conv):
    layer = conv(4, 2, kernel_size=3, padding=1)
    inputs = NestedTensor([torch.randn(4, n, n) for n in (5, 3)])
    output = layer(inputs)

    assert isinstance(output, NestedTensor)
    assert [tuple(item.shape) for item in output] == [(2, 5, 5), (2, 3, 3)]
    for item in output:
        torch.testing.assert_close(item, item.transpose(-1, -2))
