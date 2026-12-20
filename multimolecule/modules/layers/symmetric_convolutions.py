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

from torch import Tensor, nn


def _symmetrize(output: Tensor) -> Tensor:
    return (output + output.transpose(-1, -2)) / 2


class SymmetricConv2d(nn.Conv2d):
    """Apply a 2D convolution and symmetrize its spatial output."""

    def forward(self, input: Tensor) -> Tensor:
        return _symmetrize(super().forward(input))


class SymmetricConvTranspose2d(nn.ConvTranspose2d):
    """Apply a transposed 2D convolution and symmetrize its spatial output."""

    def forward(self, input: Tensor, output_size: list[int] | None = None) -> Tensor:
        return _symmetrize(super().forward(input, output_size=output_size))
