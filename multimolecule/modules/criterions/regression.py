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

from typing import TYPE_CHECKING

import torch
from danling import NestedTensor
from danling.runners import Loss
from torch import Tensor, nn

if TYPE_CHECKING:
    from ..heads.config import HeadConfig

from .generic import _align_inputs, reduced_loss
from .registry import CRITERIONS


@CRITERIONS.register("regression")
class MSELoss(nn.MSELoss):
    ignore_nan: bool = True

    def __init__(self, config: HeadConfig) -> None:
        loss_config = config.loss_options()
        self.ignore_nan = loss_config.pop("ignore_nan", True)
        super().__init__(**loss_config)
        self.config = config
        self.num_labels = config.num_labels

    def forward(self, input: NestedTensor | Tensor, target: NestedTensor | Tensor) -> Tensor | Loss:
        if input.ndim == target.ndim + 1:
            input = input.squeeze(-1)
        input, target = _align_inputs(input, target)
        if self.ignore_nan:
            mask = ~torch.isnan(target)
            if not bool(mask.all()):
                input = input[mask]
                target = target[mask]
                if target.numel() == 0 and self.reduction == "mean":
                    return reduced_loss(input.sum(), 0)
        value = super().forward(input, target.to(input.dtype))
        return reduced_loss(value, target.numel(), self.reduction)


class RootLoss(Loss):
    """A squared-error contribution whose reduced value is its square root."""

    __slots__ = ()

    def value(self) -> Tensor:
        return super().value().sqrt()


@CRITERIONS.register("rmse")
class RMSELoss(MSELoss):
    def forward(self, input: NestedTensor | Tensor, target: NestedTensor | Tensor) -> Tensor | Loss:
        loss = super().forward(input, target)
        return RootLoss(*loss) if isinstance(loss, Loss) else torch.sqrt(loss)
