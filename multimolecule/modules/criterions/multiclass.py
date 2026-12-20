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

from danling import NestedTensor
from danling.runners import Loss
from danling.runners.loss import classification_loss
from torch import Tensor, nn

if TYPE_CHECKING:
    from ..heads.config import HeadConfig

from .generic import _return_terms, reduced_loss
from .registry import CRITERIONS


@CRITERIONS.register("multiclass")
class CrossEntropyLoss(nn.CrossEntropyLoss):
    def __init__(self, config: HeadConfig) -> None:
        super().__init__(**config.loss_options())
        self.config = config

    def forward(self, input: NestedTensor | Tensor, target: NestedTensor | Tensor) -> Tensor | Loss:
        if isinstance(input, NestedTensor) and not isinstance(target, NestedTensor):
            target = target[input.mask.bool()]
            input = input.concat
        elif isinstance(target, NestedTensor) and not isinstance(input, NestedTensor):
            input = input[target.mask.bool()]
            target = target.concat
        logits = input.reshape(-1, input.size(-1)).movedim(-1, 1)
        target = target.reshape(-1)
        if self.reduction == "mean" and not bool(target.ne(self.ignore_index).any()):
            return reduced_loss(logits[..., :0].sum(), 0)
        if _return_terms.get():
            return classification_loss(self, logits, target)
        return super().forward(logits, target)
