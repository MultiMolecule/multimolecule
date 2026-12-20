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

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING
from warnings import warn

import torch
from danling import NestedTensor
from danling.runners import Loss
from torch import Tensor, nn

if TYPE_CHECKING:
    from ..heads.config import HeadConfig

from .registry import CRITERIONS

_return_terms = ContextVar("return_loss_terms", default=False)


@contextmanager
def loss_terms():
    """Request additive loss contributions for a validation forward."""
    token = _return_terms.set(True)
    try:
        yield
    finally:
        _return_terms.reset(token)


def reduced_loss(value: Tensor, count: int, reduction: str = "mean") -> Tensor | Loss:
    """Report a scalar mean with its effective count, or a sum without a denominator."""
    if not _return_terms.get():
        return value
    if reduction == "sum":
        return Loss(value)
    # An unnormalized batch total can exceed the range of its mean.
    if value.dtype in (torch.float16, torch.bfloat16):
        value = value.float()
    return Loss(value * count if count else value.new_zeros(()), count)


def _align_inputs(
    input: NestedTensor | Tensor, target: NestedTensor | Tensor
) -> tuple[NestedTensor | Tensor, NestedTensor | Tensor]:
    """Align predictions and targets before masking ignored values."""
    if isinstance(input, NestedTensor) and not isinstance(target, NestedTensor):
        target = input.nested_like(target, strict=False)
    elif isinstance(target, NestedTensor) and not isinstance(input, NestedTensor):
        input = target.nested_like(input, strict=False)
    return input, target


@CRITERIONS.register(default=True)
class Criterion(nn.Module):

    problem_types = ["regression", "binary", "multiclass", "multilabel"]

    def __init__(self, config: HeadConfig) -> None:
        super().__init__()
        self.config = config
        self.problem_type = config.problem_type
        self.num_labels = config.num_labels
        self.loss = CRITERIONS[self.problem_type](config) if self.problem_type in self.problem_types else None
        if self.problem_type is None:
            weights = {k: v for k, v in config.loss_options().items() if isinstance(v, Tensor)}
            if weights:
                # Keep the same weight paths before and after inferring the task.
                self.loss = nn.Module()
                for name, value in weights.items():
                    self.loss.register_buffer(name, value)

    def forward(self, logits: Tensor | NestedTensor, labels: Tensor | NestedTensor) -> Tensor | Loss | None:
        if labels is None:
            return None
        if self.problem_type is None:
            if labels.is_floating_point():
                self.problem_type = "regression"
            elif self.num_labels == 1:
                self.problem_type = "binary"
            elif labels.shape == logits.shape:
                self.problem_type = "multilabel"
            else:
                self.problem_type = "multiclass"
            warn(f"Inferred problem_type={self.problem_type!r} from the labels.", stacklevel=1)
            self.config.problem_type = self.problem_type
            loss = CRITERIONS[self.problem_type](self.config)
            if self.loss is not None:
                self.config.criterion = "criterion"
                for name, value in self.loss.named_buffers(remove_duplicate=False):
                    setattr(loss, name, value)
            self.loss = loss
        if self.loss is None:
            raise ValueError(f"problem_type should be one of {self.problem_types}, but got {self.problem_type}")
        return self.loss(logits, labels)
