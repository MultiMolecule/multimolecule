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

from contextlib import AbstractContextManager, ContextDecorator, ExitStack, nullcontext
from functools import partial
from typing import TypeVar

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import noop_context_fn

OutputT = TypeVar("OutputT")


class preserve_batch_norm_stats(ContextDecorator):
    """Use temporary BatchNorm buffers for each checkpoint recomputation."""

    def __init__(self, module: nn.Module, context: AbstractContextManager | None = None):
        self.module = module
        self.context = nullcontext() if context is None else context

    def __enter__(self) -> None:
        with ExitStack() as stack:
            for layer in self.module.modules():
                if isinstance(layer, nn.modules.batchnorm._BatchNorm) and layer.track_running_stats:
                    for name in ("running_mean", "running_var", "num_batches_tracked"):
                        buffer = getattr(layer, name)
                        if buffer is not None:
                            stack.callback(setattr, layer, name, buffer)
                            setattr(layer, name, buffer.clone())
            # Buffer copies are not part of the operations selected for checkpointing.
            stack.enter_context(self.context)
            self.stack = stack.pop_all()

    def __exit__(self, *exc) -> bool | None:
        return self.stack.__exit__(*exc)


def checkpoint_with_batch_norm(checkpoint: partial[OutputT], module: nn.Module, *inputs: Tensor) -> OutputT:
    """Checkpoint a module without updating its BatchNorm statistics twice."""
    if not checkpoint.keywords.get("use_reentrant"):

        def context_fn():
            forward, recompute = checkpoint.keywords.get("context_fn", noop_context_fn)()
            return forward, preserve_batch_norm_stats(module, recompute)

        return checkpoint(module, *inputs, use_reentrant=False, context_fn=context_fn)

    # Reentrant checkpointing enables gradients only during recomputation.
    def forward(*args: Tensor) -> OutputT:
        with preserve_batch_norm_stats(module) if torch.is_grad_enabled() else nullcontext():
            return module(*args)

    return checkpoint(forward, *inputs)
