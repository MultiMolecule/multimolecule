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

"""Compare model outputs after replacing named submodule activations."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils._pytree import tree_iter
from transformers.cache_utils import Cache, EncoderDecoderCache

from ..utils import LayerRef, ModelInputs, OutputSelector, call_model, resolve_layer, select_tensor

__all__ = ["InterventionResult", "compare"]


def _fork_cache(value: Any) -> Any:
    if not isinstance(value, Cache):
        return value

    # A prefix computed with gradients can contain non-leaf tensors, which
    # Tensor.__deepcopy__ rejects, even inside quantized key/value tuples.
    caches = (
        (value.self_attention_cache, value.cross_attention_cache)
        if isinstance(value, EncoderDecoderCache)
        else (value,)
    )
    memo: dict[int, Any] = {}
    for cache in caches:
        if cache.offloading:
            # Streams order the two calls and cannot themselves be copied.
            memo[id(cache.prefetch_stream)] = cache.prefetch_stream
        for layer in cache.layers:
            for state in tree_iter(vars(layer)):
                if isinstance(state, Tensor):
                    memo[id(state)] = state.clone()
    return deepcopy(value, memo)


@dataclass(frozen=True)
class InterventionResult:
    """The selected model outputs before and after an intervention."""

    original: Tensor
    intervened: Tensor

    @property
    def delta(self) -> Tensor:
        """The intervened output minus the original output."""
        return self.intervened - self.original


@torch.no_grad()
def compare(
    model: nn.Module,
    inputs: ModelInputs,
    *,
    replacements: Mapping[LayerRef, Callable[[Any], Any]],
    output: OutputSelector | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
) -> InterventionResult:
    """Run an original forward and a second forward with replacement activations.

    Each key in ``replacements`` is a submodule object or qualified name. Its transform
    receives that submodule's output on every invocation and returns the replacement. For example,
    pass ``torch.zeros_like`` to ablate a tensor-valued activation. To patch an activation,
    return a tensor captured from a separate run.

    With a Transformers key/value cache, both passes start from the same prefix
    and leave the cache unchanged. Treat other inputs as read-only.
    Use evaluation mode for deterministic comparisons.

    By default ``output`` selects the returned tensor or the model's ``logits``.
    Pass a field name or callable to select another tensor.
    """
    layers = [(*resolve_layer(model, layer), transform) for layer, transform in replacements.items()]
    if len({id(module) for _, module, _ in layers}) != len(layers):
        raise ValueError("Multiple replacements refer to the same submodule.")

    def predict() -> Tensor:
        arguments: ModelInputs = inputs
        if isinstance(inputs, Mapping):
            arguments = {key: _fork_cache(value) for key, value in inputs.items()}
        elif isinstance(inputs, tuple):
            arguments = tuple(map(_fork_cache, inputs))
        kwargs = {key: _fork_cache(value) for key, value in model_kwargs.items()} if model_kwargs else None
        return select_tensor(call_model(model, arguments, kwargs), output).clone()

    original = predict()
    applied: set[str] = set()

    def hook_for(name: str, transform: Callable[[Any], Any]) -> Callable[[nn.Module, tuple[Any, ...], Any], Any]:
        def replace(_module: nn.Module, _args: tuple[Any, ...], value: Any) -> Any:
            replacement = transform(value)
            if replacement is None:
                raise TypeError(f"Intervention for {name!r} must return a replacement.")
            applied.add(name)
            return replacement

        return replace

    with ExitStack() as stack:
        for name, module, transform in layers:
            stack.enter_context(module.register_forward_hook(hook_for(name, transform)))
        intervened = predict()

    missing = {name for name, _, _ in layers} - applied
    if missing:
        raise RuntimeError(f"Intervention layers did not run: {', '.join(sorted(missing))}.")
    if original.shape != intervened.shape:
        raise ValueError("Original and intervened outputs must have the same shape.")
    return InterventionResult(original, intervened)
