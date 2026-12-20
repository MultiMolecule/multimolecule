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

from collections.abc import Callable

import torch
from danling import NestedTensor
from torch import Tensor, nn
from torch.nn import functional as F
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs


def attention_positions(query: Tensor, key: Tensor, cache_position: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Align self-attention queries with the valid keys, including cached prefixes."""
    q_len, kv_len = query.size(-2), key.size(-2)
    kv_idx = torch.arange(kv_len, device=key.device).view(1, 1, 1, kv_len)
    if cache_position is not None:
        positions = cache_position.tensor if isinstance(cache_position, NestedTensor) else cache_position
        return positions.reshape(-1, 1, q_len, 1), kv_idx
    q_idx = torch.arange(q_len, device=query.device).view(1, 1, q_len, 1)
    if isinstance(query, NestedTensor) and isinstance(key, NestedTensor):
        q_lengths = query.element_sizes()[:, -2]
        k_lengths = key.element_sizes()[:, -2]
        if not torch.equal(q_lengths, k_lengths):
            # Padded queries can extend beyond the last key.
            offsets = (k_lengths - q_lengths).to(query.device)
            q_idx = (q_idx + offsets[:, None, None, None]).clamp_max(kv_len - 1)
    else:
        q_idx = q_idx + (kv_len - q_len)
    return q_idx, kv_idx


def eager_attention_forward(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
    scaling: float | None = None,
    dropout: float = 0.0,
    is_causal: bool = False,
    position_bias: Tensor | None = None,
    score_mod: Callable | None = None,
    cache_position: Tensor | None = None,
    **kwargs: Unpack[TransformersKwargs],
):
    if scaling is None:
        scaling = query.size(-1) ** -0.5

    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if score_mod is not None or (is_causal and attention_mask is None):
        q_idx, kv_idx = attention_positions(query, key, cache_position)
    if score_mod is not None:
        batch = torch.arange(query.size(0), device=query.device).view(-1, 1, 1, 1)
        head = torch.arange(query.size(1), device=query.device).view(1, -1, 1, 1)
        modified = score_mod(attn_weights, batch, head, q_idx, kv_idx)
        attn_weights, _ = torch.broadcast_tensors(modified, attn_weights)
    if position_bias is not None:
        attn_weights = attn_weights + position_bias

    masked = None
    if attention_mask is not None:
        attention_mask = attention_mask[..., : key.size(-2)]
        if attention_mask.dtype == torch.bool:
            masked = ~attention_mask
        else:
            attention_mask = attention_mask.to(query.dtype)
            masked = attention_mask <= torch.finfo(query.dtype).min
            attn_weights = attn_weights + attention_mask
    elif is_causal:
        masked = q_idx < kv_idx

    if score_mod is not None:
        blocked = attn_weights.isneginf()
        masked = blocked if masked is None else masked | blocked
    if masked is not None:
        attn_weights = attn_weights.masked_fill(masked, torch.finfo(attn_weights.dtype).min)
    attn_weights = F.softmax(attn_weights, dim=-1).to(value.dtype)
    if masked is not None:
        # A fully masked row has no values to average.
        attn_weights = attn_weights.masked_fill(masked, 0)
    attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)

    attn_output = torch.matmul(attn_weights, value)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights
