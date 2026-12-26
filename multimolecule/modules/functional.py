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
from danling.runners import Loss
from torch import Tensor, nn
from torch.nn import functional as F
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs


def compute_loss(
    criterion: Callable, logits: Tensor, labels: Tensor | None, loss_weight: float | None
) -> Tensor | Loss | None:
    """Compute the task loss and apply its weight after task inference."""
    if labels is None:
        return None
    return scale_loss(criterion(logits, labels), logits, loss_weight)


def scale_loss(loss: Tensor | Loss, logits: Tensor, loss_weight: float | None) -> Tensor | Loss:
    """Scale an existing task loss, including losses computed by external models."""
    if isinstance(loss, Loss) or loss_weight is None:
        return loss
    if loss_weight == 0 and loss.ndim == 0:
        # A disabled task may have no valid targets. Keep its zero loss differentiable.
        return logits[..., :0].sum()
    return loss * loss_weight


def token_dropout(
    embeddings: Tensor,
    input_ids: Tensor | None,
    attention_mask: Tensor | None,
    mask_token_id: int,
    cache_position: Tensor | None = None,
) -> Tensor:
    """Zero mask tokens and compensate for the masked fraction used in pretraining."""
    if input_ids is None:
        raise ValueError("Token dropout is only supported when input_ids are provided")
    masked = input_ids.eq(mask_token_id)
    # A cached prefix has no corresponding input IDs in this call.
    if attention_mask is None:
        valid = torch.ones_like(masked)
    else:
        if isinstance(attention_mask, NestedTensor):
            attention_mask = attention_mask.tensor
        if isinstance(masked, NestedTensor) and cache_position is not None:
            # New tokens follow each row's own prefix, not the longest prefix in the batch.
            positions = cache_position.tensor if isinstance(cache_position, NestedTensor) else cache_position
            valid = attention_mask.expand(masked.size(0), -1).gather(1, positions.expand(masked.shape)).bool()
        else:
            valid = attention_mask[:, -input_ids.size(1) :].bool()
        if isinstance(masked, NestedTensor):
            valid = masked.nested_like(valid.expand(masked.shape))
    lengths = valid.sum(-1)
    count = lengths.clamp_min(1)
    observed = (valid & masked).sum(-1).to(embeddings.dtype) / count
    retained = (1 - observed).clamp_min(count.to(embeddings.dtype).reciprocal())
    masked = masked | (lengths == 0).unsqueeze(-1)
    return embeddings.masked_fill(masked.unsqueeze(-1), 0.0) * (1 - 0.15 * 0.8) / retained[:, None, None]


def create_position_ids(
    input_ids: Tensor | None,
    inputs_embeds: Tensor,
    attention_mask: Tensor | None,
    padding_idx: int | None,
    past_key_values_length: int,
) -> Tensor:
    """Number non-padding tokens, counting only valid positions in a cached prefix."""
    if input_ids is not None and padding_idx is not None:
        mask = input_ids.ne(padding_idx)
    elif attention_mask is not None:
        mask = attention_mask[:, -inputs_embeds.size(1) :].bool()
    else:
        mask = torch.ones_like(inputs_embeds[..., 0], dtype=torch.bool)

    offset: int | Tensor = past_key_values_length
    if past_key_values_length and attention_mask is not None:
        offset = attention_mask[:, :past_key_values_length].sum(dim=1, keepdim=True, dtype=torch.long)
    return (torch.cumsum(mask, dim=1, dtype=torch.long) + offset) * mask + (padding_idx or 0)


def attention_positions(
    query: Tensor, key: Tensor, cache_position: Tensor | None = None, *, cross_attention: bool = False
) -> tuple[Tensor, Tensor]:
    """Align self-attention queries with the valid keys, including cached prefixes."""
    q_len, kv_len = query.size(-2), key.size(-2)
    kv_idx = torch.arange(kv_len, device=key.device).view(1, 1, 1, kv_len)
    if cache_position is not None:
        positions = cache_position.tensor if isinstance(cache_position, NestedTensor) else cache_position
        return positions.reshape(-1, 1, q_len, 1), kv_idx
    q_idx = torch.arange(q_len, device=query.device).view(1, 1, q_len, 1)
    if cross_attention:
        return q_idx, kv_idx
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


def relative_position_bias(
    query: Tensor,
    key: Tensor,
    distance_embedding: nn.Embedding,
    position_embedding_type: str,
    cache_position: Tensor | None = None,
    *,
    cross_attention: bool = False,
) -> Tensor:
    """Compute relative scores at the query positions, independent of the allocated cache size."""
    q_idx, kv_idx = attention_positions(query, key, cache_position, cross_attention=cross_attention)
    if isinstance(query, NestedTensor):
        query = query.tensor
    if isinstance(key, NestedTensor):
        key = key.tensor
    distance = (q_idx - kv_idx).squeeze(1)
    embedding = distance_embedding(distance + distance_embedding.num_embeddings // 2).to(query.dtype)
    scores = torch.einsum("bhld,blrd->bhlr", query, embedding)
    if position_embedding_type == "relative_key_query":
        scores = scores + torch.einsum("bhrd,blrd->bhlr", key, embedding)
    return scores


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


def last_token(hidden_states: Tensor, attention_mask: Tensor | None) -> Tensor:
    """Select the last valid token in each sequence, excluding any cached prefix from the mask."""
    if attention_mask is None or attention_mask.ndim != 2:
        return hidden_states[:, -1]
    batch_size, length = hidden_states.shape[:2]
    positions = torch.arange(length, device=hidden_states.device)
    mask = attention_mask[:, -length:].to(device=hidden_states.device, dtype=torch.bool)
    indices = (positions * mask).argmax(dim=1)
    return hidden_states[torch.arange(batch_size, device=hidden_states.device), indices]


def unpad_sequences(inputs: Tensor, attention_mask: Tensor) -> Tensor:
    """Keep the span between the first and last valid positions of each sequence."""
    if attention_mask.all():
        return inputs
    if isinstance(attention_mask, NestedTensor):
        attention_mask = attention_mask.tensor
    mask = attention_mask.int().expand(inputs.shape[:2])
    starts = mask.argmax(dim=1)
    ends = mask.size(1) - mask.flip(1).argmax(dim=1)
    spans = torch.stack((starts, ends), dim=1).tolist()
    return NestedTensor([row[start:end] for row, (start, end) in zip(inputs, spans)])


def one_hot_embeddings(
    input_ids: Tensor, vocab_size: int, dtype: torch.dtype, *, zero_token_ids: tuple[int | None, ...] | None = None
) -> Tensor:
    """Encode integer token IDs as one-hot vectors.

    Out-of-vocabulary IDs map to zero by default. When `zero_token_ids` is supplied, only the listed
    out-of-vocabulary IDs map to zero and other out-of-vocabulary IDs raise an error.

    Examples:
        >>> ids = torch.tensor([1, 2], dtype=torch.int32)
        >>> one_hot_embeddings(ids, 2, torch.float32)
        tensor([[0., 1.],
                [0., 0.]])
    """
    if input_ids.dtype.is_floating_point or input_ids.dtype.is_complex or input_ids.dtype == torch.bool:
        raise TypeError("input_ids must use an integer dtype")
    input_ids = input_ids.long()
    if zero_token_ids is None:
        tokens = torch.arange(vocab_size, device=input_ids.device)
        return input_ids.unsqueeze(-1).eq(tokens).to(dtype)

    # Keep nucleotide channels intact even if a default special token ID overlaps one.
    indices = input_ids
    for token_id in set(zero_token_ids):
        if token_id is not None and not 0 <= token_id < vocab_size:
            indices = indices.masked_fill(input_ids == token_id, 0)
    embeddings = F.one_hot(indices, vocab_size)
    return embeddings.masked_fill_((indices != input_ids).unsqueeze(-1), 0).to(dtype)
