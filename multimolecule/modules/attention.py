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
import torch.nn.attention.flex_attention as flex_attn
from danling import NestedTensor
from danling.tensors import nn_functions
from torch import Tensor, nn
from transformers.cache_utils import Cache, EncoderDecoderCache
from transformers.configuration_utils import PretrainedConfig
from transformers.masking_utils import create_bidirectional_mask, create_causal_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs

from .embeddings import RotaryEmbedding
from .functional import attention_positions, eager_attention_forward


def nested_cache_positions(ids: NestedTensor, cache: Cache | None, past_length: int) -> NestedTensor:
    positions = torch.cumsum(torch.ones_like(ids, dtype=torch.long), dim=1) - 1
    if cache is None or not past_length:
        return positions
    if isinstance(cache, EncoderDecoderCache):
        cache = cache.self_attention_cache
    keys = cache.layers[0].keys
    offsets = keys.element_sizes(device=ids.device)[:, -2, None] if isinstance(keys, NestedTensor) else past_length
    return positions + offsets


def prepare_attention_inputs(
    config: PretrainedConfig,
    embedding_output: Tensor,
    attention_mask: Tensor | None,
    encoder_attention_mask: Tensor | None,
    encoder_hidden_states: Tensor | None,
    past_key_values: Cache | None,
    cache_position: Tensor | None,
):
    """Use the decoder's query positions for both self-attention and cross-attention."""
    if cache_position is None and (config.is_decoder or past_key_values is not None):
        past_length = past_key_values.get_seq_length() if past_key_values is not None else 0
        if isinstance(embedding_output, NestedTensor):
            cache_position = nested_cache_positions(embedding_output[..., 0], past_key_values, past_length)
        else:
            cache_position = torch.arange(embedding_output.size(1), device=embedding_output.device) + past_length

    if isinstance(embedding_output, NestedTensor):
        # A batch-wide causal mask would use the longest prefix for every sequence.
        # attention_forward intersects the original key mask with each query's own position.
        return attention_mask, encoder_attention_mask, cache_position

    if config.is_decoder:
        attention_mask = create_causal_mask(config, embedding_output, attention_mask, past_key_values)
    else:
        attention_mask = create_bidirectional_mask(config, embedding_output, attention_mask)
    if encoder_attention_mask is not None:
        encoder_attention_mask = create_bidirectional_mask(
            config, embedding_output, encoder_attention_mask, encoder_hidden_states=encoder_hidden_states
        )
    return attention_mask, encoder_attention_mask, cache_position


def apply_rotary_embeddings(
    embedding: RotaryEmbedding, query: Tensor, key: Tensor, cache_position: Tensor | None
) -> tuple[Tensor, Tensor]:
    """Rotate the new queries and keys together before appending keys to the cache."""
    if cache_position is None:
        return embedding(query, key)
    positions = cache_position.unsqueeze(0) if cache_position.ndim == 1 else cache_position
    cos, sin = embedding.cos_sin_tables(positions, dtype=query.dtype)
    return (
        embedding.apply_rotary(query, cos, sin, interleaved=embedding.interleaved),
        embedding.apply_rotary(key, cos, sin, interleaved=embedding.interleaved),
    )


def attention_forward_function(attn_implementation: str | None) -> Callable:
    if attn_implementation in (None, "eager"):
        return eager_attention_forward
    return ALL_ATTENTION_FUNCTIONS[attn_implementation]


def _alibi_score_mod(slopes: Tensor) -> Callable:
    r"""
    ALiBi as a FlexAttention ``score_mod`` (``score - slope[head] * |q - kv|``): the eager/flex
    equivalent of the ``alibi_slopes`` the flash kernel applies natively, so the non-flash paths
    derive the same bias from the same slopes.
    """

    def score_mod(score: Tensor, batch: Tensor, head: Tensor, q_idx: Tensor, kv_idx: Tensor) -> Tensor:
        return (score - slopes[head] * (q_idx - kv_idx).abs()).to(score.dtype)

    return score_mod


def attention_forward(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | flex_attn.BlockMask | None,
    *,
    attn_implementation: str | None,
    scaling: float | None = None,
    dropout: float = 0.0,
    is_causal: bool | None = None,
    score_mod: Callable | None = None,
    cache_position: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    attention_bias: Tensor | None = None,
    **kwargs: Unpack[TransformersKwargs],
) -> tuple[Tensor, Tensor | None]:
    r"""
    Dispatch attention to the configured backend.

    Args:
        attention_mask: Mask in the format transformers' mask utilities build for ``attn_implementation``.
        attention_bias: Additive score bias broadcastable to ``(batch, heads, query, key)``, such as relative
            position, ALiBi or pairwise biases. It is passed to the backend as ``position_bias`` instead of being
            folded into ``attention_mask``, so each backend combines it with its own mask format.
        score_mod: Transform the scaled attention scores before adding the bias and applying the mask.
        is_causal: Whether attention is causal. Defaults to ``module.is_causal``.
    """
    # Causal mask builders return None when the backend can apply `is_causal` itself, so an unset flag must follow
    # the module rather than default to False.
    if is_causal is None:
        is_causal = getattr(module, "is_causal", False)
    if not module.training:
        dropout = 0.0
    nested = isinstance(query, NestedTensor)
    if nested and not isinstance(key, NestedTensor):
        # Match each ragged decoder query to its own encoder sequence.
        key = NestedTensor(key.unbind(0))
        value = NestedTensor(value.unbind(0))
    custom_score_mod = score_mod is not None
    if alibi_slopes is not None and not custom_score_mod:
        if nested:
            score_mod = _alibi_score_mod(alibi_slopes)
        else:
            q_idx, kv_idx = attention_positions(query, key, cache_position)
            bias = (-alibi_slopes[:, None, None] * (q_idx - kv_idx).abs()).to(query.dtype)
            attention_bias = bias if attention_bias is None else attention_bias + bias
    causal_flex = is_causal and attn_implementation == "flex_attention"
    # Custom score modifiers can mask entire rows and need the same softmax as explicit masks.
    if (
        nested
        and not kwargs.get("output_attentions")
        and not custom_score_mod
        and (alibi_slopes is not None or causal_flex)
        and attention_mask is None
        and attention_bias is None
        and not dropout
        and query.numel() == key.numel()
    ):
        output = nn_functions.flex_attention(query, key, value, score_mod=score_mod, is_causal=is_causal, scale=scaling)
        return output.transpose(1, 2), None
    # SDPA's causal mask starts at key zero. Cached queries start after each sequence's prefix.
    cached_sdpa = (
        nested and attn_implementation == "sdpa" and is_causal and query.size(-2) > 1 and query.numel() != key.numel()
    )
    if (
        attn_implementation in (None, "eager")
        or score_mod is not None
        or cached_sdpa
        or (nested and (attention_mask is not None or attention_bias is not None or causal_flex))
    ):
        attn_implementation = "eager"
        kwargs["score_mod"] = score_mod
        kwargs["cache_position"] = cache_position
        if isinstance(attention_mask, flex_attn.BlockMask):
            attention_mask = flex_attn.create_mask(
                attention_mask.mask_mod, *attention_mask.shape[:2], query.shape[-2], key.shape[-2], device=query.device
            )
        elif attention_mask is not None and attention_mask.ndim == 2:
            if isinstance(attention_mask, NestedTensor):
                attention_mask = attention_mask.tensor
            attention_mask = attention_mask[:, None, None, : key.size(-2)].bool()
            if is_causal:
                q_idx, kv_idx = attention_positions(query, key, cache_position)
                attention_mask = attention_mask & (q_idx >= kv_idx)
    elif attn_implementation == "flex_attention" and isinstance(attention_mask, Tensor):
        # transformers adds tensor masks to flex scores as `score_mask[b][0][q][kv]`, which torch 2.15 miscompiles
        # on CPU. An additive mask is just another bias, so fold it in; the mask then also covers causality.
        mask = attention_mask[..., : key.shape[-2]]
        if mask.dtype == torch.bool:
            mask = torch.where(mask, 0.0, -torch.inf)
        attention_bias = mask if attention_bias is None else attention_bias + mask
        attention_mask, is_causal = None, False
    if attention_bias is not None:
        if "flash" in (attn_implementation or ""):
            # Flash kernels take no score bias, and transformers' flash path would drop it silently.
            raise ValueError(f"{attn_implementation} does not support relative position, ALiBi or pairwise biases.")
        attention_bias = attention_bias.to(query.dtype)
        if attn_implementation == "flex_attention":
            # transformers' flex reads `position_bias[b, h, q, kv]`, so the bias needs every dimension.
            attention_bias = attention_bias.expand(query.shape[0], query.shape[1], query.shape[-2], key.shape[-2])
        kwargs["position_bias"] = attention_bias
    attention_interface = attention_forward_function(attn_implementation)
    return attention_interface(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        is_causal=is_causal,
        **kwargs,
    )
