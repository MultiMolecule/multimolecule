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

from ..configuration_utils import (
    HeadConfig,
    MaskedLMHeadConfig,
    PreTrainedConfig,
    validate_attention_dimensions,
)


class AbLang2Config(PreTrainedConfig):
    r"""
    Configuration for [`AbLang2Model`][multimolecule.models.AbLang2Model].

    Defaults follow the official AbLang2 paired-antibody checkpoint.

    Args:
        vocab_size:
            Number of tokens in the vocabulary.
        hidden_size:
            Hidden dimension of the encoder and pooler.
        num_hidden_layers:
            Number of Transformer layers.
        num_attention_heads:
            Number of attention heads per layer.
        intermediate_size:
            Dimensionality of the feed-forward hidden layer after the activation. For SwiGLU, the first feed-forward
            projection has twice this size.
        hidden_act:
            The non-linear activation function used in the feed-forward layers. AbLang2 uses `"swiglu"`.
        hidden_dropout:
            The dropout probability applied to residual and feed-forward outputs.
        attention_dropout:
            The dropout ratio applied to attention probabilities.
        initializer_range:
            Standard deviation used by default initialization for embeddings and linear layers.
        layer_norm_eps:
            Epsilon for layer normalization.
        rotary_base:
            Base used for rotary position embeddings.
        attention_bias:
            Whether to use bias terms in the attention projections.
        feedforward_bias:
            Whether to use bias terms in the feed-forward projections.
        tie_word_embeddings:
            Share the input embedding weights with the masked language model decoder.
        head:
            The configuration of the downstream prediction head.
        lm_head:
            `bias` controls the vocabulary decoder bias and `loss_weight` scales the masked language modeling loss.
            The gated projection uses the model's `hidden_size` and `hidden_act`.

    Examples:
        >>> from multimolecule import AbLang2Config, AbLang2Model
        >>> configuration = AbLang2Config()
        >>> model = AbLang2Model(configuration)
        >>> configuration = model.config
    """

    model_type = "ablang2"

    def __init__(
        self,
        vocab_size: int = 37,
        hidden_size: int = 480,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 20,
        intermediate_size: int = 1920,
        hidden_act: str = "swiglu",
        hidden_dropout: float = 0.0,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1.0e-12,
        rotary_base: float = 10000.0,
        attention_bias: bool = True,
        feedforward_bias: bool = True,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        unk_token_id: int = 3,
        mask_token_id: int = 4,
        null_token_id: int = 5,
        sep_token_id: int = 32,
        head: HeadConfig | None = None,
        lm_head: MaskedLMHeadConfig | None = None,
        tie_word_embeddings: bool = True,
        **kwargs,
    ):
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            unk_token_id=unk_token_id,
            mask_token_id=mask_token_id,
            null_token_id=null_token_id,
            sep_token_id=sep_token_id,
            **kwargs,
        )
        validate_attention_dimensions(hidden_size, num_attention_heads)
        hidden_act = hidden_act.lower()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.hidden_dropout = hidden_dropout
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.rotary_base = rotary_base
        self.attention_bias = attention_bias
        self.feedforward_bias = feedforward_bias
        self.head = HeadConfig(**head) if head is not None else None
        self.lm_head = (
            MaskedLMHeadConfig(**lm_head)
            if lm_head is not None
            else MaskedLMHeadConfig(
                hidden_size=hidden_size,
                transform=None,
                transform_act=hidden_act,
                bias=True,
                layer_norm_eps=layer_norm_eps,
            )
        )
