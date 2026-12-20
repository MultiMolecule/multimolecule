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

from ..configuration_utils import HeadConfig, MaskedLMHeadConfig, PreTrainedConfig, validate_attention_dimensions


class RnaBertConfig(PreTrainedConfig):
    r"""
    Configuration for [`RnaBertModel`][multimolecule.models.RnaBertModel].

    Defaults follow the RNABERT [mana438/RNABERT](https://github.com/mana438/RNABERT) architecture.

    Args:
        vocab_size:
            Number of tokens in the vocabulary.
        ss_vocab_size:
            Vocabulary size for secondary-structure tokens.
        hidden_size:
            Hidden dimension of the encoder and pooler.
        multiple:
            Optional multiplier used to derive `hidden_size` from `num_attention_heads` when `hidden_size` is not set.
        num_hidden_layers:
            Number of Transformer layers.
        num_attention_heads:
            Number of attention heads per layer.
        intermediate_size:
            Hidden dimension of the feed-forward network.
        hidden_act:
            Activation function or name, such as `"gelu"`, `"relu"`, `"silu"` or `"gelu_new"`.
        hidden_dropout:
            Dropout probability for hidden states.
        attention_dropout:
            Dropout probability for attention weights.
        max_position_embeddings:
            Maximum sequence length in tokens.
        initializer_range:
            Standard deviation for weight initialization.
        layer_norm_eps:
            Epsilon for layer normalization.
        position_embedding_type:
            Position embedding type. Options are `"absolute"`, `"relative_key"`, `"relative_key_query"`.
            `"relative_key"` uses [Shaw et al.](https://arxiv.org/abs/1803.02155).
            `"relative_key_query"` uses [Huang et al., Method 4](https://arxiv.org/abs/2009.13658).
        is_decoder:
            Whether to use causal self-attention for decoding.
        use_cache:
            Whether to return the key/value cache in decoder mode.
        head:
            Prediction head configuration.
        lm_head:
            Masked language modeling head configuration.
        add_cross_attention:
            Whether to add cross-attention in decoder mode.

    Examples:
        >>> from multimolecule import RnaBertConfig, RnaBertModel
        >>> configuration = RnaBertConfig()
        >>> model = RnaBertModel(configuration)
        >>> configuration = model.config
    """

    model_type = "rnabert"

    def __init__(
        self,
        vocab_size: int = 28,
        ss_vocab_size: int = 8,
        hidden_size: int | None = None,
        multiple: int | None = None,
        num_hidden_layers: int = 6,
        num_attention_heads: int = 12,
        intermediate_size: int = 40,
        hidden_act: str = "gelu",
        hidden_dropout: float = 0.0,
        attention_dropout: float = 0.0,
        max_position_embeddings: int = 440,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1e-12,
        position_embedding_type: str = "absolute",
        is_decoder: bool = False,
        use_cache: bool = True,
        head: HeadConfig | None = None,
        lm_head: MaskedLMHeadConfig | None = None,
        add_cross_attention: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if hidden_size is None:
            hidden_size = num_attention_heads * multiple if multiple is not None else 120
        validate_attention_dimensions(hidden_size, num_attention_heads)
        self.vocab_size = vocab_size
        self.ss_vocab_size = ss_vocab_size
        self.type_vocab_size = 2
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.hidden_dropout = hidden_dropout
        self.attention_dropout = attention_dropout
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.position_embedding_type = position_embedding_type
        self.is_decoder = is_decoder
        self.use_cache = use_cache
        self.head = HeadConfig(**head) if head is not None else None
        self.lm_head = MaskedLMHeadConfig(**lm_head) if lm_head is not None else None
        self.add_cross_attention = add_cross_attention
