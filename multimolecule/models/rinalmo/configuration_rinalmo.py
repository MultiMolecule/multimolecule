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
    BaseHeadConfig,
    MaskedLMHeadConfig,
    PreTrainedConfig,
    validate_attention_dimensions,
)


class RiNALMoConfig(PreTrainedConfig):
    r"""
    Configuration for [`RiNALMoModel`][multimolecule.models.RiNALMoModel].

    Defaults follow the RiNALMo [lbcb-sci/RiNALMo](https://github.com/lbcb-sci/RiNALMo) architecture.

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
            Position embedding type. Options are `"absolute"`, `"relative_key"`, `"relative_key_query"`, `"rotary"`.
            `"relative_key"` uses [Shaw et al.](https://arxiv.org/abs/1803.02155).
            `"relative_key_query"` uses [Huang et al., Method 4](https://arxiv.org/abs/2009.13658).
        is_decoder:
            Whether to use causal self-attention for decoding.
        use_cache:
            Whether to return the key/value cache in decoder mode.
        learnable_beta:
            Whether to make the swish-gate beta parameter learnable.
        token_dropout:
            Whether to zero masked token embeddings and rescale the remaining embeddings.
        head:
            Prediction head configuration.
        lm_head:
            Masked language modeling head configuration.
        add_cross_attention:
            Whether to add cross-attention in decoder mode.

    Examples:
        >>> from multimolecule import RiNALMoConfig, RiNALMoModel
        >>> configuration = RiNALMoConfig()
        >>> model = RiNALMoModel(configuration)
        >>> configuration = model.config
    """

    model_type = "rinalmo"

    def __init__(
        self,
        vocab_size: int = 28,
        hidden_size: int = 1280,
        num_hidden_layers: int = 33,
        num_attention_heads: int = 20,
        intermediate_size: int = 5120,
        hidden_act: str = "gelu",
        hidden_dropout: float = 0.1,
        attention_dropout: float = 0.1,
        max_position_embeddings: int = 1024,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1e-5,
        position_embedding_type: str = "rotary",
        is_decoder: bool = False,
        use_cache: bool = True,
        learnable_beta: bool = True,
        token_dropout: bool = True,
        head: BaseHeadConfig | None = None,
        lm_head: MaskedLMHeadConfig | None = None,
        add_cross_attention: bool = False,
        **kwargs,
    ):
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)
        validate_attention_dimensions(hidden_size, num_attention_heads)
        self.vocab_size = vocab_size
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
        self.learnable_beta = learnable_beta
        self.token_dropout = token_dropout
        self.head = BaseHeadConfig(**head) if head is not None else None
        lm_head_kwargs = dict(lm_head or {})
        lm_head_kwargs.setdefault("layer_norm_eps", layer_norm_eps)
        self.lm_head = MaskedLMHeadConfig(**lm_head_kwargs)
        self.add_cross_attention = add_cross_attention


class RiNALMoSecondaryStructureHeadConfig(BaseHeadConfig):
    r"""
    Configuration for the RNA secondary structure prediction head.

    Args:
        num_labels:
            The model predicts one score per nucleotide pair.
        problem_type:
            Loss type (`binary`, `regression`, `multiclass` or `multilabel`). Defaults to the model's task type.
        dropout:
            Dropout probability for hidden states.
        kernel_size:
            Kernel size for 2D convolutions on the contact map.
        num_layers:
            Number of convolutional layers in the head.
        num_channels:
            Number of channels in the convolutional layers.
        bias:
            Whether to include bias terms in the convolutional layers.
        activation:
            Activation function used in the head.
    """

    num_labels: int = 1
    problem_type: str | None = None
    dropout: float = 0.0
    kernel_size: int = 3
    num_layers: int = 2
    num_channels: int = 64
    bias: bool = False
    activation: str = "relu"
