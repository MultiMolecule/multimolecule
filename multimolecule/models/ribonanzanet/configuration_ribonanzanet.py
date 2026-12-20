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

from ..configuration_utils import HeadConfig, PreTrainedConfig, validate_attention_dimensions


class RibonanzaNetConfig(PreTrainedConfig):
    r"""
    Configuration for [`RibonanzaNetModel`][multimolecule.models.RibonanzaNetModel].

    Defaults follow the RibonanzaNet [Shujun-He/RibonanzaNet](https://github.com/Shujun-He/RibonanzaNet) architecture.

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
        pairwise_size:
            Dimensionality of the pairwise representation.
        pairwise_attention_size:
            Dimensionality of the pairwise attention projections.
        pairwise_intermediate_size:
            Dimensionality of the intermediate layer in the pairwise feed-forward network.
        pairwise_num_attention_heads:
            Number of attention heads for the pairwise attention layers.
        kernel_size:
            Kernel size used in convolutional components.
        use_triangular_attention:
            Whether to use triangular attention for pairwise representations.
        hidden_act:
            Activation function or name, such as `"gelu"`, `"relu"`, `"silu"` or `"gelu_new"`.
        pairwise_hidden_act:
            The non-linear activation function used in the pairwise network.
        hidden_dropout:
            Dropout probability for hidden states.
        attention_dropout:
            Dropout probability for attention weights.
        output_pairwise_states:
            Whether to return pairwise states from the encoder.
        initializer_range:
            Standard deviation for weight initialization.
        layer_norm_eps:
            Epsilon for layer normalization.
        head:
            Prediction head configuration.
        fix_attention_mask:
            Use an additive mask to exclude padding before softmax.
        fix_attention_residual:
            Apply the attention residual and layer normalization once instead of twice.
        fix_pairwise_dropout:
            Share dropout masks across rows for outgoing updates and columns for incoming updates.

    Examples:
        >>> from multimolecule import RibonanzaNetConfig, RibonanzaNetModel
        >>> configuration = RibonanzaNetConfig()
        >>> model = RibonanzaNetModel(configuration)
        >>> configuration = model.config
    """

    model_type = "ribonanzanet"

    def __init__(
        self,
        vocab_size: int = 28,
        hidden_size: int = 256,
        num_hidden_layers: int = 9,
        num_attention_heads: int = 8,
        intermediate_size: int = 1024,
        pairwise_size: int = 64,
        pairwise_attention_size: int = 32,
        pairwise_intermediate_size: int = 256,
        pairwise_num_attention_heads: int = 4,
        kernel_size: int = 5,
        use_triangular_attention: bool = False,
        hidden_act: str = "gelu",
        pairwise_hidden_act: str = "relu",
        hidden_dropout: float = 0.05,
        attention_dropout: float = 0.05,
        output_pairwise_states: bool = False,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1e-12,
        head: HeadConfig | None = None,
        fix_attention_mask: bool = False,
        fix_attention_residual: bool = False,
        fix_pairwise_dropout: bool = False,
        **kwargs,
    ):
        # No MLM head, so embedding/output tying is not applicable.
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)
        validate_attention_dimensions(hidden_size, num_attention_heads)
        if use_triangular_attention:
            validate_attention_dimensions(pairwise_size, pairwise_num_attention_heads)
        self.vocab_size = vocab_size
        self.type_vocab_size = 2
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.pairwise_size = pairwise_size
        self.pairwise_attention_size = pairwise_attention_size
        self.pairwise_intermediate_size = pairwise_intermediate_size
        self.pairwise_num_attention_heads = pairwise_num_attention_heads
        self.kernel_size = kernel_size
        self.use_triangular_attention = use_triangular_attention
        self.hidden_act = hidden_act
        self.pairwise_hidden_act = pairwise_hidden_act
        self.hidden_dropout = hidden_dropout
        self.attention_dropout = attention_dropout
        self.output_pairwise_states = output_pairwise_states
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.head = HeadConfig(**head) if head is not None else None
        self.fix_attention_mask = fix_attention_mask
        self.fix_attention_residual = fix_attention_residual
        self.fix_pairwise_dropout = fix_pairwise_dropout
