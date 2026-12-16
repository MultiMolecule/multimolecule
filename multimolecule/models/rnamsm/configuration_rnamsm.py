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


class RnaMsmConfig(PreTrainedConfig):
    r"""
    Configuration class for [`RnaMsmModel`][multimolecule.models.RnaMsmModel].

    Instantiating a configuration with defaults yields the Axial MSA Transformer
    configuration of [yikunpku/RNA-MSM](https://github.com/yikunpku/RNA-MSM).

    Args:
        vocab_size:
            Vocabulary size of the RnaMsm model.
        hidden_size:
            Dimensionality of the encoder layers and the pooler layer.
        num_hidden_layers:
            Number of axial MSA Transformer layers in the encoder.
        num_attention_heads:
            Number of attention heads for row and column self-attention.
        intermediate_size:
            Dimensionality of the feed-forward layer in each encoder block.
        hidden_act:
            Non-linear activation function (function or string) in the encoder.
        hidden_dropout:
            Dropout probability for embeddings and feed-forward layers.
        attention_dropout:
            Dropout ratio for attention probabilities and residual blocks.
        max_position_embeddings:
            Maximum sequence length (and MSA depth when ``embed_positions_msa=True``).
        initializer_range:
            Standard deviation for weight initialization.
        layer_norm_eps:
            Epsilon used by embedding and encoder output layer normalization.
        max_tokens_per_msa:
            Maximum ``num_alignments * seq_length`` tokens before inference chunking.
        embed_positions_msa:
            Whether to add learned scalar embeddings along the MSA alignment axis.
        attention_bias:
            Whether projection layers in row and column self-attention use bias terms.
        head:
            Configuration of the task prediction head.
        lm_head:
            Configuration of the masked language model head.

    Examples:
        >>> from multimolecule import RnaMsmConfig, RnaMsmModel
        >>> configuration = RnaMsmConfig()
        >>> model = RnaMsmModel(configuration)
    """

    model_type = "rnamsm"

    def __init__(
        self,
        vocab_size: int = 28,
        hidden_size: int = 768,
        num_hidden_layers: int = 10,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        hidden_act: str = "gelu",
        hidden_dropout: float = 0.1,
        attention_dropout: float = 0.1,
        max_position_embeddings: int = 1024,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1e-5,
        max_tokens_per_msa: int = 2**14,
        embed_positions_msa: bool = True,
        attention_bias: bool = True,
        head: HeadConfig | None = None,
        lm_head: MaskedLMHeadConfig | None = None,
        **kwargs,
    ):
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
        self.max_tokens_per_msa = max_tokens_per_msa
        self.embed_positions_msa = embed_positions_msa
        self.attention_bias = attention_bias
        self.head = HeadConfig(**head) if head is not None else None
        lm_head_kwargs = dict(lm_head or {})
        lm_head_kwargs.setdefault("layer_norm_eps", layer_norm_eps)
        self.lm_head = MaskedLMHeadConfig(**lm_head_kwargs)
