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


class Esm2Config(PreTrainedConfig):
    r"""
    Configuration for [`Esm2Model`][multimolecule.models.Esm2Model].

    Defaults follow Meta's [facebook/esm2_t33_650M_UR50D](https://huggingface.co/facebook/esm2_t33_650M_UR50D)
    architecture after conversion to the MultiMolecule protein vocabulary.

    Args:
        vocab_size:
            Vocabulary size of the ESM-2 model. MultiMolecule checkpoints use the standard
            [`ProteinTokenizer`][multimolecule.ProteinTokenizer] vocabulary.
        hidden_size:
            Dimensionality of the encoder layers.
        num_hidden_layers:
            Number of Transformer layers.
        num_attention_heads:
            Number of attention heads for each attention layer.
        intermediate_size:
            Dimensionality of the feed-forward hidden layer. If `None`, defaults to four times `hidden_size`.
        hidden_act:
            The feed-forward activation. ESM-2 uses the explicit error function form of GELU.
        hidden_dropout:
            Dropout probability applied to residual branches.
        attention_dropout:
            Dropout probability applied to attention probabilities.
        max_position_embeddings:
            Maximum sequence length used for documentation and tokenizer compatibility. ESM-2 uses rotary embeddings,
            so this does not allocate learned position embeddings.
        initializer_range:
            Standard deviation of the initializer for weight matrices.
        layer_norm_eps:
            Epsilon used by layer normalization.
        rope_theta:
            Base for computing rotary frequencies.
        token_dropout:
            Whether to zero masked token embeddings and rescale the remaining embeddings.
        head:
            The configuration of the downstream prediction heads.
        lm_head:
            Masked language modeling head configuration.
    """

    model_type = "esm2"

    def __init__(
        self,
        vocab_size: int = 37,
        hidden_size: int = 1280,
        num_hidden_layers: int = 33,
        num_attention_heads: int = 20,
        intermediate_size: int | None = None,
        hidden_act: str = "gelu_python",
        hidden_dropout: float = 0.0,
        attention_dropout: float = 0.0,
        max_position_embeddings: int = 1026,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1.0e-5,
        rope_theta: float = 10000.0,
        token_dropout: bool = True,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        unk_token_id: int = 3,
        mask_token_id: int = 4,
        null_token_id: int = 5,
        head: HeadConfig | None = None,
        lm_head: MaskedLMHeadConfig | None = None,
        **kwargs,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            unk_token_id=unk_token_id,
            mask_token_id=mask_token_id,
            null_token_id=null_token_id,
            **kwargs,
        )
        validate_attention_dimensions(hidden_size, num_attention_heads)
        if (hidden_size // num_attention_heads) % 2 != 0:
            raise ValueError(
                "Rotary embeddings require an even head dimension; got "
                f"hidden_size={hidden_size}, num_attention_heads={num_attention_heads}."
            )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = 4 * hidden_size if intermediate_size is None else intermediate_size
        self.hidden_act = hidden_act
        self.hidden_dropout = hidden_dropout
        self.attention_dropout = attention_dropout
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.rope_theta = rope_theta
        self.token_dropout = token_dropout
        self.head = HeadConfig(**head) if head is not None else None
        self.lm_head = (
            MaskedLMHeadConfig(**lm_head)
            if lm_head is not None
            else MaskedLMHeadConfig(
                transform="nonlinear",
                transform_act="gelu_python",
                bias=True,
                layer_norm_eps=layer_norm_eps,
            )
        )
