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

from dataclasses import dataclass
from typing import Any

import torch
from danling import NestedTensor
from torch import Tensor, nn
from transformers.activations import ACT2FN
from transformers.masking_utils import create_bidirectional_mask, packed_sequence_mask_function
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPastAndCrossAttentions,
    BaseModelOutputWithPoolingAndCrossAttentions,
    MaskedLMOutput,
    ModelOutput,
)
from transformers.modeling_utils import OutputRecorder
from transformers.processing_utils import Unpack
from transformers.pytorch_utils import apply_chunking_to_forward
from transformers.utils import TransformersKwargs
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from multimolecule.modules import (
    ContactAttentionHead,
    ContactPredictionHead,
    MaskedLMHead,
    RotaryEmbedding,
    SequencePredictionHead,
    TokenPredictionHead,
    attention_forward,
)
from multimolecule.modules.functional import token_dropout

from ..modeling_outputs import ContactPredictorOutput, SequencePredictorOutput, TokenPredictorOutput
from ..modeling_utils import PreTrainedModel
from .configuration_esm2 import Esm2Config


class Esm2PreTrainedModel(PreTrainedModel):
    config_class = Esm2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _can_record_outputs: dict[str, Any] | None = None
    _no_split_modules = ["Esm2Layer"]


class Esm2Model(Esm2PreTrainedModel):
    """
    Examples:
        >>> import torch
        >>> from multimolecule import Esm2Config, Esm2Model, ProteinTokenizer
        >>> config = Esm2Config(hidden_size=60, num_hidden_layers=2, num_attention_heads=3, intermediate_size=128)
        >>> model = Esm2Model(config)
        >>> tokenizer = ProteinTokenizer.from_pretrained("multimolecule/protein")
        >>> input = tokenizer("MVLSPADKT", return_tensors="pt")
        >>> output = model(**input)
        >>> output["last_hidden_state"].shape
        torch.Size([1, 11, 60])
        >>> output["pooler_output"].shape
        torch.Size([1, 60])
    """

    def __init__(self, config: Esm2Config, add_pooling_layer: bool = True):
        super().__init__(config)
        self.pad_token_id = config.pad_token_id
        self.gradient_checkpointing = False
        self.embeddings = Esm2Embeddings(config)
        self.rotary_embeddings = RotaryEmbedding(
            embedding_dim=config.hidden_size // config.num_attention_heads, base=config.rope_theta, persistent=True
        )
        self.encoder = Esm2Encoder(config)
        self.pooler = Esm2Pooler(config) if add_pooling_layer else None

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids: Tensor | NestedTensor | None = None,
        attention_mask: Tensor | None = None,
        sequence_id: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, ...] | BaseModelOutputWithPoolingAndCrossAttentions:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if (
            attention_mask is None
            and input_ids is not None
            and not isinstance(input_ids, NestedTensor)
            and self.pad_token_id is not None
        ):
            attention_mask = input_ids.ne(self.pad_token_id)

        embedding_output = self.embeddings(
            input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds
        )

        if isinstance(attention_mask, NestedTensor):
            attention_mask = attention_mask.tensor
        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask.expand(embedding_output.shape[:2])
        if sequence_id is not None:
            # transformers' flash mask builder drops mask functions, so sequence_id would be ignored silently.
            if "flash" in (self.config._attn_implementation or ""):
                raise ValueError(f"sequence_id is not supported with {self.config._attn_implementation}.")
            if attention_mask is not None and attention_mask.ndim == 4:
                same_sequence = sequence_id[:, None, :, None] == sequence_id[:, None, None, :]
                fill = False if attention_mask.dtype == torch.bool else float("-inf")
                attn_mask = attention_mask.masked_fill(~same_sequence, fill)
            else:
                attn_mask = create_bidirectional_mask(
                    config=self.config,
                    inputs_embeds=embedding_output,
                    attention_mask=attention_mask,
                    and_mask_function=packed_sequence_mask_function(sequence_id.expand(embedding_output.shape[:2])),
                )
        elif isinstance(embedding_output, NestedTensor) and attention_mask is None:
            attn_mask = None
        else:
            attn_mask = create_bidirectional_mask(
                config=self.config,
                inputs_embeds=embedding_output,
                attention_mask=attention_mask,
            )

        positions = torch.cumsum(torch.ones_like(embedding_output[..., 0], dtype=torch.long), dim=-1) - 1
        position_embeddings = self.rotary_embeddings.cos_sin_tables(positions, dtype=embedding_output.dtype)
        encoder_outputs = self.encoder(
            embedding_output, attention_mask=attn_mask, position_embeddings=position_embeddings, **kwargs
        )
        sequence_output = encoder_outputs.last_hidden_state
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else None

        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


class Esm2ForSequencePrediction(Esm2PreTrainedModel):
    """
    Examples:
        >>> import torch
        >>> from multimolecule import Esm2Config, Esm2ForSequencePrediction, ProteinTokenizer
        >>> config = Esm2Config(hidden_size=60, num_hidden_layers=2, num_attention_heads=3, intermediate_size=128)
        >>> model = Esm2ForSequencePrediction(config)
        >>> tokenizer = ProteinTokenizer.from_pretrained("multimolecule/protein")
        >>> input = tokenizer("MVLSPADKT", return_tensors="pt")
        >>> output = model(**input, labels=torch.tensor([[1]]))
        >>> output["logits"].shape
        torch.Size([1, 1])
        >>> output["loss"].ndim, output["loss"].requires_grad
        (0, True)
    """

    def __init__(self, config: Esm2Config):
        super().__init__(config)
        self.model = Esm2Model(config)
        self.sequence_head = SequencePredictionHead(config)
        self.head_config = self.sequence_head.config

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids: Tensor | NestedTensor | None = None,
        attention_mask: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
        labels: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, ...] | SequencePredictorOutput:
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )

        output = self.sequence_head(outputs, labels)
        logits, loss = output.logits, output.loss

        return SequencePredictorOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class Esm2ForTokenPrediction(Esm2PreTrainedModel):
    """
    Examples:
        >>> import torch
        >>> from multimolecule import Esm2Config, Esm2ForTokenPrediction, ProteinTokenizer
        >>> config = Esm2Config(hidden_size=60, num_hidden_layers=2, num_attention_heads=3, intermediate_size=128)
        >>> model = Esm2ForTokenPrediction(config)
        >>> tokenizer = ProteinTokenizer.from_pretrained("multimolecule/protein")
        >>> input = tokenizer("MVLSPADKT", return_tensors="pt")
        >>> output = model(**input, labels=torch.randint(2, (1, 9)))
        >>> output["logits"].shape
        torch.Size([1, 9, 1])
        >>> output["loss"].ndim, output["loss"].requires_grad
        (0, True)
    """

    def __init__(self, config: Esm2Config):
        super().__init__(config)
        self.model = Esm2Model(config, add_pooling_layer=False)
        self.token_head = TokenPredictionHead(config)
        self.head_config = self.token_head.config

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids: Tensor | NestedTensor | None = None,
        attention_mask: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
        labels: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, ...] | TokenPredictorOutput:
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )

        output = self.token_head(outputs, attention_mask, input_ids, labels)
        logits, loss = output.logits, output.loss

        return TokenPredictorOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class Esm2ForContactPrediction(Esm2PreTrainedModel):
    """
    Examples:
        >>> import torch
        >>> from multimolecule import Esm2Config, Esm2ForContactPrediction, ProteinTokenizer
        >>> config = Esm2Config(hidden_size=60, num_hidden_layers=2, num_attention_heads=3, intermediate_size=128)
        >>> model = Esm2ForContactPrediction(config)
        >>> tokenizer = ProteinTokenizer.from_pretrained("multimolecule/protein")
        >>> input = tokenizer("MVLSPADKT", return_tensors="pt")
        >>> output = model(**input, labels=torch.randint(2, (1, 9, 9)))
        >>> output["logits"].shape
        torch.Size([1, 9, 9, 1])
        >>> output["loss"].ndim, output["loss"].requires_grad
        (0, True)
    """

    def __init__(self, config: Esm2Config):
        super().__init__(config)
        self.model = Esm2Model(config, add_pooling_layer=False)
        self.contact_head = ContactPredictionHead(config)
        self.head_config = self.contact_head.config
        self.require_attentions = self.contact_head.require_attentions

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids: Tensor | NestedTensor | None = None,
        attention_mask: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
        labels: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, ...] | ContactPredictorOutput:
        if self.require_attentions:
            kwargs["output_attentions"] = True
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )

        output = self.contact_head(outputs, attention_mask, input_ids, labels)
        logits, loss = output.logits, output.loss

        return ContactPredictorOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class Esm2ForMaskedLM(Esm2PreTrainedModel):
    """
    Examples:
        >>> import torch
        >>> from multimolecule import Esm2Config, Esm2ForMaskedLM, ProteinTokenizer
        >>> config = Esm2Config(hidden_size=60, num_hidden_layers=2, num_attention_heads=3, intermediate_size=128)
        >>> model = Esm2ForMaskedLM(config)
        >>> tokenizer = ProteinTokenizer.from_pretrained("multimolecule/protein")
        >>> input = tokenizer("MVLSPADKT", return_tensors="pt")
        >>> output = model(**input, labels=input["input_ids"])
        >>> output["logits"].shape
        torch.Size([1, 11, 37])
        >>> output["loss"].ndim, output["loss"].requires_grad
        (0, True)
    """

    _tied_weights_keys = {"lm_head.decoder.weight": "model.embeddings.word_embeddings.weight"}

    def __init__(self, config: Esm2Config):
        super().__init__(config)
        self.model = Esm2Model(config, add_pooling_layer=False)
        self.lm_head = MaskedLMHead(config)

        # Initialize weights and apply final processing
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head.decoder

    def set_output_embeddings(self, embeddings):
        self.lm_head.decoder = embeddings
        if hasattr(self.lm_head, "bias"):
            self.lm_head.bias = embeddings.bias

    @can_return_tuple
    def forward(
        self,
        input_ids: Tensor | NestedTensor | None = None,
        attention_mask: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
        labels: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, ...] | MaskedLMOutput:
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )

        output = self.lm_head(outputs, labels)
        logits, loss = output.logits, output.loss

        return MaskedLMOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class Esm2ForPreTraining(Esm2ForMaskedLM):
    """
    Examples:
        >>> import torch
        >>> from multimolecule import Esm2Config, Esm2ForPreTraining, ProteinTokenizer
        >>> config = Esm2Config(hidden_size=60, num_hidden_layers=2, num_attention_heads=3, intermediate_size=128)
        >>> model = Esm2ForPreTraining(config)
        >>> tokenizer = ProteinTokenizer.from_pretrained("multimolecule/protein")
        >>> input = tokenizer("MVLSPADKT", return_tensors="pt")
        >>> output = model(**input, labels_lm=input["input_ids"])
        >>> output["logits_lm"].shape
        torch.Size([1, 11, 37])
        >>> output["logits_contact"].shape
        torch.Size([1, 9, 9, 1])
    """

    def __init__(self, config: Esm2Config):
        super().__init__(config)
        self.pair_head = Esm2PairHead(config)

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    def forward(  # type: ignore[override]
        self,
        input_ids: Tensor | NestedTensor | None = None,
        attention_mask: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
        labels_lm: Tensor | None = None,
        labels_contact: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, ...] | Esm2ForPreTrainingOutput:
        kwargs["output_attentions"] = True
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )

        output_lm = self.lm_head(outputs, labels=labels_lm)
        logits_lm, loss_lm = output_lm.logits, output_lm.loss

        output_contact = self.pair_head(outputs, attention_mask, input_ids, labels=labels_contact)
        logits_contact, loss_contact = output_contact.logits, output_contact.loss

        losses = tuple(loss for loss in (loss_lm, loss_contact) if loss is not None)
        loss = torch.mean(torch.stack(losses)) if losses else None

        return Esm2ForPreTrainingOutput(
            loss=loss,
            logits_lm=logits_lm,
            loss_lm=loss_lm,
            logits_contact=logits_contact,
            loss_contact=loss_contact,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class Esm2Embeddings(nn.Module):
    """Token embeddings for ESM-2."""

    def __init__(self, config: Esm2Config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.token_dropout = config.token_dropout
        self.mask_token_id = config.mask_token_id

    def forward(
        self,
        input_ids: Tensor | NestedTensor | None = None,
        attention_mask: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
    ) -> Tensor | NestedTensor:
        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        if self.token_dropout:
            inputs_embeds = token_dropout(inputs_embeds, input_ids, attention_mask, self.mask_token_id)
        if attention_mask is not None and not isinstance(inputs_embeds, NestedTensor) and attention_mask.ndim == 2:
            inputs_embeds = inputs_embeds * attention_mask.unsqueeze(-1)
        return inputs_embeds


class Esm2Encoder(nn.Module):
    def __init__(self, config: Esm2Config):
        super().__init__()
        self.config = config
        self.layer = nn.ModuleList([Esm2Layer(config, layer_idx=i) for i in range(config.num_hidden_layers)])
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPastAndCrossAttentions:
        for layer_module in self.layer:
            hidden_states = layer_module(
                hidden_states,
                attention_mask,
                **kwargs,
            )
        hidden_states = self.layer_norm(hidden_states)

        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            cache=None,
        )


class Esm2Layer(GradientCheckpointingLayer):
    def __init__(self, config: Esm2Config, layer_idx: int | None = None):
        super().__init__()
        self.chunk_size_feed_forward = getattr(config, "chunk_size_feed_forward", 0)
        self.seq_len_dim = 1
        self.attention = Esm2Attention(config, layer_idx=layer_idx)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.intermediate = Esm2Intermediate(config)
        self.output = Esm2Output(config)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Tensor:
        attention_output, _ = self.attention(
            hidden_states,
            attention_mask=attention_mask,
            **kwargs,
        )
        layer_output = apply_chunking_to_forward(
            self.feed_forward_chunk, self.chunk_size_feed_forward, self.seq_len_dim, attention_output
        )
        return layer_output

    def feed_forward_chunk(self, attention_output: Tensor) -> Tensor:
        attention_output_ln = self.layer_norm(attention_output)
        intermediate_output = self.intermediate(attention_output_ln)
        layer_output = self.output(intermediate_output, attention_output)
        return layer_output


class Esm2Attention(nn.Module):
    def __init__(self, config: Esm2Config, layer_idx: int | None = None):
        super().__init__()
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self = Esm2SelfAttention(config, layer_idx=layer_idx)
        self.output = Esm2SelfOutput(config)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, Tensor | None]:
        hidden_states_ln = self.layer_norm(hidden_states)
        attention_output, attn_weights = self.self(
            hidden_states_ln,
            attention_mask=attention_mask,
            **kwargs,
        )
        attention_output = self.output(attention_output, hidden_states)
        return attention_output, attn_weights


class Esm2SelfAttention(nn.Module):
    """Multi-headed self-attention with rotary position embeddings."""

    def __init__(self, config: Esm2Config, layer_idx: int | None = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_attention_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.is_causal = False

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        self.dropout = nn.Dropout(config.attention_dropout)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        attention_mask: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, self.num_attention_heads, self.head_dim)

        query_states = self.query(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.key(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.value(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        query_states = RotaryEmbedding.apply_rotary(query_states * self.scaling, cos, sin)
        key_states = RotaryEmbedding.apply_rotary(key_states, cos, sin)

        attn_output, attn_weights = attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            attn_implementation="eager" if kwargs.get("output_attentions") else self.config._attn_implementation,
            dropout=0.0 if not self.training else self.dropout.p,
            scaling=1.0,
            is_causal=self.is_causal,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, self.all_head_size).contiguous()
        return attn_output, attn_weights


class Esm2SelfOutput(nn.Module):
    def __init__(self, config: Esm2Config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, hidden_states: Tensor, input_tensor: Tensor) -> Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = hidden_states + input_tensor
        return hidden_states


class Esm2Intermediate(nn.Module):
    def __init__(self, config: Esm2Config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        self.activation = ACT2FN[config.hidden_act] if isinstance(config.hidden_act, str) else config.hidden_act

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.activation(hidden_states)
        return hidden_states


class Esm2Output(nn.Module):
    def __init__(self, config: Esm2Config):
        super().__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, hidden_states: Tensor, input_tensor: Tensor) -> Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = hidden_states + input_tensor
        return hidden_states


class Esm2Pooler(nn.Module):
    def __init__(self, config: Esm2Config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, hidden_states: Tensor) -> Tensor:
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        return self.activation(pooled_output)


class Esm2PairHead(ContactAttentionHead):
    def _prepare_contact_map(self, contact_map: Tensor) -> Tensor:
        # The released regression weights expect the sum of both directions before APC.
        return self.average_product_correct(contact_map + contact_map.transpose(1, 2))


Esm2PreTrainedModel._can_record_outputs = {
    "hidden_states": Esm2Layer,
    "attentions": OutputRecorder(Esm2Attention, index=1, layer_name="attention"),
}


@dataclass
class Esm2ForPreTrainingOutput(ModelOutput):
    r"""Outputs of the ESM-2 masked language modeling and contact prediction heads."""

    loss: torch.FloatTensor | None = None
    logits_lm: torch.FloatTensor | None = None
    loss_lm: torch.FloatTensor | None = None
    logits_contact: torch.FloatTensor | None = None
    loss_contact: torch.FloatTensor | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None
