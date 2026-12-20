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

import math
from dataclasses import dataclass, replace
from typing import Any
from warnings import warn

import torch
from danling import NestedTensor
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import ModelOutput
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults

from multimolecule.modules import (
    ContactAttentionHead,
    ContactPredictionHead,
    HeadConfig,
    MaskedLMHead,
    SequencePredictionHead,
    TokenPredictionHead,
)

from ..modeling_utils import PreTrainedModel
from .configuration_rnamsm import RnaMsmConfig


class RnaMsmPreTrainedModel(PreTrainedModel):
    config_class = RnaMsmConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    # Axial MSA attention uses 4D (B, R, C, D) states and cross-alignment row
    # aggregation that ALL_ATTENTION_FUNCTIONS (sdpa / flash_attn / flex_attn) cannot express,
    # so the _supports_* attention-backend flags are intentionally not declared.
    _can_record_outputs: dict[str, Any] | None = None
    _no_split_modules = ["RnaMsmAxialLayer", "RnaMsmEmbeddings"]

    @torch.no_grad()
    def _init_weights(self, module: nn.Module):
        super()._init_weights(module)
        if isinstance(module, RnaMsmEmbeddings):
            # `position_ids` is a non-persistent buffer; under transformers v5 meta-init it
            # stays on the meta device after `from_pretrained`, so populate it here.
            init.copy_(module.position_ids, torch.arange(1, module.position_ids.shape[-1] + 1).expand((1, -1)))


def _unpack_msa(input_ids: NestedTensor) -> tuple[Tensor, Tensor]:
    ids, mask = input_ids.tensor_mask
    # For equal sequence lengths, NestedTensor supplies a mask over alignment rows.
    if mask.ndim < ids.ndim:
        mask = mask.unsqueeze(-1).expand_as(ids)
    return ids, mask


def _query_inputs(
    outputs: RnaMsmModelOutputWithPooling, attention_mask: Tensor | None, input_ids: Tensor | NestedTensor | None
) -> tuple[RnaMsmModelOutputWithPooling, Tensor | None, Tensor | None]:
    """Select the query sequence for residue predictions. Row attention already aggregates all alignments."""
    if isinstance(input_ids, NestedTensor):
        input_ids, attention_mask = _unpack_msa(input_ids)
    if outputs.last_hidden_state.ndim == 4:
        outputs = replace(outputs, last_hidden_state=outputs.last_hidden_state[:, 0])
    if input_ids is not None and input_ids.ndim == 3:
        input_ids = input_ids[:, 0]
    if attention_mask is not None:
        if attention_mask.ndim == 3:
            attention_mask = attention_mask[:, 0]
        attention_mask = attention_mask.to(device=outputs.last_hidden_state.device, dtype=torch.bool)
        attention_mask = attention_mask.expand(outputs.last_hidden_state.shape[:2])
    elif input_ids is None:
        attention_mask = outputs.last_hidden_state.new_ones(outputs.last_hidden_state.shape[:2], dtype=torch.bool)
    return outputs, attention_mask, input_ids


class RnaMsmModel(RnaMsmPreTrainedModel):
    """
    The first row of each alignment is the query sequence. The pooler and downstream prediction heads
    use this sequence. Hidden states and masked language model logits retain all rows.

    Examples:
        Aligned sequences with the same padding can share a mask of shape
        `(batch_size, sequence_length)` or `(batch_size, 1, sequence_length)`.

        >>> import torch
        >>> from multimolecule import RnaMsmConfig, RnaMsmModel, RnaTokenizer
        >>> config = RnaMsmConfig(
        ...     hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64, max_tokens_per_msa=8
        ... )
        >>> model = RnaMsmModel(config).eval()
        >>> msa = RnaTokenizer()(["ACGUN", "ACGUU"], padding="max_length", max_length=8, return_tensors="pt")
        >>> input_ids = msa["input_ids"].unsqueeze(0)
        >>> mask = msa["attention_mask"].unsqueeze(0)
        >>> with torch.no_grad():
        ...     output = model(input_ids, attention_mask=mask[:, :1])
        ...     detailed = model(input_ids, attention_mask=mask, output_attentions=True)
        >>> output.last_hidden_state.shape
        torch.Size([1, 2, 8, 32])
        >>> torch.testing.assert_close(output.last_hidden_state, detailed.last_hidden_state)
    """

    def __init__(self, config: RnaMsmConfig, add_pooling_layer: bool = True):
        super().__init__(config)
        self.pad_token_id = config.pad_token_id
        self.embeddings = RnaMsmEmbeddings(config)
        self.encoder = RnaMsmEncoder(config)
        self.pooler = RnaMsmPooler(config) if add_pooling_layer else None

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    # `@capture_outputs` is intentionally not used: RnaMsmEncoder accumulates hidden_states /
    # col_attentions / row_attentions tuples directly into RnaMsmModelOutput, so transformers'
    # OutputRecorder machinery (and the _can_record_outputs registry) is not needed.
    @merge_with_config_defaults
    @can_return_tuple
    def forward(
        self,
        input_ids: Tensor | NestedTensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
        output_hidden_states: bool | None = None,
        output_attentions: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, ...] | RnaMsmModelOutputWithPooling:
        # MSA-style row/column attention path requires dense (batch, seq, feature) tensors;
        # materialise NestedTensor to dense + mask up front rather than threading it through.
        if isinstance(input_ids, NestedTensor):
            input_ids, attention_mask = _unpack_msa(input_ids)
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        if inputs_embeds is not None and isinstance(inputs_embeds, NestedTensor):
            raise TypeError("RnaMsmModel does not support NestedTensor inputs_embeds")
        if input_ids is not None:
            input_shape = input_ids.size()
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        if len(input_shape) not in {2, 3}:
            raise ValueError(
                "RNA-MSM expects input_ids with shape (batch_size, sequence_length) or "
                "(batch_size, num_alignments, sequence_length), "
                f"but got {tuple(input_shape)}."
            )
        device = input_ids.device if input_ids is not None else inputs_embeds.device  # type: ignore[union-attr]

        if attention_mask is None:
            if input_ids is not None and self.pad_token_id is not None:
                attention_mask = input_ids.ne(self.pad_token_id)
            else:
                attention_mask = torch.ones(input_shape, device=device, dtype=torch.bool)
                warn(
                    "attention_mask is not specified, and cannot be inferred from input_ids."
                    "Assuming all tokens are not masked.",
                    stacklevel=2,
                )
        else:
            attention_mask = attention_mask.to(device=device, dtype=torch.bool)

        # Automatically unsqueeze input for single sequence inputs
        # RNA-MSM expects inputs with MSA
        unsqueeze_input = len(input_shape) == 2
        if unsqueeze_input:
            if input_ids is not None:
                input_ids = input_ids.unsqueeze(1)
            if inputs_embeds is not None:
                inputs_embeds = inputs_embeds.unsqueeze(1)
            if position_ids is not None and position_ids.ndim == 2:
                position_ids = position_ids.unsqueeze(1)

        if attention_mask.ndim == 2:
            attention_mask = attention_mask.unsqueeze(1)

        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions

        embedding_output = self.embeddings(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
        )
        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            **kwargs,
        )
        sequence_output = encoder_outputs.last_hidden_state
        pooled_output = self.pooler(sequence_output[:, 0]) if self.pooler is not None else None
        if unsqueeze_input:
            sequence_output = sequence_output.squeeze(1)

        return RnaMsmModelOutputWithPooling(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            col_attentions=encoder_outputs.col_attentions,
            row_attentions=encoder_outputs.row_attentions,
        )


class RnaMsmForSequencePrediction(RnaMsmPreTrainedModel):
    """
    Examples:
        >>> import torch
        >>> from multimolecule import RnaMsmConfig, RnaMsmForSequencePrediction, RnaTokenizer
        >>> config = RnaMsmConfig()
        >>> model = RnaMsmForSequencePrediction(config)
        >>> tokenizer = RnaTokenizer.from_pretrained("multimolecule/rna")
        >>> input = tokenizer("ACGUN", return_tensors="pt")
        >>> output = model(**input, labels=torch.tensor([[1]]))
        >>> output["logits"].shape
        torch.Size([1, 1])
        >>> output["loss"].ndim, output["loss"].requires_grad
        (0, True)
    """

    def __init__(self, config: RnaMsmConfig):
        super().__init__(config)
        self.model = RnaMsmModel(config)
        self.sequence_head = SequencePredictionHead(config)
        self.head_config = self.sequence_head.config

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids: Tensor | NestedTensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
        labels: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, ...] | RnaMsmSequencePredictorOutput:
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )

        output = self.sequence_head(outputs, labels)
        logits, loss = output.logits, output.loss

        return RnaMsmSequencePredictorOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            col_attentions=outputs.col_attentions,
            row_attentions=outputs.row_attentions,
        )


class RnaMsmForTokenPrediction(RnaMsmPreTrainedModel):
    """
    Examples:
        >>> import torch
        >>> from multimolecule import RnaMsmConfig, RnaMsmForTokenPrediction, RnaTokenizer
        >>> config = RnaMsmConfig()
        >>> model = RnaMsmForTokenPrediction(config)
        >>> tokenizer = RnaTokenizer.from_pretrained("multimolecule/rna")
        >>> input = tokenizer("ACGUN", return_tensors="pt")
        >>> output = model(**input, labels=torch.randint(2, (1, 5)))
        >>> output["logits"].shape
        torch.Size([1, 5, 1])
        >>> output["loss"].ndim, output["loss"].requires_grad
        (0, True)
    """

    def __init__(self, config: RnaMsmConfig):
        super().__init__(config)
        self.model = RnaMsmModel(config, add_pooling_layer=False)
        self.token_head = TokenPredictionHead(config)
        self.head_config = self.token_head.config

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids: Tensor | NestedTensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
        labels: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, ...] | RnaMsmTokenPredictorOutput:
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )

        output = self.token_head(*_query_inputs(outputs, attention_mask, input_ids), labels=labels)
        logits, loss = output.logits, output.loss

        return RnaMsmTokenPredictorOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            col_attentions=outputs.col_attentions,
            row_attentions=outputs.row_attentions,
        )


class RnaMsmForContactPrediction(RnaMsmPreTrainedModel):
    """
    Examples:
        >>> import torch
        >>> from multimolecule import RnaMsmConfig, RnaMsmForContactPrediction, RnaTokenizer
        >>> config = RnaMsmConfig()
        >>> model = RnaMsmForContactPrediction(config)
        >>> tokenizer = RnaTokenizer.from_pretrained("multimolecule/rna")
        >>> input = tokenizer("ACGUN", return_tensors="pt")
        >>> output = model(**input, labels=torch.randint(2, (1, 5, 5)))
        >>> output["logits"].shape
        torch.Size([1, 5, 5, 1])
        >>> output["loss"].ndim, output["loss"].requires_grad
        (0, True)
    """

    def __init__(self, config: RnaMsmConfig):
        super().__init__(config)
        self.model = RnaMsmModel(config, add_pooling_layer=False)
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
        position_ids: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
        labels: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, ...] | RnaMsmContactPredictorOutput:
        if self.require_attentions:
            kwargs["output_attentions"] = True
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )

        output = self.contact_head(*_query_inputs(outputs, attention_mask, input_ids), labels=labels)
        logits, loss = output.logits, output.loss

        return RnaMsmContactPredictorOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            col_attentions=outputs.col_attentions,
            row_attentions=outputs.row_attentions,
        )


class RnaMsmForMaskedLM(RnaMsmPreTrainedModel):
    """
    Examples:
        >>> import torch
        >>> from multimolecule import RnaMsmConfig, RnaMsmForMaskedLM, RnaTokenizer
        >>> config = RnaMsmConfig()
        >>> model = RnaMsmForMaskedLM(config)
        >>> tokenizer = RnaTokenizer.from_pretrained("multimolecule/rna")
        >>> input = tokenizer("ACGUN", return_tensors="pt")
        >>> output = model(**input, labels=input["input_ids"])
        >>> output["logits"].shape
        torch.Size([1, 7, 28])
        >>> output["loss"].ndim, output["loss"].requires_grad
        (0, True)
    """

    _tied_weights_keys = {"lm_head.decoder.weight": "model.embeddings.word_embeddings.weight"}

    def __init__(self, config: RnaMsmConfig):
        super().__init__(config)
        self.model = RnaMsmModel(config, add_pooling_layer=False)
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
        position_ids: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
        labels: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, ...] | RnaMsmForMaskedLMOutput:
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )

        output = self.lm_head(outputs, labels)
        logits, loss = output.logits, output.loss

        return RnaMsmForMaskedLMOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            col_attentions=outputs.col_attentions,
            row_attentions=outputs.row_attentions,
        )


def _structure_head(config: RnaMsmConfig) -> ContactAttentionHead:
    """The pretrained projection emits one logit per pair. Only its loss weight is configurable."""
    loss_weight = config.head.get("loss_weight") if config.head is not None else None
    head = HeadConfig(output_name="row_attentions", num_labels=1, bias=True, loss_weight=loss_weight)
    return ContactAttentionHead(config, head)


class RnaMsmForPreTraining(RnaMsmForMaskedLM):
    """
    Predict masked tokens in every alignment row and secondary structure for the query sequence.

    Examples:
        >>> import torch
        >>> from multimolecule import RnaMsmConfig, RnaMsmForPreTraining, RnaTokenizer
        >>> config = RnaMsmConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64)
        >>> model = RnaMsmForPreTraining(config)
        >>> msa = RnaTokenizer()(["ACGUN", "ACGUU"], return_tensors="pt")
        >>> input_ids = msa["input_ids"].unsqueeze(0)
        >>> output = model(input_ids, attention_mask=msa["attention_mask"][:1], labels_lm=input_ids)
        >>> output["loss"].ndim, output["loss"].requires_grad
        (0, True)
        >>> output["logits_lm"].shape
        torch.Size([1, 2, 7, 28])
        >>> output["logits_ss"].shape
        torch.Size([1, 5, 5, 1])
    """

    def __init__(self, config: RnaMsmConfig):
        super().__init__(config)
        self.ss_head = _structure_head(config)
        self.require_attentions = self.ss_head.require_attentions

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    def forward(  # type: ignore[override]
        self,
        input_ids: Tensor | NestedTensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
        labels_lm: Tensor | None = None,
        labels_contact: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, ...] | RnaMsmForPreTrainingOutput:
        if self.require_attentions:
            if kwargs.get("output_attentions") is False:
                warn("The contact head requires attentions, overriding output_attentions=False.", stacklevel=1)
            kwargs["output_attentions"] = True
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )

        output_lm = self.lm_head(outputs, labels=labels_lm)
        logits_lm, loss_lm = output_lm.logits, output_lm.loss

        output_ss = self.ss_head(*_query_inputs(outputs, attention_mask, input_ids), labels=labels_contact)
        logits_ss, loss_ss = output_ss.logits, output_ss.loss

        losses = tuple(l for l in (loss_lm, loss_ss) if l is not None)  # noqa: E741
        loss = torch.mean(torch.stack(losses)) if losses else None

        return RnaMsmForPreTrainingOutput(
            loss=loss,
            logits_lm=logits_lm,
            loss_lm=loss_lm,
            logits_ss=logits_ss,
            loss_ss=loss_ss,
            hidden_states=outputs.hidden_states,
            col_attentions=outputs.col_attentions,
            row_attentions=outputs.row_attentions,
        )


class RnaMsmForSecondaryStructurePrediction(RnaMsmPreTrainedModel):
    """
    Examples:
        >>> import torch
        >>> from multimolecule import RnaMsmConfig, RnaMsmForSecondaryStructurePrediction, RnaTokenizer
        >>> config = RnaMsmConfig()
        >>> model = RnaMsmForSecondaryStructurePrediction(config)
        >>> tokenizer = RnaTokenizer.from_pretrained("multimolecule/rna")
        >>> input = tokenizer("ACGUN", return_tensors="pt")
        >>> output = model(**input)
        >>> output["logits"].shape
        torch.Size([1, 5, 5, 1])
    """

    def __init__(self, config: RnaMsmConfig):
        super().__init__(config)
        self.model = RnaMsmModel(config, add_pooling_layer=False)
        self.ss_head = _structure_head(config)
        self.require_attentions = self.ss_head.require_attentions

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids: Tensor | NestedTensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
        labels: Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, ...] | RnaMsmContactPredictorOutput:
        if self.require_attentions:
            if kwargs.get("output_attentions") is False:
                warn("The contact head requires attentions, overriding output_attentions=False.", stacklevel=1)
            kwargs["output_attentions"] = True
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )

        output = self.ss_head(*_query_inputs(outputs, attention_mask, input_ids), labels=labels)
        logits, loss = output.logits, output.loss

        return RnaMsmContactPredictorOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            col_attentions=outputs.col_attentions,
            row_attentions=outputs.row_attentions,
        )


class RnaMsmEmbeddings(nn.Module):
    def __init__(self, config: RnaMsmConfig):
        super().__init__()
        self.pad_token_id = config.pad_token_id
        self.max_position_embeddings = config.max_position_embeddings
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.position_embeddings = RnaMsmLearnedPositionalEmbedding(
            self.max_position_embeddings, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.register_buffer(
            "position_ids", torch.arange(self.max_position_embeddings).expand((1, -1)) + 1, persistent=False
        )
        if config.embed_positions_msa:
            self.msa_embeddings = nn.Parameter(
                0.01 * torch.randn(1, self.max_position_embeddings, 1, 1), requires_grad=True
            )
        else:
            self.register_parameter("msa_embeddings", None)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(
        self,
        input_ids: Tensor | NestedTensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        inputs_embeds: Tensor | NestedTensor | None = None,
    ):
        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]  # type: ignore[union-attr]
        _, num_alignments, seq_length = input_shape

        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("input_ids must be provided when inputs_embeds is not provided")
            inputs_embeds = self.word_embeddings(input_ids)

        if position_ids is None:
            position_ids = self.position_ids[:, :seq_length]
            if attention_mask is not None:
                position_ids = position_ids * attention_mask
        position_embeddings = self.position_embeddings(position_ids)

        embeddings = inputs_embeds + position_embeddings.expand_as(inputs_embeds)

        if self.msa_embeddings is not None:
            if num_alignments > self.max_position_embeddings:
                raise RuntimeError(
                    "Using model with MSA position embedding trained on maximum MSA "
                    f"depth of {self.max_position_embeddings}, but received {num_alignments} alignments."
                )
            embeddings += self.msa_embeddings[:, :num_alignments]

        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        if attention_mask is not None:
            embeddings = (embeddings * attention_mask.expand(input_shape).unsqueeze(-1)).to(embeddings.dtype)
        return embeddings


class RnaMsmLearnedPositionalEmbedding(nn.Embedding):
    """
    This module learns positional embeddings up to a fixed maximum size.
    Padding ids are ignored by either offsetting based on padding_idx
    or by setting padding_idx to None and ensuring that the appropriate
    position ids are passed to the forward function.
    """

    def __init__(self, num_embeddings: int, *args, **kwargs):
        num_embeddings += 2
        super().__init__(num_embeddings, *args, **kwargs)
        self.max_positions = num_embeddings

    def forward(self, position_ids: torch.LongTensor) -> Tensor:
        """Input is expected to be of size [bsz x seq_length]."""

        # Reproduces an upstream off-by-one position shift; required for checkpoint compatibility.
        return super().forward(position_ids + 1)


class RnaMsmEncoder(nn.Module):
    """Axial MSA Transformer encoder operating on batch-first ``(B, R, C, D)`` states."""

    def __init__(self, config: RnaMsmConfig):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.layer = nn.ModuleList([RnaMsmAxialLayer(config) for _ in range(config.num_hidden_layers)])
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> RnaMsmModelOutput:
        key_padding_mask = (~attention_mask.bool()).expand(hidden_states.shape[:3])
        all_hidden_states: list[Tensor] = []
        all_col_attentions: list[Tensor] = []
        all_row_attentions: list[Tensor] = []

        for layer_module in self.layer:
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
            hidden_states, col_attn, row_attn = layer_module(
                hidden_states,
                key_padding_mask=key_padding_mask,
                output_attentions=output_attentions,
                **kwargs,
            )
            if output_attentions:
                if col_attn is not None:
                    all_col_attentions.append(col_attn)
                if row_attn is not None:
                    all_row_attentions.append(row_attn)

        hidden_states = self.layer_norm(hidden_states)
        if output_hidden_states:
            all_hidden_states.append(hidden_states)
        return RnaMsmModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=tuple(all_hidden_states) if output_hidden_states else None,
            col_attentions=tuple(all_col_attentions) if output_attentions else None,
            row_attentions=tuple(all_row_attentions) if output_attentions else None,
        )


class RnaMsmRowSelfAttention(nn.Module):
    """Tied row self-attention over ``(B, R, C, D)`` MSA representations."""

    def __init__(self, config: RnaMsmConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.scaling = self.attention_head_size**-0.5
        self.max_tokens_per_msa = config.max_tokens_per_msa

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.dropout = nn.Dropout(config.attention_dropout)

    def compute_attention_weights(
        self,
        hidden_states: Tensor,
        scaling: float | Tensor,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        batch_size, num_rows, num_cols, _ = hidden_states.size()
        heads, head_dim = self.num_attention_heads, self.attention_head_size
        q = self.q_proj(hidden_states).view(batch_size, num_rows, num_cols, heads, head_dim) * scaling
        k = self.k_proj(hidden_states).view(batch_size, num_rows, num_cols, heads, head_dim)
        if key_padding_mask is not None:
            # Zero out padded aligned positions before summing across the alignment axis.
            q = q.masked_fill(key_padding_mask[..., None, None], 0.0)
        q_flat = q.permute(0, 3, 2, 1, 4).reshape(batch_size, heads, num_cols, num_rows * head_dim)
        k_flat = k.permute(0, 3, 2, 1, 4).reshape(batch_size, heads, num_cols, num_rows * head_dim)
        return torch.matmul(q_flat, k_flat.transpose(-1, -2))

    def compute_attention_update(
        self,
        hidden_states: Tensor,
        attention_probs: Tensor,
    ) -> Tensor:
        batch_size, num_rows, num_cols, hidden_size = hidden_states.size()
        heads, head_dim = self.num_attention_heads, self.attention_head_size
        v = self.v_proj(hidden_states).view(batch_size, num_rows, num_cols, heads, head_dim)
        v_flat = v.permute(0, 3, 2, 1, 4).reshape(batch_size, heads, num_cols, num_rows * head_dim)
        context = torch.matmul(attention_probs, v_flat)
        context = context.view(batch_size, heads, num_cols, num_rows, head_dim).permute(0, 3, 2, 1, 4)
        return self.out_proj(context.reshape(batch_size, num_rows, num_cols, hidden_size))

    def forward(
        self,
        hidden_states: Tensor,
        key_padding_mask: Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        _, num_rows, num_cols, _ = hidden_states.size()
        if key_padding_mask is None:
            scaling = self.scaling / math.sqrt(num_rows)
        else:
            depth = (~key_padding_mask.all(dim=-1)).sum(dim=1, dtype=hidden_states.dtype)
            scaling = (self.scaling / depth.clamp_min(1).sqrt()).view(-1, 1, 1, 1, 1)
        chunked = num_rows * num_cols > self.max_tokens_per_msa and not torch.is_grad_enabled()
        if chunked:
            max_rows = max(1, self.max_tokens_per_msa // num_cols)
            attention_scores: Tensor | None = None
            for start in range(0, num_rows, max_rows):
                chunk_scores = self.compute_attention_weights(
                    hidden_states[:, start : start + max_rows],
                    scaling,
                    key_padding_mask=(
                        key_padding_mask[:, start : start + max_rows] if key_padding_mask is not None else None
                    ),
                )
                attention_scores = chunk_scores if attention_scores is None else attention_scores + chunk_scores
            assert attention_scores is not None
        else:
            attention_scores = self.compute_attention_weights(hidden_states, scaling, key_padding_mask)

        if key_padding_mask is not None:
            attention_scores = attention_scores.masked_fill(
                key_padding_mask[:, 0, None, None, :],
                torch.finfo(attention_scores.dtype).min * 0.5,
            )

        attention_probs = self.dropout(attention_scores.softmax(dim=-1))
        if chunked:
            context_layer = torch.cat(
                [
                    self.compute_attention_update(hidden_states[:, start : start + max_rows], attention_probs)
                    for start in range(0, num_rows, max_rows)
                ],
                dim=1,
            )
        else:
            context_layer = self.compute_attention_update(hidden_states, attention_probs)
        return context_layer, attention_probs if output_attentions else None


class RnaMsmColumnSelfAttention(nn.Module):
    """Column self-attention along the MSA alignment axis over ``(B, R, C, D)`` states."""

    def __init__(self, config: RnaMsmConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.scaling = self.attention_head_size**-0.5
        self.max_tokens_per_msa = config.max_tokens_per_msa

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.dropout = nn.Dropout(config.attention_dropout)

    def compute_attention_update(
        self,
        hidden_states: Tensor,
        key_padding_mask: Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        batch_size, num_rows, num_cols, hidden_size = hidden_states.size()
        heads, head_dim = self.num_attention_heads, self.attention_head_size
        if num_rows == 1:
            context_layer = self.out_proj(self.v_proj(hidden_states))
            attention_probs = hidden_states.new_ones((batch_size, heads, num_cols, 1, 1)) if output_attentions else None
            return context_layer, attention_probs

        q = self.q_proj(hidden_states).view(batch_size, num_rows, num_cols, heads, head_dim).permute(0, 2, 3, 1, 4)
        k = self.k_proj(hidden_states).view(batch_size, num_rows, num_cols, heads, head_dim).permute(0, 2, 3, 1, 4)
        v = self.v_proj(hidden_states).view(batch_size, num_rows, num_cols, heads, head_dim).permute(0, 2, 3, 1, 4)

        if not output_attentions:
            q_sdpa = q.reshape(batch_size * num_cols, heads, num_rows, head_dim)
            k_sdpa = k.reshape(batch_size * num_cols, heads, num_rows, head_dim)
            v_sdpa = v.reshape(batch_size * num_cols, heads, num_rows, head_dim)
            attn_bias = None
            if key_padding_mask is not None:
                mask = key_padding_mask.permute(0, 2, 1).reshape(batch_size * num_cols, 1, 1, num_rows)
                attn_bias = q_sdpa.new_zeros((batch_size * num_cols, 1, 1, num_rows))
                attn_bias.masked_fill_(mask, torch.finfo(q_sdpa.dtype).min * 0.5)
            context = F.scaled_dot_product_attention(
                q_sdpa,
                k_sdpa,
                v_sdpa,
                attn_mask=attn_bias,
                dropout_p=self.dropout.p if self.training else 0.0,
            )
            context = context.view(batch_size, num_cols, heads, num_rows, head_dim).permute(0, 3, 1, 2, 4)
            return self.out_proj(context.reshape(batch_size, num_rows, num_cols, hidden_size)), None

        attention_scores = torch.matmul(q * self.scaling, k.transpose(-1, -2))
        if key_padding_mask is not None:
            attention_scores = attention_scores.masked_fill(
                key_padding_mask.permute(0, 2, 1)[:, :, None, None, :],
                torch.finfo(attention_scores.dtype).min * 0.5,
            )
        attention_probs = self.dropout(attention_scores.softmax(dim=-1))
        context = torch.matmul(attention_probs, v).permute(0, 3, 1, 2, 4)
        context_layer = self.out_proj(context.reshape(batch_size, num_rows, num_cols, hidden_size))
        return context_layer, attention_probs.transpose(1, 2)

    def forward(
        self,
        hidden_states: Tensor,
        key_padding_mask: Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        _, num_rows, num_cols, _ = hidden_states.size()
        if num_rows * num_cols <= self.max_tokens_per_msa or torch.is_grad_enabled():
            return self.compute_attention_update(hidden_states, key_padding_mask, output_attentions)

        max_cols = max(1, self.max_tokens_per_msa // num_rows)
        contexts: list[Tensor] = []
        attentions: list[Tensor] = []
        for start in range(0, num_cols, max_cols):
            output, attention = self.compute_attention_update(
                hidden_states[:, :, start : start + max_cols],
                key_padding_mask=(
                    key_padding_mask[:, :, start : start + max_cols] if key_padding_mask is not None else None
                ),
                output_attentions=output_attentions,
            )
            contexts.append(output)
            if attention is not None:
                attentions.append(attention)
        return torch.cat(contexts, dim=2), torch.cat(attentions, dim=2) if output_attentions else None


class RnaMsmNormalizedResidualBlock(nn.Module):
    def __init__(
        self,
        config: RnaMsmConfig,
        layer: nn.Module,
    ):
        super().__init__()
        self.layer = layer
        self.dropout = nn.Dropout(config.attention_dropout)
        self.layer_norm = nn.LayerNorm(config.hidden_size)

    def forward(self, hidden_states: Tensor, *args, **kwargs):
        residual = hidden_states
        hidden_states = self.layer_norm(hidden_states)
        outputs = self.layer(hidden_states, *args, **kwargs)
        if isinstance(outputs, tuple):
            hidden_states, *rest = outputs
            return (residual + self.dropout(hidden_states), *rest)
        return residual + self.dropout(outputs)


class RnaMsmFeedForward(nn.Module):
    def __init__(self, config: RnaMsmConfig):
        super().__init__()
        self.activation = ACT2FN[config.hidden_act] if isinstance(config.hidden_act, str) else config.hidden_act
        self.dropout = nn.Dropout(config.hidden_dropout)
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = self.activation(self.fc1(hidden_states))
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.fc2(hidden_states)
        return hidden_states


class RnaMsmAxialLayer(GradientCheckpointingLayer):
    """Implements an Axial MSA Transformer block."""

    def __init__(self, config: RnaMsmConfig) -> None:
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        row_self_attention = RnaMsmRowSelfAttention(config)
        column_self_attention = RnaMsmColumnSelfAttention(config)
        feed_forward_layer = RnaMsmFeedForward(config)

        self.row_self_attention = RnaMsmNormalizedResidualBlock(config, row_self_attention)
        self.column_self_attention = RnaMsmNormalizedResidualBlock(config, column_self_attention)
        self.feed_forward_layer = RnaMsmNormalizedResidualBlock(config, feed_forward_layer)

    def forward(
        self,
        hidden_states: Tensor,
        key_padding_mask: Tensor | None = None,
        output_attentions: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        hidden_states, row_attn = self.row_self_attention(
            hidden_states,
            key_padding_mask=key_padding_mask,
            output_attentions=output_attentions,
        )
        hidden_states, col_attn = self.column_self_attention(
            hidden_states,
            key_padding_mask=key_padding_mask,
            output_attentions=output_attentions,
        )
        hidden_states = self.feed_forward_layer(hidden_states)
        return hidden_states, col_attn, row_attn


class RnaMsmPooler(nn.Module):
    def __init__(self, config: RnaMsmConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, hidden_states: Tensor) -> Tensor:
        # We "pool" the model by simply taking the hidden state corresponding
        # to the first token.
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output


@dataclass
class RnaMsmSequencePredictorOutput(ModelOutput):
    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    col_attentions: tuple[torch.FloatTensor, ...] | None = None
    row_attentions: tuple[torch.FloatTensor, ...] | None = None


@dataclass
class RnaMsmTokenPredictorOutput(ModelOutput):
    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    col_attentions: tuple[torch.FloatTensor, ...] | None = None
    row_attentions: tuple[torch.FloatTensor, ...] | None = None


@dataclass
class RnaMsmContactPredictorOutput(ModelOutput):
    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    col_attentions: tuple[torch.FloatTensor, ...] | None = None
    row_attentions: tuple[torch.FloatTensor, ...] | None = None


@dataclass
class RnaMsmForMaskedLMOutput(ModelOutput):
    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    col_attentions: tuple[torch.FloatTensor, ...] | None = None
    row_attentions: tuple[torch.FloatTensor, ...] | None = None


@dataclass
class RnaMsmForPreTrainingOutput(ModelOutput):
    loss: torch.FloatTensor | None = None
    logits_lm: torch.FloatTensor = None
    logits_ss: torch.FloatTensor = None
    loss_lm: torch.FloatTensor | None = None
    loss_ss: torch.FloatTensor | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    col_attentions: tuple[torch.FloatTensor, ...] | None = None
    row_attentions: tuple[torch.FloatTensor, ...] | None = None


@dataclass
class RnaMsmModelOutputWithPooling(ModelOutput):
    last_hidden_state: torch.FloatTensor = None
    pooler_output: torch.FloatTensor = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    col_attentions: tuple[torch.FloatTensor, ...] | None = None
    row_attentions: tuple[torch.FloatTensor, ...] | None = None


@dataclass
class RnaMsmModelOutput(ModelOutput):
    last_hidden_state: torch.FloatTensor = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    col_attentions: tuple[torch.FloatTensor, ...] | None = None
    row_attentions: tuple[torch.FloatTensor, ...] | None = None
