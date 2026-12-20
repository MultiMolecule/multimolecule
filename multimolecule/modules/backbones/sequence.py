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

import torch
from chanfig import FlatDict
from danling import NestedTensor
from torch import Tensor, nn
from transformers import PreTrainedModel

from .registry import BACKBONES
from .sequences import SEQUENCES


@BACKBONES.register("sequence", default=True)
class SequenceBackbone(nn.Module):
    def __init__(self, sequence, dense_input: bool | None = None) -> None:
        super().__init__()
        sequence = dict(sequence)
        sequence_dropout = sequence.pop("dropout", 0)
        self.sequence = SEQUENCES.build(**sequence)
        self.config = self.sequence.config
        if dense_input is None:
            from multimolecule.models.configuration_utils import PreTrainedConfig

            native_sdpa = isinstance(self.config, PreTrainedConfig) and self.config._attn_implementation == "sdpa"
            dense_input = not (native_sdpa or getattr(self.sequence, "supports_nested_tensor", False))
        self.dense_input = dense_input
        self.sequence_dropout = nn.Dropout(sequence_dropout)
        self.out_channels = self.config.hidden_size

    def forward(self, sequence: NestedTensor | Tensor, *args, **kwargs) -> tuple[FlatDict, Tensor | None]:
        attentions = None
        if self.dense_input:
            sequence = _dense_input_ids(sequence, self.sequence, kwargs)
        sequence_output = self.sequence(sequence.int(), **kwargs)
        if "last_hidden_state" in sequence_output:
            sequence_output["last_hidden_state"] = self.sequence_dropout(sequence_output["last_hidden_state"])
        elif "logits" in sequence_output:
            sequence_output["last_hidden_state"] = self.sequence_dropout(sequence_output["logits"])
        else:
            raise ValueError("No token output")
        if "pooler_output" in sequence_output:
            sequence_output["pooler_output"] = self.sequence_dropout(sequence_output["pooler_output"])
        elif "logits" in sequence_output:
            sequence_output["pooler_output"] = self.sequence_dropout(
                sequence_output["logits"].mean(dim=1, keepdim=True)
            )
        else:
            raise ValueError("No sequence output")
        if "attentions" in sequence_output:
            attentions = torch.stack(sequence_output["attentions"], dim=1).detach()

        return sequence_output, attentions


def _dense_input_ids(input_ids: Tensor, model: nn.Module, kwargs: dict) -> Tensor:
    from multimolecule.models.configuration_utils import PreTrainedConfig

    mask = kwargs.get("attention_mask")
    if isinstance(mask, NestedTensor):
        mask = mask.tensor
    if isinstance(input_ids, NestedTensor):
        input_ids, valid = input_ids.tensor_mask
        if mask is None:
            mask = valid
    # Native and locally registered encoders handle their own padding conventions.
    if isinstance(model, PreTrainedModel) and not isinstance(model.config, PreTrainedConfig):
        pad_token_id = getattr(model.config, "pad_token_id", None)
        if pad_token_id is not None and "attention_mask" not in kwargs:
            non_padding = input_ids.ne(pad_token_id)
            mask = non_padding if mask is None else mask & non_padding
    if mask is not None:
        kwargs["attention_mask"] = mask
    return input_ids
