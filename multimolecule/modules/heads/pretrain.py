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

from typing import TYPE_CHECKING, Mapping, Tuple
from warnings import warn

import torch
from torch import Tensor, nn
from transformers.activations import ACT2FN
from transformers.modeling_outputs import ModelOutput

from ..criterions import CrossEntropyLoss
from .config import MaskedLMHeadConfig
from .generic import BasePredictionHead
from .output import HeadOutput
from .registry import HEADS
from .transform import HEAD_TRANSFORMS_HF

if TYPE_CHECKING:
    from multimolecule.models import PreTrainedConfig


@HEADS.register("masked_lm")
class MaskedLMHead(BasePredictionHead):
    r"""
    Predict vocabulary scores at each input position.

    Args:
        config: Model configuration.
        head_config: Head settings. Defaults to `config.lm_head`.
    """

    output_name: str = "last_hidden_state"
    r"""Default model output field."""

    def __init__(
        self, config: PreTrainedConfig, weight: Tensor | None = None, head_config: MaskedLMHeadConfig | None = None
    ):
        if getattr(config, "is_decoder", False):
            warn("Masked language modeling in decoder mode can only use left context.", stacklevel=1)
        if head_config is None:
            head_config = (config.lm_head if hasattr(config, "lm_head") else config.head) or MaskedLMHeadConfig()
        head_config.num_labels = config.vocab_size
        super().__init__(config, head_config)
        self.dropout = nn.Dropout(self.config.dropout)
        self.transform = HEAD_TRANSFORMS_HF.build(self.config)
        self.decoder = nn.Linear(self.config.hidden_size, self.num_labels, bias=False)
        if weight is not None:
            self.decoder.weight = weight
        if self.config.bias:
            self.bias = nn.Parameter(torch.zeros(self.num_labels))
            # Keep the source distinct on meta until Transformers initializes and ties the bias.
            self.decoder.bias = nn.Parameter(self.bias) if self.bias.is_meta else self.bias
            self._tied_weights_keys = self.all_tied_weights_keys = {"decoder.bias": "bias"}
        self.activation = ACT2FN[self.config.act] if self.config.act is not None else None
        self.criterion = CrossEntropyLoss(self.config)

    def forward(
        self,
        outputs: ModelOutput | Mapping[str, Tensor] | Tuple[Tensor, ...],
        labels: Tensor | None = None,
        output_name: str | None = None,
    ) -> HeadOutput:
        r"""
        Compute token scores and optional masked language modeling loss.

        Args:
            outputs: The outputs of the model.
            labels: The labels for the head.
            output_name: Model output field to read. Defaults to `self.output_name`.
        """
        if isinstance(outputs, (Mapping, ModelOutput)):
            output = outputs[output_name or self.output_name]
        elif isinstance(outputs, tuple):
            output = outputs[0]
        else:
            raise ValueError(f"Unsupported type for outputs: {type(outputs)}")

        output = self.dropout(output)
        output = self.transform(output)
        output = self.decoder(output)
        if self.activation is not None:
            output = self.activation(output)

        return self._output(output, labels)

    def _tie_weights(self):
        if self.config.bias:
            self.decoder.bias = self.bias
