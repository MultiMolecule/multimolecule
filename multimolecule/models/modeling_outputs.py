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
from typing import Tuple

import torch
from transformers.modeling_outputs import ModelOutput


@dataclass
class SequencePredictorOutput(ModelOutput):
    """Output of sequence-level classification or regression.

    Args:
        loss: Loss, returned when `labels` are provided.
        logits: Predictions of shape `(batch_size, num_labels)`.
        hidden_states: Optional tuple containing the embedding output and each layer output, each of shape
            `(batch_size, sequence_length, hidden_size)`. Returned when `output_hidden_states=True` or the config
            enables it.
        attentions: Optional tuple of per-layer attention weights, each of shape
            `(batch_size, num_heads, sequence_length, sequence_length)`. Returned when `output_attentions=True` or
            the config enables it.
    """

    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor = None
    hidden_states: Tuple[torch.FloatTensor, ...] | None = None
    attentions: Tuple[torch.FloatTensor, ...] | None = None


@dataclass
class TokenPredictorOutput(ModelOutput):
    """Output of token-level classification or regression.

    Args:
        loss: Loss, returned when `labels` are provided.
        logits: Predictions of shape `(batch_size, sequence_length, num_labels)`.
        hidden_states: Optional tuple containing the embedding output and each layer output, each of shape
            `(batch_size, sequence_length, hidden_size)`. Returned when `output_hidden_states=True` or the config
            enables it.
        attentions: Optional tuple of per-layer attention weights, each of shape
            `(batch_size, num_heads, sequence_length, sequence_length)`. Returned when `output_attentions=True` or
            the config enables it.
    """

    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor = None
    hidden_states: Tuple[torch.FloatTensor, ...] | None = None
    attentions: Tuple[torch.FloatTensor, ...] | None = None


@dataclass
class ContactPredictorOutput(ModelOutput):
    """Output of pairwise contact classification or regression.

    Args:
        loss: Loss, returned when `labels` are provided.
        logits: Predictions of shape `(batch_size, sequence_length, sequence_length, num_labels)`.
        hidden_states: Optional tuple containing the embedding output and each layer output, each of shape
            `(batch_size, sequence_length, hidden_size)`. Returned when `output_hidden_states=True` or the config
            enables it.
        attentions: Optional tuple of per-layer attention weights, each of shape
            `(batch_size, num_heads, sequence_length, sequence_length)`. Returned when `output_attentions=True` or
            the config enables it.
    """

    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor = None
    hidden_states: Tuple[torch.FloatTensor, ...] | None = None
    attentions: Tuple[torch.FloatTensor, ...] | None = None
