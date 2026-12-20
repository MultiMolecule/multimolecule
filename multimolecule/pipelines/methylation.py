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

from typing import Any, Mapping

import torch
from torch import Tensor
from transformers.pipelines.base import GenericTensor, Pipeline

from ._utils import (
    model_scores,
    output_channels,
    output_sequences,
    prepare_sequence_inputs,
    sample_tensors,
    tokenize_sequence,
)


class MethylationPipeline(Pipeline):
    """
    DNA methylation pipeline.

    The pipeline accepts raw DNA sequences and returns sequence-level methylation scores, such as per-cell CpG
    methylation probabilities.
    """

    def preprocess(
        self,
        inputs: str | Mapping[str, Any],
        return_tensors: str | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
        **preprocess_parameters,
    ) -> dict[str, GenericTensor]:
        sequence = _resolve_sequence(inputs)
        return tokenize_sequence(self.tokenizer, sequence, return_tensors, tokenizer_kwargs)

    def _forward(self, model_inputs):
        attention_mask = prepare_sequence_inputs(model_inputs)
        sequence = model_inputs.pop("sequence")
        outputs = self.model(**model_inputs)
        outputs["input_ids"] = model_inputs["input_ids"]
        outputs["sequence"] = sequence
        outputs["attention_mask"] = attention_mask
        return outputs

    def postprocess(self, model_outputs):
        sequences = output_sequences(model_outputs["sequence"])
        scores, _ = model_scores(self.model, model_outputs, self.task, unpack_channels=False)
        channels = output_channels(self.model, scores, "methylation")

        results = [
            _methylation_result(sequence, sample_scores, channels)
            for sequence, sample_scores in zip(sequences, sample_tensors(scores, len(sequences)))
        ]
        if len(results) == 1:
            return results[0]
        return results

    def _sanitize_parameters(self, tokenizer_kwargs: dict[str, Any] | None = None):
        preprocess_params: dict[str, Any] = {}
        if tokenizer_kwargs is not None:
            preprocess_params["tokenizer_kwargs"] = tokenizer_kwargs
        return preprocess_params, {}, {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.model, torch.nn.Module):
            raise NotImplementedError("Only PyTorch is supported for methylation.")


def _resolve_sequence(inputs: str | Mapping[str, Any]) -> str:
    if isinstance(inputs, Mapping):
        sequence = inputs.get("sequence")
    else:
        sequence = inputs
    if not sequence:
        raise ValueError("methylation requires a DNA sequence.")
    return str(sequence)


def _methylation_result(sequence: str, scores: Tensor, channels: list[str]) -> dict[str, Any]:
    values = scores.reshape(-1).tolist()
    result: dict[str, Any] = {"sequence": sequence, "channels": channels[: len(values)]}
    if len(values) == 1:
        result["score"] = float(values[0])
    else:
        result["scores"] = {channel: float(values[index]) for index, channel in enumerate(channels[: len(values)])}
    return result
