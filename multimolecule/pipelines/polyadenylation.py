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

from contextlib import suppress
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


class PolyadenylationPipeline(Pipeline):
    """
    Polyadenylation pipeline.

    The pipeline accepts raw DNA sequences and returns polyadenylation scores, such as APA isoform proportion or
    base-resolution cleavage probabilities.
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
        channels = output_channels(self.model, scores, "polyadenylation")

        results = [
            _polyadenylation_result(sequence, sample_scores, channels)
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
            raise NotImplementedError("Only PyTorch is supported for polyadenylation.")


def _resolve_sequence(inputs: str | Mapping[str, Any]) -> str:
    if isinstance(inputs, Mapping):
        sequence = inputs.get("sequence")
    else:
        sequence = inputs
    if not sequence:
        raise ValueError("polyadenylation requires a DNA sequence.")
    return str(sequence)


def _polyadenylation_result(sequence: str, scores: Tensor, channels: list[str]) -> dict[str, Any]:
    values = scores.reshape(-1).tolist()
    result: dict[str, Any] = {"sequence": sequence}
    if len(values) == 1:
        result["score"] = float(values[0])
        result["channel"] = channels[0] if channels else "polyadenylation"
        return result
    if _is_cleavage_distribution(channels):
        result["cleavage_distribution"] = [
            _cleavage_distribution_row(channel, index, float(values[index]))
            for index, channel in enumerate(channels[: len(values)])
        ]
        return result
    result["channels"] = channels[: len(values)]
    result["scores"] = {channel: float(values[index]) for index, channel in enumerate(channels[: len(values)])}
    return result


def _is_cleavage_distribution(channels: list[str]) -> bool:
    return bool(channels) and (
        channels[-1] == "no_cleavage" or all(channel.startswith("cleavage_") for channel in channels)
    )


def _cleavage_distribution_row(channel: str, index: int, probability: float) -> dict[str, Any]:
    if channel == "no_cleavage":
        return {"event": "no_cleavage", "probability": probability}
    return {"position": _cleavage_position(channel, index), "probability": probability}


def _cleavage_position(channel: str, fallback: int) -> int:
    if channel.startswith("cleavage_"):
        with suppress(ValueError):
            return int(channel.removeprefix("cleavage_"))
    return fallback
