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
    model_accepts_argument,
    output_channels,
    output_sequences,
    prepare_sequence_inputs,
    sample_tensors,
    tokenize_sequence,
)


class MeanRibosomeLoadPipeline(Pipeline):
    """
    Mean-ribosome-load pipeline for 5'UTR models.

    The pipeline accepts raw nucleotide sequences and returns a sequence-level mean ribosome load (MRL) score.
    """

    def preprocess(
        self,
        inputs: str | Mapping[str, Any],
        return_tensors: str | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
        **preprocess_parameters,
    ) -> dict[str, GenericTensor]:
        sequence, extra_inputs = _resolve_inputs(inputs)
        model_inputs = tokenize_sequence(
            self.tokenizer, sequence, return_tensors, tokenizer_kwargs, add_special_tokens=True
        )
        model_inputs.update(extra_inputs)
        return model_inputs

    def _forward(self, model_inputs):
        attention_mask = prepare_sequence_inputs(model_inputs)
        sequence = model_inputs.pop("sequence")
        outputs = _call_model(self.model, model_inputs)
        outputs["input_ids"] = model_inputs["input_ids"]
        outputs["sequence"] = sequence
        outputs["attention_mask"] = attention_mask
        return outputs

    def postprocess(self, model_outputs):
        sequences = output_sequences(model_outputs["sequence"])
        scores = _get_scores(model_outputs)
        channels = output_channels(self.model, scores, "mean_ribosome_load")

        results = [
            _mean_ribosome_load_result(sequence, sample_scores, channels)
            for sequence, sample_scores in zip(sequences, sample_tensors(scores, len(sequences)))
        ]
        if len(results) == 1:
            return results[0]
        return results

    def _sanitize_parameters(
        self,
        tokenizer_kwargs: dict[str, Any] | None = None,
    ):
        preprocess_params: dict[str, Any] = {}
        if tokenizer_kwargs is not None:
            preprocess_params["tokenizer_kwargs"] = tokenizer_kwargs
        return preprocess_params, {}, {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.model, torch.nn.Module):
            raise NotImplementedError("Only PyTorch is supported for mean-ribosome-load.")


def _resolve_inputs(inputs: str | Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    if isinstance(inputs, Mapping):
        sequence = inputs.get("sequence")
        extra_inputs = {key: value for key, value in inputs.items() if key != "sequence"}
    else:
        sequence = inputs
        extra_inputs = {}
    if not sequence:
        raise ValueError("mean-ribosome-load requires a nucleotide sequence.")
    return str(sequence), {key: _prepare_tensor(value) for key, value in extra_inputs.items()}


def _call_model(model, model_inputs: Mapping[str, Any]):
    return model(
        **{
            key: value
            for key, value in model_inputs.items()
            if key in {"input_ids", "attention_mask"} or model_accepts_argument(model, key)
        }
    )


def _prepare_tensor(value: Any) -> Any:
    if value is None:
        return None
    tensor = value if isinstance(value, Tensor) else torch.as_tensor(value)
    if tensor.ndim == 0:
        tensor = tensor.reshape(1, 1)
    elif tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    return tensor


def _get_scores(model_outputs: Any) -> Tensor:
    logits = model_outputs.logits if hasattr(model_outputs, "logits") else model_outputs.get("logits")
    if logits is None:
        logits = model_outputs.logits_mfe if hasattr(model_outputs, "logits_mfe") else model_outputs.get("logits_mfe")
    if logits is None:
        raise ValueError("mean-ribosome-load requires model outputs with logits.")
    return logits.detach().float().cpu()


def _mean_ribosome_load_result(sequence: str, scores: Tensor, channels: list[str]) -> dict[str, Any]:
    values = scores.reshape(-1).tolist()
    result: dict[str, Any] = {"sequence": sequence}
    if len(values) == 1:
        result["score"] = float(values[0])
        result["channel"] = channels[0] if channels else "mean_ribosome_load"
    else:
        result["channels"] = channels[: len(values)]
        result["scores"] = {channel: float(values[index]) for index, channel in enumerate(channels[: len(values)])}
    return result
