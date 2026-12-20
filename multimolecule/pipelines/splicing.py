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
from typing import Any, Mapping

import torch
from torch import Tensor
from transformers.pipelines.base import GenericTensor, Pipeline, PipelineException

from multimolecule.modules.functional import unpad_sequences

from ._utils import (
    axis_scores,
    check_threshold,
    model_scores,
    output_sequences,
    prepare_sequence_inputs,
    sample_tensors,
    token_window,
    tokenize_sequence,
    variant_outputs,
)


class SpliceSitePipeline(Pipeline):
    """
    Splice-site pipeline for RNA splicing models.

    The pipeline accepts raw nucleotide sequences and returns biological position-level scores. It supports classical
    fixed-window splice-site scorers such as MaxEntScan and per-nucleotide models such as OpenSpliceAI, Pangolin, and
    SpTransformer. Each position is the zero-based start of its token in the returned sequence.
    """

    threshold: float = 0.5
    output_scores: bool = True
    top_k: int | None = None

    def preprocess(
        self,
        inputs: str,
        return_tensors: str | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
        **preprocess_parameters,
    ) -> dict[str, GenericTensor]:
        return tokenize_sequence(self.tokenizer, inputs, return_tensors, tokenizer_kwargs)

    def _forward(self, model_inputs):
        attention_mask = prepare_sequence_inputs(model_inputs)
        sequence = model_inputs.pop("sequence")
        outputs = self.model(**model_inputs)
        # Transformers splits outputs by sample, whereas contexts are indexed by layer.
        scores = {key: value for key, value in outputs.items() if isinstance(value, Tensor)}
        scores["input_ids"] = model_inputs["input_ids"]
        scores["sequence"] = sequence
        scores["attention_mask"] = attention_mask
        return scores

    def postprocess(
        self,
        model_outputs,
        threshold: float | None = None,
        output_scores: bool | None = None,
        top_k: int | None = None,
    ):
        if threshold is None:
            threshold = self.threshold
        if output_scores is None:
            output_scores = self.output_scores
        if top_k is None:
            top_k = self.top_k

        attention_mask = model_outputs.get("attention_mask")
        sequences = output_sequences(model_outputs["sequence"])
        config = getattr(self.model, "config", None)
        scores, channels = _processed_scores(model_outputs, model=self.model, config=config, task=self.task)

        masks = torch.atleast_2d(attention_mask) if attention_mask is not None else [None] * len(sequences)
        results = []
        samples = sample_tensors(scores, len(sequences), token_level=True)
        for sequence, sample_scores, mask in zip(sequences, samples, masks):
            results.append(
                _splice_site_result(
                    sequence,
                    sample_scores,
                    tokenizer=self.tokenizer,
                    attention_mask=mask,
                    channels=channels,
                    threshold=threshold,
                    output_scores=output_scores,
                    top_k=top_k,
                )
            )
        if len(results) == 1:
            return results[0]
        return results

    def _sanitize_parameters(
        self,
        threshold: float | None = None,
        output_scores: bool | None = None,
        top_k: int | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
    ):
        preprocess_params: dict[str, Any] = {}
        if tokenizer_kwargs is not None:
            preprocess_params["tokenizer_kwargs"] = tokenizer_kwargs

        postprocess_params: dict[str, Any] = {}
        if threshold is not None:
            check_threshold(threshold, self.task, _model_prefix(self.model))
            postprocess_params["threshold"] = threshold
        if output_scores is not None:
            if not isinstance(output_scores, bool):
                raise PipelineException(
                    self.task,
                    _model_prefix(self.model),
                    f"output_scores must be a boolean, got {type(output_scores)}.",
                )
            postprocess_params["output_scores"] = output_scores
        if top_k is not None:
            if top_k <= 0:
                raise PipelineException(self.task, _model_prefix(self.model), "top_k must be a positive integer.")
            postprocess_params["top_k"] = top_k
        return preprocess_params, {}, postprocess_params

    def __init__(self, *args, threshold: float | None = None, output_scores: bool | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.model, torch.nn.Module):
            raise NotImplementedError("Only PyTorch is supported for splice-site prediction.")
        _, _, params = self._sanitize_parameters(threshold=threshold, output_scores=output_scores)
        self.threshold = params.get("threshold", self.threshold)
        self.output_scores = params.get("output_scores", self.output_scores)


class SpliceVariantEffectPipeline(Pipeline):
    """
    Splice variant-effect pipeline.

    The pipeline scores a reference sequence and an alternative sequence and returns the alternative-minus-reference
    delta. Models with a native paired-input variant-effect head, such as MMSplice and MTSplice, are called once with
    both sequences. Other models are scored on reference and alternative separately. Each position is the zero-based
    start of its token in the returned sequence.
    """

    top_k: int | None = 20

    def preprocess(
        self,
        inputs: str | Mapping[str, str],
        alternative: str | None = None,
        return_tensors: str | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
        **preprocess_parameters,
    ) -> dict[str, GenericTensor]:
        reference, alternative = _resolve_variant_inputs(inputs, alternative)
        return tokenize_sequence(self.tokenizer, reference, return_tensors, tokenizer_kwargs, alternative=alternative)

    def _forward(self, model_inputs):
        attention_mask = prepare_sequence_inputs(model_inputs)
        reference_sequence = model_inputs.pop("reference_sequence")
        alternative_sequence = model_inputs.pop("alternative_sequence")
        alternative_input_ids = model_inputs.pop("alternative_input_ids")
        alternative_attention_mask = model_inputs.pop("alternative_attention_mask", None)

        model_type = _model_type(self.model)
        if model_type in {"mmsplice", "mtsplice"}:
            if attention_mask is not None and "attention_mask" not in model_inputs:
                model_inputs["input_ids"] = unpad_sequences(model_inputs["input_ids"], attention_mask)
                alternative_input_ids = unpad_sequences(alternative_input_ids, attention_mask)
            outputs = self.model(
                **model_inputs,
                alternative_input_ids=alternative_input_ids,
                alternative_attention_mask=alternative_attention_mask,
            )
            outputs["reference_sequence"] = reference_sequence
            outputs["alternative_sequence"] = alternative_sequence
            return outputs

        reference_outputs = self.model(**model_inputs)
        alternative_inputs = {
            "input_ids": alternative_input_ids,
            "attention_mask": alternative_attention_mask,
        }
        alternative_outputs = self.model(
            **{key: value for key, value in alternative_inputs.items() if value is not None}
        )
        return {
            "reference_outputs": variant_outputs(reference_outputs, reference_sequence),
            "alternative_outputs": variant_outputs(alternative_outputs, alternative_sequence),
            "attention_mask": attention_mask,
            "reference_sequence": reference_sequence,
            "alternative_sequence": alternative_sequence,
        }

    def postprocess(self, model_outputs, top_k: int | None = None):
        if top_k is None:
            top_k = self.top_k
        reference_sequence = model_outputs["reference_sequence"]
        alternative_sequence = model_outputs["alternative_sequence"]
        config = getattr(self.model, "config", None)

        if "reference_outputs" in model_outputs:
            reference_scores, channels = _processed_scores(
                model_outputs["reference_outputs"],
                model=self.model,
                config=config,
                task=self.task,
            )
            alternative_scores, _ = _processed_scores(
                model_outputs["alternative_outputs"],
                model=self.model,
                config=config,
                task=self.task,
            )
            delta_scores = alternative_scores - reference_scores
        else:
            reference_scores = alternative_scores = None
            delta_scores, channels = _processed_scores(model_outputs, model=self.model, config=config, task=self.task)
        return _variant_effect_result(
            reference_sequence,
            alternative_sequence,
            delta_scores,
            channels,
            tokenizer=self.tokenizer,
            attention_mask=model_outputs.get("attention_mask"),
            reference_scores=reference_scores,
            alternative_scores=alternative_scores,
            top_k=top_k,
        )

    def _sanitize_parameters(
        self,
        alternative: str | None = None,
        top_k: int | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
    ):
        preprocess_params: dict[str, Any] = {}
        if alternative is not None:
            preprocess_params["alternative"] = alternative
        if tokenizer_kwargs is not None:
            preprocess_params["tokenizer_kwargs"] = tokenizer_kwargs
        postprocess_params: dict[str, Any] = {}
        if top_k is not None:
            if top_k <= 0:
                raise PipelineException(self.task, _model_prefix(self.model), "top_k must be a positive integer.")
            postprocess_params["top_k"] = top_k
        return preprocess_params, {}, postprocess_params

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.model, torch.nn.Module):
            raise NotImplementedError("Only PyTorch is supported for splice variant-effect prediction.")

    def __call__(self, inputs, alternative: str | None = None, **kwargs):
        if alternative is not None:
            kwargs["alternative"] = alternative
        return super().__call__(inputs, **kwargs)


def _splice_site_result(
    sequence: str,
    scores: Tensor,
    *,
    channels: list[str],
    tokenizer,
    attention_mask: Tensor | None,
    threshold: float,
    output_scores: bool,
    top_k: int | None,
) -> dict[str, Any]:
    if scores.ndim == 1:
        return {
            "sequence": sequence,
            "score": _score_value(scores),
            "position_index_base": 0,
            "channels": channels,
        }

    window, positions = token_window(tokenizer, len(sequence), scores, attention_mask)
    scores = scores[window]
    result: dict[str, Any] = {
        "sequence": sequence,
        "position_index_base": 0,
        "splice_sites": _splice_site_calls(sequence, scores, channels, positions, threshold=threshold, top_k=top_k),
        "channels": channels,
    }
    if output_scores:
        result["scores"] = axis_scores(sequence, scores, channels, positions)
    return result


def _variant_effect_result(
    reference_sequence: str,
    alternative_sequence: str,
    delta_scores: Tensor,
    channels: list[str],
    *,
    tokenizer,
    attention_mask: Tensor | None = None,
    reference_scores: Tensor | None = None,
    alternative_scores: Tensor | None = None,
    top_k: int | None = 20,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "reference_sequence": reference_sequence,
        "alternative_sequence": alternative_sequence,
        "position_index_base": 0,
        "channels": channels,
    }
    if delta_scores.ndim == 1:
        result["delta_score"] = _score_value(delta_scores)
        if reference_scores is not None:
            result["reference_score"] = _score_value(reference_scores)
        if alternative_scores is not None:
            result["alternative_score"] = _score_value(alternative_scores)
        result["variant_effects"] = _sequence_delta_effects(
            delta_scores,
            channels,
            reference_scores=reference_scores,
            alternative_scores=alternative_scores,
            top_k=top_k,
        )
        return result

    window, positions = token_window(tokenizer, len(reference_sequence), delta_scores, attention_mask)
    delta_scores = delta_scores[window]
    result["delta_scores"] = axis_scores(reference_sequence, delta_scores, channels, positions)
    if reference_scores is not None:
        reference_scores = reference_scores[window]
        result["reference_scores"] = axis_scores(reference_sequence, reference_scores, channels, positions)
    if alternative_scores is not None:
        alternative_scores = alternative_scores[window]
        result["alternative_scores"] = axis_scores(alternative_sequence, alternative_scores, channels, positions)
    result["variant_effects"] = _position_delta_effects(
        reference_sequence,
        alternative_sequence,
        delta_scores,
        channels,
        positions,
        reference_scores=reference_scores,
        alternative_scores=alternative_scores,
        top_k=top_k,
    )
    return result


def _processed_scores(model_outputs: Any, *, model: Any, config: Any, task: str) -> tuple[Tensor, list[str]]:
    scores, channels = model_scores(model, model_outputs, task)
    if scores.ndim > 1 and scores.shape[0] == 1:
        scores = scores.squeeze(0)
    if scores.ndim == 0:
        scores = scores.unsqueeze(0)
    if scores.ndim == 1:
        return scores, channels if channels is not None else _sequence_channels(scores.shape[-1], config)

    num_channels = scores.shape[-1]
    if channels is not None:
        return scores, channels
    if num_channels == 3:
        return scores.softmax(dim=-1), ["no_splice", "acceptor", "donor"]
    if num_channels == 2:
        return scores.softmax(dim=-1), ["no_splice", "splice_site"]
    return scores, _sequence_channels(num_channels, config)


def _splice_site_calls(
    sequence: str,
    scores: Tensor,
    channels: list[str],
    positions: range,
    *,
    threshold: float,
    top_k: int | None,
) -> list[dict[str, Any]]:
    labels = [
        label for label in channels if label in {"acceptor", "donor", "splice_site"} or label.endswith("_splice_site")
    ]
    calls: list[dict[str, Any]] = []
    for index, position in enumerate(positions):
        for label in labels:
            score = float(scores[index, channels.index(label)].item())
            if score >= threshold:
                calls.append(
                    {
                        "position": position,
                        "nucleotide": sequence[position] if position < len(sequence) else None,
                        "type": label,
                        "score": score,
                    }
                )
    calls.sort(key=lambda item: float(item["score"]), reverse=True)
    if top_k is not None:
        return calls[:top_k]
    return calls


def _position_delta_effects(
    reference_sequence: str,
    alternative_sequence: str,
    delta_scores: Tensor,
    channels: list[str],
    positions: range,
    *,
    reference_scores: Tensor | None,
    alternative_scores: Tensor | None,
    top_k: int | None,
) -> list[dict[str, Any]]:
    effects = []
    for index, position in enumerate(positions):
        for channel_index, channel in enumerate(channels[: delta_scores.shape[-1]]):
            if _is_background_channel(channel):
                continue
            delta_score = _finite_float(delta_scores[index, channel_index])
            if delta_score is None:
                continue
            effect: dict[str, Any] = {
                "position": position,
                "reference_nucleotide": reference_sequence[position] if position < len(reference_sequence) else None,
                "alternative_nucleotide": (
                    alternative_sequence[position] if position < len(alternative_sequence) else None
                ),
                "channel": channel,
                "delta_score": delta_score,
                "direction": _delta_direction(delta_score),
            }
            if reference_scores is not None:
                effect["reference_score"] = _finite_float(reference_scores[index, channel_index])
            if alternative_scores is not None:
                effect["alternative_score"] = _finite_float(alternative_scores[index, channel_index])
            effects.append(effect)
    return _rank_delta_effects(effects, top_k)


def _sequence_delta_effects(
    delta_scores: Tensor,
    channels: list[str],
    *,
    reference_scores: Tensor | None,
    alternative_scores: Tensor | None,
    top_k: int | None,
) -> list[dict[str, Any]]:
    effects = []
    for channel_index, channel in enumerate(channels[: delta_scores.shape[-1]]):
        if _is_background_channel(channel):
            continue
        delta_score = _finite_float(delta_scores[channel_index])
        if delta_score is None:
            continue
        effect: dict[str, Any] = {
            "position": None,
            "channel": channel,
            "delta_score": delta_score,
            "direction": _delta_direction(delta_score),
        }
        if reference_scores is not None:
            effect["reference_score"] = _finite_float(reference_scores[channel_index])
        if alternative_scores is not None:
            effect["alternative_score"] = _finite_float(alternative_scores[channel_index])
        effects.append(effect)
    return _rank_delta_effects(effects, top_k)


def _rank_delta_effects(effects: list[dict[str, Any]], top_k: int | None) -> list[dict[str, Any]]:
    effects.sort(key=lambda effect: abs(float(effect["delta_score"])), reverse=True)
    if top_k is not None:
        return effects[:top_k]
    return effects


def _finite_float(value: Tensor) -> float | None:
    score = float(value.item())
    if math.isfinite(score):
        return score
    return None


def _delta_direction(delta_score: float) -> str:
    if delta_score > 0:
        return "gain"
    if delta_score < 0:
        return "loss"
    return "unchanged"


def _is_background_channel(channel: str) -> bool:
    return channel == "no_splice" or channel.endswith("_no_splice")


def _resolve_variant_inputs(inputs: str | Mapping[str, str], alternative: str | None) -> tuple[str, str]:
    if isinstance(inputs, Mapping):
        reference = inputs.get("reference") or inputs.get("reference_sequence") or inputs.get("sequence")
        alternative = alternative or inputs.get("alternative") or inputs.get("alternative_sequence")
    else:
        reference = inputs
    if not reference:
        raise ValueError("splice-variant-effect requires a reference sequence.")
    if not alternative:
        raise ValueError("splice-variant-effect requires an alternative sequence.")
    if len(reference) != len(alternative):
        raise ValueError(
            "splice-variant-effect currently requires reference and alternative sequences with the same length."
        )
    return reference, alternative


def _model_type(model) -> str:
    return str(getattr(getattr(model, "config", None), "model_type", "")).lower()


def _model_prefix(model) -> str:
    return str(getattr(model, "base_model_prefix", "model"))


def _sequence_channels(num_channels: int, config: Any) -> list[str]:
    if num_channels == 1:
        return ["score"]
    id2label = getattr(config, "id2label", None)
    if isinstance(id2label, Mapping):
        return [str(id2label.get(index, f"score_{index}")) for index in range(num_channels)]
    return [f"score_{index}" for index in range(num_channels)]


def _score_value(scores: Tensor) -> float | list[float]:
    values = scores.reshape(-1).tolist()
    if len(values) == 1:
        return float(values[0])
    return [float(value) for value in values]
