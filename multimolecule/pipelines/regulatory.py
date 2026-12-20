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

from ._utils import (
    axis_scores,
    model_accepts_argument,
    model_scores,
    output_sequences,
    prepare_sequence_inputs,
    sample_tensors,
    token_window,
    tokenize_sequence,
    variant_outputs,
)


class RegulatoryActivityPipeline(Pipeline):
    """
    Regulatory activity pipeline for DNA regulatory models.

    The pipeline accepts raw nucleotide sequences and returns whole-sequence regulatory scores. Models with auxiliary
    numeric features, such as Xpresso, can receive them through the optional `features=` argument.
    """

    def preprocess(
        self,
        inputs: str | Mapping[str, Any],
        features: Any | None = None,
        return_tensors: str | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
        **preprocess_parameters,
    ) -> dict[str, GenericTensor]:
        sequence, features = _resolve_sequence_inputs(inputs, features)
        model_inputs = tokenize_sequence(self.tokenizer, sequence, return_tensors, tokenizer_kwargs)
        if features is not None:
            model_inputs["features"] = _prepare_features(features)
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
        config = getattr(self.model, "config", None)
        scores, channels = _processed_scores(
            model_outputs, model=self.model, config=config, sequence_level=True, task=self.task
        )

        results = [
            _sequence_prediction_result(sequence, sample_scores, channels=channels)
            for sequence, sample_scores in zip(sequences, sample_tensors(scores, len(sequences)))
        ]
        if len(results) == 1:
            return results[0]
        return results

    def _sanitize_parameters(
        self,
        features: Any | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
    ):
        preprocess_params: dict[str, Any] = {}
        if features is not None:
            preprocess_params["features"] = features
        if tokenizer_kwargs is not None:
            preprocess_params["tokenizer_kwargs"] = tokenizer_kwargs
        return preprocess_params, {}, {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.model, torch.nn.Module):
            raise NotImplementedError("Only PyTorch is supported for regulatory activity.")


class _RegulatorySequencePipeline(Pipeline):
    """Common input handling for per-bin tracks and per-base profiles."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.model, torch.nn.Module):
            raise NotImplementedError("Only PyTorch is supported for regulatory tracks and profiles.")

    def _sanitize_parameters(self, tokenizer_kwargs: dict[str, Any] | None = None):
        preprocess_params = {} if tokenizer_kwargs is None else {"tokenizer_kwargs": tokenizer_kwargs}
        return preprocess_params, {}, {}

    def preprocess(
        self,
        inputs: str | Mapping[str, Any],
        return_tensors: str | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
        **preprocess_parameters,
    ) -> dict[str, GenericTensor]:
        sequence, _ = _resolve_sequence_inputs(inputs, None)
        return tokenize_sequence(self.tokenizer, sequence, return_tensors, tokenizer_kwargs)

    def _forward(self, model_inputs):
        attention_mask = prepare_sequence_inputs(model_inputs)
        sequence = model_inputs.pop("sequence")
        outputs = self.model(**model_inputs)
        outputs["input_ids"] = model_inputs["input_ids"]
        outputs["sequence"] = sequence
        outputs["attention_mask"] = attention_mask
        return outputs


class RegulatoryTrackPipeline(_RegulatorySequencePipeline):
    """
    Binned regulatory track pipeline for DNA regulatory models.

    The pipeline accepts raw nucleotide sequences and returns per-bin regulatory track scores, matching models such as
    Basenji and Enformer.
    """

    def postprocess(self, model_outputs):
        sequences = output_sequences(model_outputs["sequence"])
        config = getattr(self.model, "config", None)
        scores, channels = _processed_scores(
            model_outputs, model=self.model, config=config, sequence_level=False, task=self.task
        )

        results = [
            _track_prediction_result(sequence, sample_scores, channels=channels, config=config)
            for sequence, sample_scores in zip(sequences, sample_tensors(scores, len(sequences), token_level=True))
        ]
        if len(results) == 1:
            return results[0]
        return results


class RegulatoryProfilePipeline(_RegulatorySequencePipeline):
    """
    Base-resolution regulatory profile pipeline for DNA regulatory models.

    The pipeline accepts raw nucleotide sequences and returns per-base regulatory profiles. Models with factorized
    profile/count heads can provide a `postprocess` method to recombine those outputs for inference. For centered
    profiles, each position is the zero-based start of its token in the returned sequence. Use equal-length inputs for
    fixed-window models such as ChromBPNet, which center the profile on the full input width including padding.
    """

    def postprocess(self, model_outputs):
        attention_mask = model_outputs.get("attention_mask")
        sequences = output_sequences(model_outputs["sequence"])
        config = getattr(self.model, "config", None)
        scores, channels = _processed_scores(
            model_outputs, model=self.model, config=config, sequence_level=False, task=self.task
        )

        masks = torch.atleast_2d(attention_mask) if attention_mask is not None else [None] * len(sequences)
        samples = sample_tensors(scores, len(sequences), token_level=True)
        results = [
            _profile_prediction_result(
                sequence, sample, channels=channels, attention_mask=mask, tokenizer=self.tokenizer
            )
            for sequence, sample, mask in zip(sequences, samples, masks)
        ]
        if len(results) == 1:
            return results[0]
        return results


class RegulatoryVariantEffectPipeline(Pipeline):
    """
    Regulatory variant-effect pipeline.

    The pipeline scores a reference DNA sequence and an alternative DNA sequence and returns the
    alternative-minus-reference delta. Models with a native paired-input variant-effect head are called once; other
    models are scored on reference and alternative separately. Each position is the zero-based start of its token
    in the returned sequence.
    """

    top_k: int | None = 20

    def preprocess(
        self,
        inputs: str | Mapping[str, Any],
        alternative: str | None = None,
        features: Any | None = None,
        alternative_features: Any | None = None,
        return_tensors: str | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
        **preprocess_parameters,
    ) -> dict[str, GenericTensor]:
        reference, alternative, features, alternative_features = _resolve_variant_inputs(
            inputs, alternative, features, alternative_features
        )
        output = tokenize_sequence(self.tokenizer, reference, return_tensors, tokenizer_kwargs, alternative=alternative)
        if features is not None:
            output["features"] = _prepare_features(features)
        if alternative_features is not None:
            output["alternative_features"] = _prepare_features(alternative_features)
        return output

    def _forward(self, model_inputs):
        attention_mask = prepare_sequence_inputs(model_inputs)
        reference_sequence = model_inputs.pop("reference_sequence")
        alternative_sequence = model_inputs.pop("alternative_sequence")
        alternative_input_ids = model_inputs.pop("alternative_input_ids")
        alternative_attention_mask = model_inputs.pop("alternative_attention_mask", None)
        reference_features = model_inputs.pop("features", None)
        alternative_features = model_inputs.pop("alternative_features", reference_features)

        if model_accepts_argument(self.model, "alternative_input_ids"):
            paired_inputs = {
                **model_inputs,
                "alternative_input_ids": alternative_input_ids,
                "alternative_attention_mask": alternative_attention_mask,
            }
            if reference_features is not None:
                paired_inputs["features"] = reference_features
            if alternative_features is not None and model_accepts_argument(self.model, "alternative_features"):
                paired_inputs["alternative_features"] = alternative_features
            outputs = _call_model(self.model, paired_inputs)
            outputs["attention_mask"] = attention_mask
            outputs["reference_sequence"] = reference_sequence
            outputs["alternative_sequence"] = alternative_sequence
            return outputs

        reference_outputs = _call_model(self.model, {**model_inputs, "features": reference_features})
        alternative_outputs = _call_model(
            self.model,
            {
                "input_ids": alternative_input_ids,
                "attention_mask": alternative_attention_mask,
                "features": alternative_features,
            },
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
                sequence_level=True,
                task=self.task,
            )
            alternative_scores, _ = _processed_scores(
                model_outputs["alternative_outputs"],
                model=self.model,
                config=config,
                sequence_level=True,
                task=self.task,
            )
            delta_scores = alternative_scores - reference_scores
        else:
            reference_scores = alternative_scores = None
            delta_scores, channels = _processed_scores(
                model_outputs, model=self.model, config=config, sequence_level=True, task=self.task
            )
        return _variant_effect_result(
            reference_sequence,
            alternative_sequence,
            delta_scores,
            channels,
            tokenizer=self.tokenizer,
            attention_mask=model_outputs.get("attention_mask"),
            reference_scores=reference_scores,
            alternative_scores=alternative_scores,
            axis_name=_variant_axis_name(delta_scores, config),
            top_k=top_k,
        )

    def _sanitize_parameters(
        self,
        alternative: str | None = None,
        features: Any | None = None,
        alternative_features: Any | None = None,
        top_k: int | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
    ):
        preprocess_params: dict[str, Any] = {}
        if alternative is not None:
            preprocess_params["alternative"] = alternative
        if features is not None:
            preprocess_params["features"] = features
        if alternative_features is not None:
            preprocess_params["alternative_features"] = alternative_features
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
            raise NotImplementedError("Only PyTorch is supported for regulatory variant-effect prediction.")

    def __call__(self, inputs, alternative: str | None = None, **kwargs):
        if alternative is not None:
            kwargs["alternative"] = alternative
        return super().__call__(inputs, **kwargs)


def _sequence_prediction_result(sequence: str, scores: Tensor, *, channels: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {"sequence": sequence, "channels": channels}
    if scores.ndim == 1:
        if len(channels) == 1:
            result["score"] = _score_value(scores)
        else:
            result["scores"] = _channel_scores(scores, channels)
        return result
    result["position_index_base"] = 0
    result["scores"] = axis_scores(sequence, scores, channels)
    return result


def _track_prediction_result(sequence: str, scores: Tensor, *, channels: list[str], config: Any) -> dict[str, Any]:
    if scores.ndim == 1:
        scores = scores.unsqueeze(-1)
    result = {
        "sequence": sequence,
        "bin_index_base": 0,
        "tracks": axis_scores(sequence, scores, channels, axis_name="bin"),
        "channels": channels,
    }
    result.update(_bin_metadata(config))
    return result


def _profile_prediction_result(
    sequence: str, scores: Tensor, *, channels: list[str], attention_mask: Tensor | None, tokenizer
) -> dict[str, Any]:
    if scores.ndim == 1:
        scores = scores.unsqueeze(-1)
    window, positions = token_window(tokenizer, len(sequence), scores, attention_mask)
    return {
        "sequence": sequence,
        "position_index_base": 0,
        "profile": axis_scores(sequence, scores[window], channels, positions),
        "channels": channels,
    }


def _variant_effect_result(
    reference_sequence: str,
    alternative_sequence: str,
    delta_scores: Tensor,
    channels: list[str],
    *,
    tokenizer,
    reference_scores: Tensor | None = None,
    alternative_scores: Tensor | None = None,
    axis_name: str = "position",
    attention_mask: Tensor | None = None,
    top_k: int | None = 20,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "reference_sequence": reference_sequence,
        "alternative_sequence": alternative_sequence,
        "channels": channels,
    }
    if delta_scores.ndim == 1:
        if len(channels) == 1:
            result["delta_score"] = _score_value(delta_scores)
            if reference_scores is not None:
                result["reference_score"] = _score_value(reference_scores)
            if alternative_scores is not None:
                result["alternative_score"] = _score_value(alternative_scores)
        else:
            result["delta_scores"] = _channel_scores(delta_scores, channels)
            if reference_scores is not None:
                result["reference_scores"] = _channel_scores(reference_scores, channels)
            if alternative_scores is not None:
                result["alternative_scores"] = _channel_scores(alternative_scores, channels)
        result["variant_effects"] = _channel_delta_effects(
            delta_scores,
            channels,
            reference_scores=reference_scores,
            alternative_scores=alternative_scores,
            top_k=top_k,
        )
        return result

    if axis_name == "position":
        window, positions = token_window(tokenizer, len(reference_sequence), delta_scores, attention_mask)
        delta_scores = delta_scores[window]
        if reference_scores is not None:
            reference_scores = reference_scores[window]
        if alternative_scores is not None:
            alternative_scores = alternative_scores[window]
    else:
        positions = range(delta_scores.shape[0])
    result[f"{axis_name}_index_base"] = 0
    result["delta_scores"] = axis_scores(reference_sequence, delta_scores, channels, positions, axis_name)
    if reference_scores is not None:
        result["reference_scores"] = axis_scores(reference_sequence, reference_scores, channels, positions, axis_name)
    if alternative_scores is not None:
        result["alternative_scores"] = axis_scores(
            alternative_sequence, alternative_scores, channels, positions, axis_name
        )
    result["variant_effects"] = _axis_delta_effects(
        reference_sequence,
        alternative_sequence,
        delta_scores,
        channels,
        axis_name=axis_name,
        positions=positions,
        reference_scores=reference_scores,
        alternative_scores=alternative_scores,
        top_k=top_k,
    )
    return result


def _processed_scores(
    model_outputs: Any,
    *,
    model: Any,
    config: Any,
    sequence_level: bool,
    task: str,
) -> tuple[Tensor, list[str]]:
    scores, channels = model_scores(model, model_outputs, task)
    if sequence_level and scores.ndim > 1 and scores.shape[0] == 1:
        scores = scores.squeeze(0)
    if scores.ndim == 0:
        scores = scores.unsqueeze(0)
    if scores.ndim == 1:
        num_channels = scores.shape[0] if sequence_level else 1
    else:
        num_channels = scores.shape[-1]
    if channels is None:
        channels = _sequence_channels(num_channels, model, config)
    return scores, channels


def _channel_scores(scores: Tensor, channels: list[str]) -> dict[str, float]:
    values = scores.reshape(-1).tolist()
    return {channel: float(values[index]) for index, channel in enumerate(channels)}


def _score_value(scores: Tensor) -> float | list[float]:
    values = scores.reshape(-1).tolist()
    if len(values) == 1:
        return float(values[0])
    return [float(value) for value in values]


def _resolve_sequence_inputs(inputs: str | Mapping[str, Any], features: Any | None) -> tuple[str, Any | None]:
    if isinstance(inputs, Mapping):
        sequence = inputs.get("sequence") or inputs.get("reference") or inputs.get("reference_sequence")
        if features is None:
            features = inputs.get("features")
    else:
        sequence = inputs
    if not sequence:
        raise ValueError("regulatory prediction requires a DNA sequence.")
    return str(sequence), features


def _resolve_variant_inputs(
    inputs: str | Mapping[str, Any],
    alternative: str | None,
    features: Any | None,
    alternative_features: Any | None,
) -> tuple[str, str, Any | None, Any | None]:
    if isinstance(inputs, Mapping):
        reference = inputs.get("reference") or inputs.get("reference_sequence") or inputs.get("sequence")
        alternative = alternative or inputs.get("alternative") or inputs.get("alternative_sequence")
        if features is None:
            features = inputs.get("features")
        if alternative_features is None:
            alternative_features = inputs.get("alternative_features")
    else:
        reference = inputs
    if not reference:
        raise ValueError("regulatory-variant-effect requires a reference sequence.")
    if not alternative:
        raise ValueError("regulatory-variant-effect requires an alternative sequence.")
    if len(reference) != len(alternative):
        raise ValueError(
            "regulatory-variant-effect currently requires reference and alternative sequences with the same length."
        )
    return str(reference), str(alternative), features, alternative_features


def _prepare_features(features: Any) -> Tensor:
    if isinstance(features, Tensor):
        tensor = features
    else:
        tensor = torch.as_tensor(features, dtype=torch.float32)
    if not torch.is_floating_point(tensor):
        tensor = tensor.float()
    if tensor.ndim == 0:
        tensor = tensor.reshape(1, 1)
    elif tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    return tensor


def _call_model(model, model_inputs: Mapping[str, Any]):
    inputs = dict(model_inputs)
    features = inputs.pop("features", None)
    if features is not None and model_accepts_argument(model, "features"):
        inputs["features"] = features
    return model(**{key: value for key, value in inputs.items() if value is not None})


def _channel_delta_effects(
    delta_scores: Tensor,
    channels: list[str],
    *,
    reference_scores: Tensor | None,
    alternative_scores: Tensor | None,
    top_k: int | None,
) -> list[dict[str, Any]]:
    effects = []
    flat_delta = delta_scores.reshape(-1)
    flat_reference = reference_scores.reshape(-1) if reference_scores is not None else None
    flat_alternative = alternative_scores.reshape(-1) if alternative_scores is not None else None
    for channel_index, channel in enumerate(channels[: flat_delta.shape[0]]):
        delta_score = _finite_float(flat_delta[channel_index])
        if delta_score is None:
            continue
        effect: dict[str, Any] = {
            "channel": channel,
            "delta_score": delta_score,
            "direction": _delta_direction(delta_score),
        }
        if flat_reference is not None:
            effect["reference_score"] = _finite_float(flat_reference[channel_index])
        if flat_alternative is not None:
            effect["alternative_score"] = _finite_float(flat_alternative[channel_index])
        effects.append(effect)
    return _rank_delta_effects(effects, top_k)


def _axis_delta_effects(
    reference_sequence: str,
    alternative_sequence: str,
    delta_scores: Tensor,
    channels: list[str],
    *,
    axis_name: str,
    positions: range,
    reference_scores: Tensor | None,
    alternative_scores: Tensor | None,
    top_k: int | None,
) -> list[dict[str, Any]]:
    effects = []
    for axis_index, position in enumerate(positions):
        for channel_index, channel in enumerate(channels[: delta_scores.shape[-1]]):
            delta_score = _finite_float(delta_scores[axis_index, channel_index])
            if delta_score is None:
                continue
            effect: dict[str, Any] = {
                axis_name: position,
                "channel": channel,
                "delta_score": delta_score,
                "direction": _delta_direction(delta_score),
            }
            if axis_name == "position":
                effect["reference_nucleotide"] = (
                    reference_sequence[position] if position < len(reference_sequence) else None
                )
                effect["alternative_nucleotide"] = (
                    alternative_sequence[position] if position < len(alternative_sequence) else None
                )
            if reference_scores is not None:
                effect["reference_score"] = _finite_float(reference_scores[axis_index, channel_index])
            if alternative_scores is not None:
                effect["alternative_score"] = _finite_float(alternative_scores[axis_index, channel_index])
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


def _bin_metadata(config: Any) -> dict[str, int]:
    bin_size = getattr(config, "output_bin_size", getattr(config, "pool_factor", None))
    if isinstance(bin_size, int):
        return {"bin_size": bin_size, "bin_stride": bin_size}
    return {}


def _variant_axis_name(scores: Tensor, config: Any) -> str:
    if scores.ndim > 1 and isinstance(getattr(config, "pool_factor", None), int):
        return "bin"
    return "position"


def _sequence_channels(num_channels: int, model: Any, config: Any) -> list[str]:
    output_channels = getattr(model, "output_channels", None)
    if callable(output_channels):
        output_channels = output_channels()
    if output_channels is not None:
        channels = [str(channel) for channel in output_channels]
        if len(channels) == num_channels:
            return channels
    id2label = getattr(config, "id2label", None)
    if isinstance(id2label, Mapping):
        return [str(id2label.get(index, f"score_{index}")) for index in range(num_channels)]
    if num_channels == 1:
        return ["score"]
    return [f"score_{index}" for index in range(num_channels)]


def _model_prefix(model: Any) -> str:
    return getattr(model, "base_model_prefix", "model")
