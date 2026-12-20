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

from inspect import signature
from typing import Any, Mapping

import torch
from torch import Tensor
from transformers.pipelines.base import PipelineException
from transformers.utils import ModelOutput


def check_threshold(threshold: float, task: str, model_prefix: str) -> None:
    if not 0 < threshold < 1:
        raise PipelineException(task, model_prefix, f"threshold must be between 0 and 1, got {threshold}.")


def _token_stride(tokenizer) -> int:
    """Distance in bases between successive token starts."""
    return tokenizer.nmers if getattr(tokenizer, "codon", False) else 1


def token_window(tokenizer, length: int, scores: Tensor, attention_mask: Tensor | None) -> tuple[Tensor, range]:
    """Select valid rows in a centered token output and map them to base offsets in the returned sequence."""
    stride = _token_stride(tokenizer)
    if attention_mask is None:
        count = max(0, (length - getattr(tokenizer, "nmers", 1)) // stride + 1)
        mask = torch.ones(count, dtype=torch.bool)
    else:
        mask = attention_mask.flatten()
    start = max(0, (mask.numel() - scores.shape[0]) // 2)
    rows = mask[start : start + scores.shape[0]].nonzero().flatten()
    first = int(mask[:start].sum()) * stride
    return rows, range(first, first + rows.numel() * stride, stride)


def tokenize_sequence(
    tokenizer,
    sequence: str,
    return_tensors: str | None,
    options: dict[str, Any] | None,
    *,
    alternative: str | None = None,
    add_special_tokens: bool = False,
):
    kwargs = {"add_special_tokens": add_special_tokens, **(options or {})}
    if return_tensors is None:
        return_tensors = "pt"
    # Decoding needs the padding mask even when the model does not receive one.
    decode_only = kwargs.get("return_attention_mask") is False
    if decode_only:
        kwargs["return_attention_mask"] = True
    if kwargs["add_special_tokens"]:
        kwargs["return_special_tokens_mask"] = True
    inputs = tokenizer(sequence, return_tensors=return_tensors, **kwargs)
    if decode_only:
        inputs["sequence_mask"] = inputs.pop("attention_mask")
    if "special_tokens_mask" in inputs:
        # The tokenizer marks added symbols and padding, including when N is also a valid base.
        inputs["sequence_mask"] = inputs.pop("special_tokens_mask") == 0
    nmers = getattr(tokenizer, "nmers", 1)
    if nmers > 1 or kwargs.get("truncation") or kwargs.get("max_length") is not None:
        # Keep the bases the tokens cover. Decoding the tokens would lose bases behind unknown k-mers.
        mask = inputs.get("sequence_mask", inputs.get("attention_mask"))
        count = int(mask.sum()) if mask is not None else inputs["input_ids"].shape[-1]
        length = nmers + (count - 1) * _token_stride(tokenizer) if count else 0
        start = max(0, len(sequence) - length) if getattr(tokenizer, "truncation_side", "right") == "left" else 0
        sequence = sequence[start : start + length]
        if alternative is not None:
            alternative = alternative[start : start + length]
    if alternative is None:
        inputs["sequence"] = sequence
    else:
        other = tokenizer(alternative, return_tensors=return_tensors, **kwargs)
        inputs["reference_sequence"] = sequence
        inputs["alternative_sequence"] = alternative
        inputs["alternative_input_ids"] = other["input_ids"]
        if "attention_mask" in inputs:
            inputs["alternative_attention_mask"] = other["attention_mask"]
    return inputs


def prepare_sequence_inputs(inputs: dict[str, Tensor]) -> Tensor | None:
    if "sequence_mask" not in inputs:
        return inputs.get("attention_mask")
    mask = inputs.pop("sequence_mask")
    if "alternative_input_ids" in inputs:
        # Transformers pads alternative_input_ids with zero instead of the tokenizer's padding ID.
        inputs["alternative_input_ids"] = torch.where(mask.bool(), inputs["alternative_input_ids"], inputs["input_ids"])
    return mask


def model_accepts_argument(model, argument: str) -> bool:
    try:
        return argument in signature(model.forward).parameters
    except (TypeError, ValueError):
        return False


def model_scores(model, outputs: Any, task: str, *, unpack_channels: bool = True) -> tuple[Tensor, list[str] | None]:
    """Only unpack (scores, channels) for pipelines whose models return channel names alongside scores."""
    channels = None
    postprocess = getattr(model, "postprocess", None)
    if callable(postprocess):
        scores = postprocess(outputs)
        if unpack_channels and isinstance(scores, tuple) and len(scores) == 2:
            scores, channels = scores
    else:
        scores = outputs.get("logits") if isinstance(outputs, Mapping) else getattr(outputs, "logits", None)
        if scores is None:
            raise PipelineException(task, "model", "Unable to find logits in model outputs.")
    if unpack_channels and not isinstance(scores, Tensor):
        scores = torch.as_tensor(scores, device="cpu")
    return scores.detach().float().cpu(), list(channels) if channels is not None else None


def output_channels(model, scores: Tensor, prefix: str) -> list[str]:
    channels = getattr(model, "output_channels", None)
    if channels is not None:
        return list(channels)
    size = scores.shape[-1] if scores.ndim else 1
    return [f"{prefix}_{index}" for index in range(size)]


def sample_tensors(scores: Tensor, sample_count: int, *, token_level: bool = False) -> list[Tensor]:
    if sample_count == 1 and scores.ndim <= (2 if token_level else 1):
        return [scores]
    return list(scores)


def axis_scores(
    sequence: str,
    scores: Tensor,
    channels: list[str],
    positions: range | None = None,
    axis_name: str = "position",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if positions is None:
        positions = range(scores.shape[0])
    for index, position in enumerate(positions):
        row: dict[str, Any] = {axis_name: position}
        if axis_name == "position":
            row["nucleotide"] = sequence[position] if position < len(sequence) else None
        row.update({channel: float(scores[index, column].item()) for column, channel in enumerate(channels)})
        rows.append(row)
    return rows


def output_sequences(sequence: str | list[str]) -> list[str]:
    """Return the input sequences of a single or batched model output."""
    return [sequence] if isinstance(sequence, str) else list(sequence)


def variant_outputs(outputs: Mapping[str, Any], sequences: str | list[str]):
    """Keep named tensors together when the Transformers pipeline splits a batch into individual examples."""
    if isinstance(sequences, str):
        return outputs
    return [
        ModelOutput({key: value[i : i + 1] for key, value in outputs.items() if isinstance(value, Tensor)})
        for i in range(len(sequences))
    ]
