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

from typing import Any, Dict, Literal, cast
from warnings import warn

import torch
from transformers.pipelines.base import GenericTensor, Pipeline, PipelineException

from multimolecule.utils import contact_map_to_dot_bracket

from ._utils import check_threshold, output_sequences, prepare_sequence_inputs, tokenize_sequence

Matching = Literal["greedy", "blossom"]


class RnaSecondaryStructurePipeline(Pipeline):
    """
    RNA secondary structure prediction pipeline using any `ModelWithSecondaryStructureHead`.

    Examples:

    ```python
    >>> import multimolecule
    >>> from transformers import pipeline

    >>> predictor = pipeline("rna-secondary-structure", model="multimolecule/ernierna-ss")
    >>> output = predictor("UAGCUUAUCAGACUGAUGUUG")
    >>> output["secondary_structure"]  # doctest: -ELLIPSIS
    '.(.................).'

    ```

    Learn more about the basics of using a pipeline in the [pipeline tutorial](../pipeline_tutorial)

    This secondary structure prediction pipeline can currently be loaded from [`pipeline`] using the following task
    identifier: `"rna-secondary-structure"`.

    The models that this pipeline can use are models that have been trained with a RNA secondary structure prediction
    objective, which includes the bi-directional models in the library. See the up-to-date list of available models on
    [huggingface.co/models](https://huggingface.co/models?filter=rna-secondary-structure).
    """

    threshold: float = 0.5
    output_contact_map: bool = False
    matching: Matching = "greedy"

    def preprocess(
        self, inputs, return_tensors=None, tokenizer_kwargs=None, **preprocess_parameters
    ) -> Dict[str, GenericTensor]:
        return tokenize_sequence(self.tokenizer, inputs, return_tensors, tokenizer_kwargs, add_special_tokens=True)

    def _forward(self, model_inputs):
        sequence_mask = prepare_sequence_inputs(model_inputs)
        sequence = model_inputs.pop("sequence")
        # Transformers splits every returned field by sample, but attention tuples are indexed by layer.
        outputs = self.model(**model_inputs)
        model_outputs = {
            key: outputs[key] for key in ("contact_map", "logits_ss", "logits") if outputs.get(key) is not None
        }
        model_outputs["input_ids"] = model_inputs["input_ids"]
        model_outputs["sequence"] = sequence
        model_outputs["attention_mask"] = model_inputs.get("attention_mask")
        model_outputs["sequence_mask"] = sequence_mask

        if len(model_inputs["input_ids"]) > 1 and not getattr(self.model, "supports_batch_process", False):
            warn(
                "This model does not declare support for batched predictions.",
                RuntimeWarning,
                stacklevel=2,
            )
        return model_outputs

    def _postprocess(self, logits: GenericTensor) -> GenericTensor:
        """Convert pre-activation pairing `logits` to a [0, 1] contact map: apply sigmoid and clear the diagonal.

        Applied only to `logits`/`logits_ss` outputs; `contact_map` outputs are already post-sigmoid.
        """
        if logits.ndim == 3:
            logits = logits.squeeze(-1)
        if logits.ndim != 2:
            raise ValueError(
                "Expected a 2D contact map of shape (L, L) or a 3D tensor of shape (L, L, 1), "
                f"but got shape {tuple(logits.shape)}."
            )
        return logits.sigmoid().fill_diagonal_(0)

    def postprocess(
        self,
        model_outputs,
        threshold: float | None = None,
        output_contact_map: bool | None = None,
        matching: str | None = None,
    ):
        if threshold is None:
            threshold = self.threshold
        if output_contact_map is None:
            output_contact_map = self.output_contact_map
        if matching is None:
            matching = self.matching
        matching = cast(Matching, matching)

        input_ids = model_outputs["input_ids"]
        attention_mask = model_outputs.get("attention_mask")
        # Output contract for RNA secondary-structure models:
        #   * `contact_map` (and whatever `model.postprocess` returns) is already in probability space [0, 1]
        #     and is used as-is;
        #   * `logits` / `logits_ss` are pre-activation pairing scores and must be passed through a sigmoid.
        if hasattr(self.model, "postprocess"):
            outputs = self.model.postprocess(
                outputs=model_outputs,
                input_ids=input_ids,
                attention_mask=attention_mask,
                threshold=threshold,
            )
            is_logits = False
        elif model_outputs.get("contact_map") is not None:
            outputs = model_outputs["contact_map"]
            is_logits = False
        elif model_outputs.get("logits_ss") is not None:
            outputs = model_outputs["logits_ss"]
            is_logits = True
        elif model_outputs.get("logits") is not None:
            outputs = model_outputs["logits"]
            is_logits = True
        else:
            raise PipelineException(
                "rna-secondary-structure",
                self.model.base_model_prefix,
                "Unable to find a contact map or logits in model outputs.",
            )
        if outputs.ndim == 4 and outputs.shape[-1] == 1:
            outputs = outputs.squeeze(-1)

        if len(input_ids) == 1 and (outputs.ndim == 2 or len(outputs) != 1):
            outputs = (outputs,)
        sequences = output_sequences(model_outputs["sequence"])
        results = []
        for i, (sequence, contact_map) in enumerate(zip(sequences, outputs)):
            left_padding = (
                not attention_mask[i, 0] if attention_mask is not None else self.tokenizer.padding_side == "left"
            )
            start = contact_map.size(0) - len(sequence) if left_padding else 0
            window = slice(start, start + len(sequence))
            contact_map = contact_map[window, window]
            if is_logits:
                contact_map = self._postprocess(contact_map)
            result = {
                "sequence": sequence,
                "secondary_structure": contact_map_to_dot_bracket(
                    contact_map, unsafe=True, threshold=threshold, matching=matching
                ),
            }
            if output_contact_map:
                if contact_map.dtype == torch.bfloat16:
                    contact_map = contact_map.float()
                result["contact_map"] = contact_map.detach().cpu().numpy()
            results.append(result)
        return results[0] if len(input_ids) == 1 else results

    def _sanitize_parameters(
        self,
        threshold: float | None = None,
        output_contact_map: bool | None = None,
        matching: str | None = None,
        tokenizer_kwargs=None,
    ):
        preprocess_params = {}
        postprocess_params: dict[str, Any] = {}

        if tokenizer_kwargs is not None:
            preprocess_params["tokenizer_kwargs"] = tokenizer_kwargs

        if threshold is not None:
            check_threshold(threshold, "rna-secondary-structure", getattr(self.model, "base_model_prefix", "model"))
            postprocess_params["threshold"] = threshold
        if output_contact_map is not None:
            if not isinstance(output_contact_map, bool):
                raise PipelineException(
                    "rna-secondary-structure",
                    self.model.base_model_prefix,
                    f"output_contact_map must be a boolean, but got {type(output_contact_map)}.",
                )
            postprocess_params["output_contact_map"] = output_contact_map
        if matching is not None:
            if matching not in ("greedy", "blossom"):
                raise PipelineException(
                    "rna-secondary-structure",
                    self.model.base_model_prefix,
                    f"matching must be 'greedy' or 'blossom', but got {matching!r}.",
                )
            postprocess_params["matching"] = cast(Matching, matching)
        return preprocess_params, {}, postprocess_params

    def __init__(
        self,
        *args,
        threshold: float | None = None,
        output_contact_map: bool | None = None,
        matching: str | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if not isinstance(self.model, torch.nn.Module):
            raise NotImplementedError("Only PyTorch is supported for RNA secondary structure prediction.")
        if threshold is None:
            threshold = getattr(getattr(self.model, "config", None), "threshold", None)
        _, _, params = self._sanitize_parameters(
            threshold=threshold, output_contact_map=output_contact_map, matching=matching
        )
        self.threshold = params.get("threshold", self.threshold)
        self.output_contact_map = params.get("output_contact_map", self.output_contact_map)
        self.matching = params.get("matching", self.matching)

    def __call__(self, inputs, **kwargs):
        """
        Predict the secondary structure of the RNA sequence(s) given as inputs.

        Args:
            inputs (`str` or `List[str]`):
                One or several RNA sequences.
            threshold (`float`, *optional*):
                The threshold to use for determining if a contact is present or not. If not provided, the default is
                `0.5`. The value must be between 0 and 1.
            output_contact_map (`bool`, *optional*):
                Whether to output the contact map along with the secondary structure. If not provided, the default is
                `False`.
            matching (`str`, *optional*):
                Conflict resolver for bases with multiple candidate partners: `"greedy"` (default) or `"blossom"`.

        Return:
            `dict` or `List[dict]`:
                Each result comes as a dictionary with the following keys:

                - **sequence** (`str`) -- The input RNA sequence.
                - **secondary_structure** (`str`) -- The predicted dot-bracket notation string.
                - **contact_map** (`np.ndarray`, *optional*) -- The post-processed contact map probabilities.
        """
        outputs = super().__call__(inputs, **kwargs)
        if isinstance(inputs, list) and len(inputs) == 1:
            return outputs[0]
        return outputs
