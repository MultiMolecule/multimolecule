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

from typing import Mapping, Tuple

from torch import Tensor
from transformers.modeling_outputs import ModelOutput

from .generic import PredictionHead
from .output import HeadOutput
from .registry import HEADS


@HEADS.register("sequence")
class SequencePredictionHead(PredictionHead):
    r"""
    Predict one set of labels per sequence from the pooled output.

    Args:
        config: Model configuration.
        head_config: Head settings. Defaults to `config.head`.
    """

    output_name: str = "pooler_output"
    r"""Default model output field."""

    def forward(  # type: ignore[override]  # pylint: disable=arguments-renamed
        self,
        outputs: ModelOutput | Mapping[str, Tensor] | Tuple[Tensor, ...],
        labels: Tensor | None = None,
        output_name: str | None = None,
        **kwargs,
    ) -> HeadOutput:
        r"""
        Predict labels from the pooled sequence representation.

        Args:
            outputs: The outputs of the model.
            labels: The labels for the head.
            output_name: Model output field to read. Defaults to `self.output_name`.
        """
        if isinstance(outputs, (Mapping, ModelOutput)):
            output = outputs[output_name or self.output_name]
        elif isinstance(outputs, tuple):
            output = outputs[1]
        else:
            raise ValueError(f"Unsupported type for outputs: {type(outputs)}")
        return super().forward(output, labels, **kwargs)
