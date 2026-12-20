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

from typing import Optional

import torch
from chanfig import FlatDict


class BaseHeadConfig(FlatDict):
    def loss_options(self, dtype: torch.dtype | None = None) -> dict:
        """Build loss options with serialized weights in the model dtype."""
        options = dict(self.get("loss") or {})
        for key in ("weight", "pos_weight"):
            value = options.get(key)
            if isinstance(value, (list, int, float)):
                options[key] = torch.tensor(value, dtype=dtype or torch.get_default_dtype())
        return options

    def to_dict(self, flatten: bool = False) -> dict:
        config = super().to_dict(flatten)
        for name, value in (config.get("loss") or {}).items():
            if isinstance(value, torch.Tensor):
                config["loss"][name] = value.tolist()
        return config


class HeadConfig(BaseHeadConfig):
    r"""
    Prediction head settings.

    Args:
        num_labels: Number of output channels. Defaults to `config.num_labels`.
        problem_type: Task (`binary`, `regression`, `multiclass` or `multilabel`). Defaults to `config.problem_type`.
        hidden_size: Input feature dimension. Defaults to `config.hidden_size`.
        dropout: Dropout probability for hidden states.
        transform: Transformation applied before the output layer.
        transform_act: Activation for the transformation.
        bias: Whether the output layer includes a bias.
        act: Activation applied to the predictions.
        layer_norm_eps: Epsilon for layer normalization.
        output_name: Model output field to read. Each head defines its default.
        type: Head type used by [`PolyModel`][multimolecule.PolyModel].
        loss_weight: Multiplier for the task loss. `None` leaves the loss unchanged.
    """

    num_labels: Optional[int] = None
    problem_type: Optional[str] = None
    hidden_size: Optional[int] = None
    dropout: float = 0.0
    transform: Optional[str] = None
    transform_act: Optional[str] = "gelu"
    bias: bool = True
    act: Optional[str] = None
    layer_norm_eps: float = 1e-12
    output_name: Optional[str] = None
    type: Optional[str] = None
    loss_weight: Optional[float] = None


class MaskedLMHeadConfig(BaseHeadConfig):
    r"""
    Masked language modeling head settings.

    Args:
        hidden_size: Input feature dimension. Defaults to `config.hidden_size`.
        dropout: Dropout probability for hidden states.
        transform: Transformation applied before the output layer.
        transform_act: Activation for the transformation.
        bias: Whether the output layer includes a bias.
        act: Activation applied to the predictions.
        layer_norm_eps: Epsilon for layer normalization.
        output_name: Model output field to read. Each head defines its default.
        loss_weight: Multiplier for the task loss. `None` leaves the loss unchanged.
    """

    hidden_size: Optional[int] = None
    dropout: float = 0.0
    transform: Optional[str] = "nonlinear"
    transform_act: Optional[str] = "gelu"
    bias: bool = True
    act: Optional[str] = None
    layer_norm_eps: float = 1e-12
    output_name: Optional[str] = None
    loss_weight: Optional[float] = None
