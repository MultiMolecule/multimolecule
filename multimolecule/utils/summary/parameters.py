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

from torch import nn


def count_parameters(
    model: nn.Module, trainable: bool = True, unique: bool = True, format_spec: str | None = None
) -> int | str:
    """
    Count the number of parameters in a PyTorch model, optionally only counting
    those that require gradients (i.e., are trainable) and/or are unique.

    Args:
        model (torch.nn.Module): The model for which to count the parameters.
        trainable (bool, optional): Whether to count only parameters that require gradients.
            Default to True.
        unique (bool, optional): Whether to count only unique parameters.
            Default to True.
        format_spec (str, optional): Format specifier for a string result. If omitted,
            returns an int.

    Returns:
        int | str: The number of parameters in the model, according to the criteria specified by `trainable` and
            `unique`.

    Examples:
        >>> from torchvision import models

        >>> model = models.alexnet()
        >>> count_parameters(model)
        61100840
        >>> count_parameters(model, format_spec=",")
        '61,100,840'

        >>> model = models.vgg16()
        >>> count_parameters(model)
        138357544
        >>> count_parameters(model, format_spec=",")
        '138,357,544'

        >>> model = models.resnet50()
        >>> count_parameters(model)
        25557032
        >>> count_parameters(model, format_spec=",")
        '25,557,032'
    """

    num_parameters = sum(
        parameter.numel()
        for _, parameter in model.named_parameters(remove_duplicate=unique)
        if not trainable or parameter.requires_grad
    )
    if format_spec is not None:
        return format(num_parameters, format_spec)
    return num_parameters
