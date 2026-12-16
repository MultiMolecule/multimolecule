# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule
#
# This file is part of MultiMolecule.
#
# MultiMolecule is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.
#
# MultiMolecule is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# For additional terms and clarifications, please refer to our License FAQ at:
# <https://multimolecule.danling.org/about/license-faq>.
#
from __future__ import annotations

from math import prod

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment as _scipy_linear_sum_assignment
from torch import Tensor

_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


@torch.library.custom_op("multimolecule::linear_sum_assignment", mutates_args=())
def _linear_sum_assignment_op(costs: Tensor, maximize: bool) -> Tensor:
    batch_size, rows, columns = costs.shape
    size = min(rows, columns)
    if costs.dtype == torch.int64:
        # Every row of a wide matrix (column of a tall one) is matched once.
        # Remove its offset before conversion so large common costs don't hide small differences.
        matrices = costs.detach().cpu().numpy()
        axis = -1 if rows <= columns else -2
        if maximize:
            left, right = matrices.max(axis=axis, keepdims=True), matrices
        else:
            left, right = matrices, matrices.min(axis=axis, keepdims=True)
        # The full difference between two signed int64 values fits in uint64.
        matrices = np.subtract(left, right, dtype=np.uint64, casting="unsafe")
        if rows == columns:
            matrices -= matrices.min(axis=-2, keepdims=True)
        maximize = False
    else:
        matrices = costs.detach().to(device="cpu", dtype=torch.float64).numpy()
    output = torch.empty((2, batch_size, size), dtype=torch.long)
    output_np = output.numpy()
    for index, matrix in enumerate(matrices):
        row_ind, col_ind = _scipy_linear_sum_assignment(matrix, maximize=maximize)
        output_np[0, index] = row_ind
        output_np[1, index] = col_ind
    return output.to(device=costs.device, non_blocking=True)


@_linear_sum_assignment_op.register_fake
def _(costs: Tensor, maximize: bool) -> Tensor:
    batch_size, rows, columns = costs.shape
    return costs.new_empty((2, batch_size, min(rows, columns)), dtype=torch.long)


def linear_sum_assignment(cost_matrix: Tensor, maximize: bool = False) -> tuple[Tensor, Tensor]:
    """Find an optimal assignment covering the smaller matrix dimension.

    Args:
        cost_matrix: Real numeric tensor of shape ``(*batch, rows, columns)``.
            Use ``+inf`` to forbid a pair when minimizing or ``-inf`` when
            maximizing. Each batch member must admit a full assignment.
        maximize: Maximize the sum of selected entries instead of minimizing.

    Returns:
        A ``(row_indices, col_indices)`` pair of ``torch.long`` tensors, each of
        shape ``(*batch, min(rows, columns))`` on ``cost_matrix.device``, sorted
        by ascending ``row_indices``.

    The solver runs on CPU in ``float64``.
    Supports ``torch.compile``. The returned indices are non-differentiable.

    Raises:
        TypeError: ``cost_matrix`` is not a dense real numeric tensor, or
            ``maximize`` is not a ``bool``.
        ValueError: ``cost_matrix`` has fewer than 2 dimensions, contains
            ``NaN`` or an incompatible infinity, or is infeasible.
    """
    if not isinstance(cost_matrix, Tensor):
        raise TypeError("cost_matrix must be a torch tensor.")
    if cost_matrix.layout != torch.strided:
        raise TypeError("cost_matrix must be a dense strided tensor.")
    if cost_matrix.ndim < 2:
        raise ValueError("cost_matrix must have at least two dimensions.")
    if not isinstance(maximize, bool):
        raise TypeError("maximize must be a bool.")
    if cost_matrix.dtype not in _INTEGER_DTYPES and not cost_matrix.is_floating_point():
        raise TypeError("cost_matrix must contain real floating-point or integer values.")

    batch_shape = cost_matrix.shape[:-2]
    rows, columns = cost_matrix.shape[-2:]
    size = min(rows, columns)
    batch_size = prod(batch_shape)
    if size == 0 or batch_size == 0:
        empty = torch.empty((*batch_shape, size), dtype=torch.long, device=cost_matrix.device)
        return empty, empty.clone()

    packed = _linear_sum_assignment_op(cost_matrix.detach().reshape(batch_size, rows, columns), maximize)
    row_indices, col_indices = packed.reshape(2, *batch_shape, size).unbind(0)
    return row_indices, col_indices
