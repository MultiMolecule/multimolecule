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

"""Find Euclidean neighbors within each batch using a radius or neighbor count.

Coordinates must be finite. Half precision inputs use ``float32`` distances.
For ``D`` dimensions, the coordinate magnitude limit for each distance dtype
is ``sqrt(finfo.max) / (8 * sqrt(max(D, 1)))``. Exceeding the ``float32``
limit promotes distances to ``float64``. Exceeding the ``float64`` limit raises
``ValueError`` even for an empty result.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from itertools import product
from numbers import Integral, Real

import torch
from torch import Tensor

# Bound the distance workspace independently of the total graph size. Output
# edges and the nearest-neighbor candidates are additional, unavoidable storage.
_DISTANCE_BLOCK_BYTES = 16 * 1024 * 1024

# Building a cell index is useful only once it replaces a substantial distance
# matrix. Very small groups keep the cheaper dense implementation below.
_GRID_MIN_PAIRS = 1024 * 1024


def _empty_edge_index(device: torch.device) -> Tensor:
    return torch.empty((2, 0), dtype=torch.long, device=device)


def _validate_batch(batch: Tensor | None, size: int, device: torch.device, name: str) -> Tensor | None:
    if batch is None:
        return None
    if batch.dim() != 1 or batch.numel() != size:
        raise ValueError(f"{name} must be a 1D tensor with length {size}, but got shape {tuple(batch.shape)}")
    if batch.dtype == torch.bool or batch.is_floating_point() or batch.is_complex():
        raise TypeError(f"{name} must use an integer dtype")
    return batch.to(device=device, dtype=torch.long)


def _validate_positions(pos: Tensor, name: str) -> tuple[torch.dtype, bool]:
    if pos.dim() != 2:
        raise ValueError(f"{name} must have shape (N, D), but got shape {tuple(pos.shape)}")
    if pos.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError(f"{name} must use a supported floating-point dtype, but got {pos.dtype}")
    maximum = pos.abs().amax().item() if pos.numel() else 0.0
    if not math.isfinite(maximum):
        raise ValueError(f"{name} must contain finite coordinates")
    dtype = torch.float32 if pos.dtype in (torch.float16, torch.bfloat16) else pos.dtype
    # Leave room for subtraction, squared norms and MM intermediates. Finite
    # coordinates alone do not imply their squared distances fit in the dtype.
    safe_magnitude = math.sqrt(torch.finfo(dtype).max) / (8 * math.sqrt(max(1, pos.size(1))))
    direct = maximum > safe_magnitude
    if direct:
        dtype = torch.float64
        safe_magnitude = math.sqrt(torch.finfo(dtype).max) / (8 * math.sqrt(max(1, pos.size(1))))
        if maximum > safe_magnitude:
            raise ValueError(f"{name} coordinates exceed the supported float64 distance range")
    return dtype, direct


def _validate_radius(r: float) -> float:
    if isinstance(r, bool) or not isinstance(r, Real):
        raise TypeError("r must be a real number")
    r = float(r)
    if math.isnan(r) or r < 0:
        raise ValueError(f"r must be non-negative and not NaN, but got {r}")
    return r


def _validate_neighbor_count(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, but got {value}")
    return int(value)


def _batch_groups(batch: Tensor | None, size: int, device: torch.device) -> dict[int, Tensor]:
    if not size:
        return {}
    if batch is None:
        return {0: torch.arange(size, device=device)}
    order = batch.argsort(stable=True)
    graph_ids, counts = torch.unique_consecutive(batch[order], return_counts=True)
    groups = {}
    offset = 0
    for graph_id, count in zip(graph_ids.tolist(), counts.tolist()):
        groups[graph_id] = order[offset : offset + count]
        offset += count
    return groups


def _distance_blocks(query: Tensor, reference: Tensor, direct: bool = False) -> tuple[int, int, str]:
    # Spatial coordinates need direct differences even when the point count
    # would normally make cdist switch to matrix multiplication.
    mode = (
        "use_mm_for_euclid_dist"
        if not direct and query.size(1) > 3 and (query.size(0) > 25 or reference.size(0) > 25)
        else "donot_use_mm_for_euclid_dist"
    )
    elements = max(1, _DISTANCE_BLOCK_BYTES // query.element_size())
    if mode == "use_mm_for_euclid_dist":
        # Reserve space for rows recomputed using direct differences.
        elements = max(1, elements // 2)
    columns = min(reference.size(0), elements)
    rows = min(query.size(0), max(1, elements // columns))
    return rows, columns, mode


def _distance_block(
    query: Tensor, reference: Tensor, mode: str, diagonal: int | None, exclude_diagonal: bool
) -> Tensor:
    dist = torch.cdist(query, reference, compute_mode=mode)
    if mode == "use_mm_for_euclid_dist":
        if diagonal is not None:
            dist.diagonal(offset=diagonal).fill_(float("inf"))
        # For nearby points, squared-distance error can reach
        # 4 * D * eps * ||query||². Recheck the entire row before topk when
        # the estimated relative error exceeds sqrt(D * eps).
        tolerance = 2 * (query.size(1) * torch.finfo(query.dtype).eps) ** 0.25
        suspect = dist.amin(dim=1) <= query.norm(dim=1) * tolerance
        if suspect.any():
            dist[suspect] = torch.cdist(query[suspect], reference, compute_mode="donot_use_mm_for_euclid_dist")
    if diagonal is not None:
        dist.diagonal(offset=diagonal).fill_(float("inf") if exclude_diagonal else 0.0)
    return dist


def _nearest_blocks(
    query: Tensor, reference: Tensor, k: int, exclude_diagonal: bool = False, direct: bool = False
) -> Iterator[tuple[int, Tensor, Tensor]]:
    self_search = query is reference
    rows, columns, mode = _distance_blocks(query, reference, direct)
    for row_start in range(0, query.size(0), rows):
        local_query = query[row_start : row_start + rows]
        best_dist = best_index = None
        for column_start in range(0, reference.size(0), columns):
            dist = _distance_block(
                local_query,
                reference[column_start : column_start + columns],
                mode,
                row_start - column_start if self_search else None,
                exclude_diagonal,
            )
            local_dist, local_index = dist.topk(min(k, dist.size(1)), dim=1, largest=False)
            del dist
            if column_start:
                local_index = local_index + column_start
            if best_dist is None:
                best_dist, best_index = local_dist, local_index
            else:
                assert best_index is not None
                candidates = torch.cat((best_dist, local_dist), dim=1)
                indices = torch.cat((best_index, local_index), dim=1)
                best_dist, selection = candidates.topk(min(k, candidates.size(1)), dim=1, largest=False)
                best_index = indices.gather(1, selection)
        assert best_dist is not None and best_index is not None
        yield row_start, best_dist, best_index


def _grid_radius_pairs(
    query: Tensor, reference: Tensor, r: float, k: int, exclude_diagonal: bool, direct: bool
) -> Tensor | None:
    """Use neighboring CPU grid cells, or return None for the dense fallback.

    Points in one query cell share the same candidate cells. Batched cdist
    therefore compares each occupied query cell with its local candidates,
    rather than constructing a ragged candidate list for every point.
    """
    dimension = query.size(1)
    if (
        query.device.type != "cpu"
        or dimension not in (1, 2, 3)
        or query.size(0) * reference.size(0) < _GRID_MIN_PAIRS
        or direct
        or not math.isfinite(r)
    ):
        return None

    # Enlarge the cells slightly and limit the grid's dynamic range. The margin
    # dominates float64 division/subtraction rounding at this range, so points
    # strictly closer than r cannot skip an adjacent cell at a boundary.
    width = r * (1 + 2**-20)
    if not math.isfinite(width) or width < torch.finfo(torch.float64).tiny:
        return None
    origin = torch.minimum(query.amin(dim=0), reference.amin(dim=0)).double()
    query_cells = (query.double() - origin) / width
    reference_cells = (reference.double() - origin) / width
    extent = torch.maximum(query_cells.amax(dim=0), reference_cells.amax(dim=0))
    if not bool((extent <= 2**20).all()):
        return None
    query_cells = query_cells.floor().long() + 1
    reference_cells = reference_cells.floor().long() + 1
    shape = extent.floor().long() + 3
    strides = torch.ones(dimension, dtype=torch.long)
    if dimension > 1:
        strides[:-1] = shape[1:].flip(0).cumprod(0).flip(0)
    query_keys = (query_cells * strides).sum(dim=1)
    reference_keys, reference_order = (reference_cells * strides).sum(dim=1).sort(stable=True)
    query_keys, query_order = query_keys.sort(stable=True)
    _, query_counts = torch.unique_consecutive(query_keys, return_counts=True)
    query_starts = query_counts.cumsum(0) - query_counts
    cells = query_cells[query_order[query_starts]]
    offsets = torch.tensor(tuple(product((-1, 0, 1), repeat=dimension)), dtype=torch.long)
    neighbor_keys = ((cells[:, None] + offsets) * strides).sum(dim=2)
    left = torch.searchsorted(reference_keys, neighbor_keys)
    counts = torch.searchsorted(reference_keys, neighbor_keys, right=True) - left
    reference_counts = counts.sum(dim=1)
    # Dense or poorly distributed neighborhoods do not repay the grid setup and
    # padding. Avoid both wasted work and an oversized single-cell workspace.
    candidate_pairs = (query_counts * reference_counts).sum().item()
    if candidate_pairs > query.size(0) * reference.size(0) // 4:
        return None
    max_query = int(query_counts.max())
    max_reference = int(reference_counts.max())
    if not max_reference:
        return _empty_edge_index(query.device)
    # Conservatively estimate explicit block tensors: cdist and masks, topk's
    # distances/indices plus gathered sources, nonzero's three index arrays,
    # and the two output gathers. Final edge storage and the O(3**D * N) grid
    # index are separate. Operator-internal allocator workspace is not counted;
    # this estimate does not bound total process memory.
    selected_width = min(k, max_reference)
    selection_bytes = query.element_size() + 2 * 8 if k < max_reference else 0
    bytes_per_cell = max_query * max_reference * (query.element_size() + 3) + (max_query + max_reference) * (
        3 * dimension * query.element_size() + 6 * 8
    )
    bytes_per_cell += max_query * selected_width * (selection_bytes + 5 * 8)
    bytes_per_cell += 2 * offsets.size(0) * 8
    cells_per_block = _DISTANCE_BLOCK_BYTES // bytes_per_cell
    if not cells_per_block:
        return None

    self_search = query is reference
    query_rank = torch.arange(max_query)
    reference_rank = torch.arange(max_reference)
    pairs = []
    for start in range(0, query_counts.numel(), cells_per_block):
        stop = start + cells_per_block
        local_query_counts = query_counts[start:stop]
        local_reference_counts = reference_counts[start:stop]
        query_index = query_starts[start:stop, None] + query_rank
        query_index = query_order[query_index.clamp_max(query.size(0) - 1)]
        local_counts = counts[start:stop]
        cumulative = local_counts.cumsum(dim=1)
        ranks = reference_rank.expand(local_counts.size(0), -1).contiguous()
        cell = torch.searchsorted(cumulative, ranks, right=True).clamp_max(offsets.size(0) - 1)
        before = (cumulative - local_counts).gather(1, cell)
        reference_index = left[start:stop].gather(1, cell) + ranks - before
        reference_index = reference_order[reference_index.clamp_max(reference.size(0) - 1)]
        # Candidate dimensions are at most three. Direct differences avoid MM
        # cancellation changing the strict cutoff near a cell boundary.
        dist = torch.cdist(query[query_index], reference[reference_index], compute_mode="donot_use_mm_for_euclid_dist")
        query_valid = query_rank[None] < local_query_counts[:, None]
        reference_valid = reference_rank[None] < local_reference_counts[:, None]
        dist.masked_fill_(~reference_valid[:, None], float("inf"))
        if self_search:
            diagonal = query_index[:, :, None] == reference_index[:, None, :]
            diagonal &= reference_valid[:, None]
            dist.masked_fill_(diagonal, float("inf") if exclude_diagonal else 0.0)
        if k < max_reference:
            dist, selected = dist.topk(k, dim=2, largest=False)
            source = reference_index[:, None].expand(-1, max_query, -1).gather(2, selected)
        else:
            source = reference_index[:, None].expand(-1, max_query, -1)
        cell_index, row, column = ((dist < r) & query_valid[:, :, None]).nonzero(as_tuple=True)
        pairs.append(torch.stack((query_index[cell_index, row], source[cell_index, row, column])))
        # Release the large temporaries before allocating the next block.
        del dist, source, cell_index, row, column
        if k < max_reference:
            del selected
        if self_search:
            del diagonal
    result = torch.cat(pairs, dim=1)
    # Radius results keep the established query-major, source-index ordering.
    return result[:, (result[0] * reference.size(0) + result[1]).argsort()]


def _radius_pairs(
    query: Tensor, reference: Tensor, r: float, k: int, exclude_diagonal: bool = False, direct: bool = False
) -> Tensor:
    indexed = _grid_radius_pairs(query, reference, r, k, exclude_diagonal, direct)
    if indexed is not None:
        return indexed
    # Use direct differences so cancellation cannot move points across the strict cutoff.
    pairs = []
    if k < reference.size(0):
        for row_start, dist, index in _nearest_blocks(query, reference, k, exclude_diagonal, direct=True):
            # radius historically emits neighbors in original-index order,
            # whereas knn emits them in distance order.
            index, order = index.sort(dim=1)
            valid = dist.gather(1, order) < r
            row, column = valid.nonzero(as_tuple=True)
            pairs.append(torch.stack((row + row_start, index[row, column])))
    else:
        self_search = query is reference
        rows, columns, mode = _distance_blocks(query, reference, direct=True)
        for row_start in range(0, query.size(0), rows):
            row_pairs = []
            for column_start in range(0, reference.size(0), columns):
                dist = _distance_block(
                    query[row_start : row_start + rows],
                    reference[column_start : column_start + columns],
                    mode,
                    row_start - column_start if self_search else None,
                    exclude_diagonal,
                )
                row, column = (dist < r).nonzero(as_tuple=True)
                row_pairs.append(torch.stack((row + row_start, column + column_start)))
                del dist
            local_pairs = torch.cat(row_pairs, dim=1)
            if columns < reference.size(0):
                order = (local_pairs[0] * reference.size(0) + local_pairs[1]).argsort()
                local_pairs = local_pairs[:, order]
            pairs.append(local_pairs)
    return torch.cat(pairs, dim=1)


@torch.no_grad()
def radius_graph(
    pos: Tensor,
    r: float,
    batch: Tensor | None = None,
    max_num_neighbors: int = 32,
    loop: bool = False,
) -> Tensor:
    """Connect each node to its nearest neighbors at Euclidean distance strictly below ``r``.

    Args:
        pos: Finite floating-point coordinates of shape ``(N, D)``.
        r: Nonnegative cutoff radius. Use ``+inf`` for no distance limit.
        batch: Integer graph IDs of shape ``(N,)``. Edges stay within each
            graph. By default, all nodes belong to one graph.
        max_num_neighbors: Nonnegative integer limit on neighbors per node.
        loop: Whether a node can be its own neighbor.

    Returns:
        A ``torch.long`` tensor of shape ``(2, E)`` on ``pos.device``. Each column
        is ``(neighbor, node)``. Ties at the neighbor limit can be resolved
        in any order.

    Half precision coordinates use ``float32`` distances. Large coordinates
    may require ``float64`` or raise ``ValueError`` if they exceed its safe
    range. Rounding can affect neighbors near the cutoff.
    """
    distance_dtype, direct = _validate_positions(pos, "pos")
    r = _validate_radius(r)
    max_num_neighbors = _validate_neighbor_count(max_num_neighbors, "max_num_neighbors")
    batch = _validate_batch(batch, pos.size(0), pos.device, "batch")
    if not pos.size(0) or max_num_neighbors == 0 or r == 0:
        return _empty_edge_index(pos.device)

    pos = pos.to(dtype=distance_dtype)
    edge_indices = []
    for idx in _batch_groups(batch, pos.size(0), pos.device).values():
        local_pos = pos[idx]
        target, source = _radius_pairs(local_pos, local_pos, r, max_num_neighbors, not loop, direct)
        edge_indices.append(torch.stack([idx[source], idx[target]], dim=0))

    if edge_indices:
        return torch.cat(edge_indices, dim=1)
    return _empty_edge_index(pos.device)


@torch.no_grad()
def radius(
    x: Tensor,
    y: Tensor,
    r: float,
    batch_x: Tensor | None = None,
    batch_y: Tensor | None = None,
    max_num_neighbors: int = 10000,
) -> Tensor:
    """Find neighbors in ``x`` for each point in ``y`` with the same batch ID.

    Args:
        x: Finite floating-point coordinates of shape ``(N, D)``.
        y: Coordinates of shape ``(M, D)`` with the same dtype and device as ``x``.
        r: Nonnegative cutoff radius. Use ``+inf`` for no distance limit.
        batch_x: Integer batch IDs of shape ``(N,)``. Defaults to zeros.
        batch_y: Integer batch IDs of shape ``(M,)``. Defaults to zeros.
        max_num_neighbors: Nonnegative integer limit on the number of nearest
            neighbors retained for each point in ``y``.

    Returns:
        A ``torch.long`` tensor of shape ``(2, E)`` on ``x.device``. Each column
        is a pair ``(i, j)`` with ``||y[i] - x[j]|| < r``. Ties at the neighbor
        limit can be resolved in any order.

    Coordinate limits and distance precision follow :func:`radius_graph`.
    """
    dtype_x, direct_x = _validate_positions(x, "x")
    dtype_y, direct_y = _validate_positions(y, "y")
    if x.device != y.device:
        raise ValueError("x and y must be on the same device")
    if x.size(-1) != y.size(-1):
        raise ValueError(f"x and y must have the same feature dimension, got {x.size(-1)} and {y.size(-1)}")
    if x.dtype != y.dtype:
        raise TypeError(f"x and y must have the same dtype, got {x.dtype} and {y.dtype}")
    r = _validate_radius(r)
    max_num_neighbors = _validate_neighbor_count(max_num_neighbors, "max_num_neighbors")
    batch_x = _validate_batch(batch_x, x.size(0), x.device, "batch_x")
    batch_y = _validate_batch(batch_y, y.size(0), y.device, "batch_y")
    if not x.size(0) or not y.size(0) or max_num_neighbors == 0 or r == 0:
        return _empty_edge_index(x.device)

    distance_dtype = torch.promote_types(dtype_x, dtype_y)
    x, y = x.to(dtype=distance_dtype), y.to(dtype=distance_dtype)
    groups_x = _batch_groups(batch_x, x.size(0), x.device)
    groups_y = _batch_groups(batch_y, y.size(0), y.device)
    edge_indices = []
    for graph_id, idx_x in groups_x.items():
        idx_y = groups_y.get(graph_id)
        if idx_y is None:
            continue
        src_local, dst_local = _radius_pairs(y[idx_y], x[idx_x], r, max_num_neighbors, direct=direct_x or direct_y)
        edge_indices.append(torch.stack([idx_y[src_local], idx_x[dst_local]], dim=0))

    if edge_indices:
        return torch.cat(edge_indices, dim=1)
    return _empty_edge_index(x.device)


@torch.no_grad()
def knn_graph(
    pos: Tensor,
    k: int,
    batch: Tensor | None = None,
    loop: bool = False,
) -> Tensor:
    """Find up to ``k`` nearest neighbors per node within each graph.

    Args:
        pos: Finite floating-point coordinates of shape ``(N, D)``.
        k: Nonnegative integer number of neighbors to select.
        batch: Integer graph IDs of shape ``(N,)``. By default, all nodes
            belong to one graph.
        loop: Whether a node can be its own neighbor.

    Returns:
        A ``torch.long`` tensor of shape ``(2, E)`` on ``pos.device``. Each column
        is ``(neighbor, node)``. Equally distant neighbors can appear in any order.

    Coordinate limits and distance precision follow :func:`radius_graph`.
    """
    distance_dtype, direct = _validate_positions(pos, "pos")
    k = _validate_neighbor_count(k, "k")
    batch = _validate_batch(batch, pos.size(0), pos.device, "batch")
    if not pos.size(0) or k == 0:
        return _empty_edge_index(pos.device)

    pos = pos.to(dtype=distance_dtype)
    edge_indices = []
    for idx in _batch_groups(batch, pos.size(0), pos.device).values():
        local_pos = pos[idx]
        n = local_pos.size(0)
        actual_k = min(k, n - (0 if loop else 1))
        if actual_k <= 0:
            continue
        for row_start, _, topk_idx in _nearest_blocks(local_pos, local_pos, actual_k, not loop, direct):
            target = torch.arange(row_start, row_start + topk_idx.size(0), device=pos.device)
            target = target.unsqueeze(1).expand_as(topk_idx).reshape(-1)
            source = topk_idx.reshape(-1)
            edge_indices.append(torch.stack([idx[source], idx[target]], dim=0))

    if edge_indices:
        return torch.cat(edge_indices, dim=1)
    return _empty_edge_index(pos.device)
