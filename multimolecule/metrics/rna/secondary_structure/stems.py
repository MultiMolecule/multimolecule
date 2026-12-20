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

from typing import TYPE_CHECKING, Optional, Tuple

import torch
from torch import Tensor

from ....utils.rna.secondary_structure import StemEdgeType, contact_map_to_pairs, pairs_to_duplex_segment_arrays
from ....utils.rna.secondary_structure.notations import _torch_contact_map_to_pairs_float
from .common import (
    MATCH_TIEBREAK_OVERLAP,
    MATCH_TIEBREAK_SIZE,
    bipartite_match,
    f1_from_confusion,
    make_confusion_matrix,
    neighbor_match_score,
    pack_neighbors,
    pair_overlap_score_matrix,
    precision_from_confusion,
    recall_from_confusion,
)
from .functional import binary_precision_recall_curve, ranking_scores

if TYPE_CHECKING:
    from .context import RnaSecondaryStructureContext

_STEM_PR_MIN_LEN = 2


def stems_from_arrays(lengths: Tensor, pair_ids: Tensor, base: int) -> Tensor:
    """Recover each stem's endpoints from its first and last actual pairs."""
    ends = lengths.cumsum(0)
    first, last = pair_ids[ends - lengths], pair_ids[ends - 1]
    return torch.stack([first // base, last // base, first % base, last % base], dim=1)


def stem_ids_from_arrays(lengths: Tensor, pair_ids: Tensor, base: int) -> Tensor:
    return _stem_ids_from_stems(stems_from_arrays(lengths, pair_ids, base), base)


def _stem_ids_from_stems(stems: Tensor, base: int) -> Tensor:
    if stems.numel() == 0:
        return stems.new_empty((0,), dtype=torch.long)
    stems = stems.to(dtype=torch.long)
    base = int(base)
    return (((stems[:, 0] * base + stems[:, 1]) * base + stems[:, 2]) * base) + stems[:, 3]


def event_stem_ids(events: Tensor, base: int) -> Tensor:
    return _stem_ids_from_stems(events.reshape(-1, 4), base).reshape(-1, 2)


def stem_ids_from_events(events: Tensor, base: int) -> Tensor:
    return torch.unique(event_stem_ids(events, base))


def stem_segment_data(pairs: Tensor, base: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    # A stem can span bulges, so its pairs need not be adjacent on either strand.
    pair_i, pair_j, starts, lengths = pairs_to_duplex_segment_arrays(pairs)
    stem_ids = torch.repeat_interleave(torch.arange(starts.numel(), device=pairs.device), lengths)
    pair_ids = pair_i * base + pair_j
    return pair_i[starts], pair_j[starts], lengths, pair_ids, stem_ids


def stem_pair_data_from_segments(segments, base: int, device: torch.device) -> Tuple[Tensor, Tensor, Tensor]:
    lengths = torch.tensor([len(seg) for seg in segments], device=device, dtype=torch.long)
    stem_ids = torch.repeat_interleave(torch.arange(len(segments), device=device), lengths)
    pair_ids = torch.tensor([i * base + j for seg in segments for i, j in seg.pairs], device=device, dtype=torch.long)
    return lengths, pair_ids, stem_ids


def stem_edge_adjacency_by_type(edges, stem_count: int) -> dict[int, dict[int, set[int]]]:
    adj: dict[int, dict[int, set[int]]] = {
        idx: {int(edge_type): set() for edge_type in StemEdgeType} for idx in range(stem_count)
    }
    for edge in edges:
        if hasattr(edge, "src"):
            src, dst, edge_type = int(edge.src), int(edge.dst), int(edge.type)
        else:
            src, dst, edge_type = edge
        if src not in adj or dst not in adj:
            raise ValueError(f"Invalid stem edge endpoints ({src}, {dst}) for {stem_count} stems")
        if edge_type not in adj[src]:
            raise ValueError(f"Unknown stem edge type {edge_type}")
        adj[src][edge_type].add(dst)
    return adj


def _stem_adjacency_score_matrix(
    pred_adj: dict[int, dict[int, set[int]]],
    tgt_adj: dict[int, dict[int, set[int]]],
    base_score: Tensor,
    *,
    device: torch.device,
) -> Tensor:
    pred_count, tgt_count = base_score.shape
    if pred_count == 0 or tgt_count == 0:
        return torch.empty((pred_count, tgt_count), device=device, dtype=torch.float32)
    edge_types = [int(edge_type) for edge_type in StemEdgeType]
    if not edge_types:
        return torch.zeros((pred_count, tgt_count), device=device, dtype=torch.float32)
    valid_pairs = base_score >= 0
    if not bool(valid_pairs.any().item()):
        return torch.zeros((pred_count, tgt_count), device=device, dtype=torch.float32)

    scores = base_score
    if scores.device != device:
        scores = scores.to(device=device)
    if scores.dtype != torch.float32:
        scores = scores.to(dtype=torch.float32)
    score_mat = torch.zeros((pred_count, tgt_count), dtype=torch.float32, device=device)
    neg_inf = torch.tensor(float("-inf"), device=device, dtype=torch.float32)
    one = torch.tensor(1.0, device=device, dtype=torch.float32)

    for edge_type in edge_types:
        pred_neighbors = [sorted(pred_adj.get(i, {}).get(edge_type, set())) for i in range(pred_count)]
        tgt_neighbors = [sorted(tgt_adj.get(j, {}).get(edge_type, set())) for j in range(tgt_count)]
        pred_lengths, pred_padded = pack_neighbors(pred_neighbors, device)
        tgt_lengths, tgt_padded = pack_neighbors(tgt_neighbors, device)
        pred_len = pred_lengths[:, None]
        tgt_len = tgt_lengths[None, :]
        typed = torch.zeros((pred_count, tgt_count), dtype=torch.float32, device=device)
        typed[(pred_len == 0) & (tgt_len == 0)] = 1.0

        mask_p1 = (pred_len == 1) & (tgt_len >= 1)
        if mask_p1.any():
            pair_idx = torch.nonzero(mask_p1, as_tuple=False)
            pi = pair_idx[:, 0]
            tj = pair_idx[:, 1]
            pred_ids = pred_padded[pi, 0]
            tgt_ids = tgt_padded[tj]
            valid = tgt_ids >= 0
            gather_tgt = torch.where(valid, tgt_ids, torch.zeros_like(tgt_ids))
            vals = scores[pred_ids[:, None], gather_tgt]
            vals = vals.masked_fill(~valid, neg_inf)
            max_val = vals.max(dim=1).values
            denom = tgt_lengths[tj].to(dtype=torch.float32)
            typed[pi, tj] = torch.where(max_val >= 0, torch.minimum(max_val / denom, one), typed[pi, tj])

        mask_t1 = (pred_len > 1) & (tgt_len == 1)
        if mask_t1.any():
            pair_idx = torch.nonzero(mask_t1, as_tuple=False)
            pi = pair_idx[:, 0]
            tj = pair_idx[:, 1]
            pred_ids = pred_padded[pi]
            valid = pred_ids >= 0
            gather_pred = torch.where(valid, pred_ids, torch.zeros_like(pred_ids))
            vals = scores[gather_pred, tgt_padded[tj, 0][:, None]]
            vals = vals.masked_fill(~valid, neg_inf)
            max_val = vals.max(dim=1).values
            denom = pred_lengths[pi].to(dtype=torch.float32)
            typed[pi, tj] = torch.where(max_val >= 0, torch.minimum(max_val / denom, one), typed[pi, tj])

        mask_general = (pred_len > 1) & (tgt_len > 1)
        for i, j in torch.nonzero(mask_general).tolist():
            typed[i, j] = neighbor_match_score(scores, pred_padded[i], tgt_padded[j])

        score_mat += typed

    score_mat = score_mat / float(len(edge_types))
    if valid_pairs.device != device:
        valid_pairs = valid_pairs.to(device=device)
    score_mat = torch.where(valid_pairs, score_mat, torch.zeros_like(score_mat))
    return score_mat


def stem_score_matrix(
    pred_lengths: Tensor,
    pred_pair_ids: Tensor,
    pred_pair_stem: Tensor,
    tgt_lengths: Tensor,
    tgt_pair_ids: Tensor,
    tgt_pair_stem: Tensor,
    pred_adj: dict[int, dict[int, set[int]]],
    tgt_adj: dict[int, dict[int, set[int]]],
    *,
    device: torch.device,
) -> Tensor:
    base_score, inter_mat = pair_overlap_score_matrix(
        pred_lengths,
        pred_pair_ids,
        pred_pair_stem,
        tgt_lengths,
        tgt_pair_ids,
        tgt_pair_stem,
        device=device,
    )
    if base_score.numel() == 0:
        return base_score
    adj_score = _stem_adjacency_score_matrix(pred_adj, tgt_adj, base_score, device=device)
    score_mat = torch.full_like(base_score, -1.0, dtype=torch.float32)
    valid = base_score >= 0
    if valid.any():
        score_mat[valid] = (base_score[valid] + adj_score[valid]) / 2.0
        score_mat[valid] += inter_mat[valid] * MATCH_TIEBREAK_OVERLAP
        tgt_size_mat = tgt_lengths.unsqueeze(0).to(dtype=torch.float32).expand_as(score_mat)
        score_mat[valid] += tgt_size_mat[valid] * MATCH_TIEBREAK_SIZE
    return score_mat


def subset_stem_data(
    lengths: Tensor, pair_ids: Tensor, pair_stem: Tensor, mask: Tensor
) -> Tuple[Tensor, Tensor, Tensor]:
    if lengths.numel() == 0:
        empty = lengths.new_empty((0,), dtype=torch.long)
        return empty, empty, empty
    idx = torch.nonzero(mask, as_tuple=False).view(-1)
    if mask.numel() == 0 or idx.numel() == 0:
        empty = lengths.new_empty((0,), dtype=torch.long)
        return empty, empty, empty
    new_lengths = lengths[mask]
    remap = lengths.new_full((lengths.shape[0],), -1, dtype=torch.long)
    remap[idx] = torch.arange(idx.numel(), device=lengths.device)
    mapped = remap[pair_stem]
    pair_mask = mapped >= 0
    return new_lengths, pair_ids[pair_mask], mapped[pair_mask]


def _stem_arrays_crossing(
    context: RnaSecondaryStructureContext,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    pred_mask = torch.isin(context.pred_stem_ids, context.pred_crossing_stem_ids)
    tgt_mask = torch.isin(context.target_stem_ids, context.target_crossing_stem_ids)

    pred_lengths, pred_pair_ids, pred_pair_stem = subset_stem_data(
        context.pred_stem_lengths,
        context.pred_stem_pair_ids,
        context.pred_stem_pair_stem,
        pred_mask,
    )
    tgt_lengths, tgt_pair_ids, tgt_pair_stem = subset_stem_data(
        context.target_stem_lengths,
        context.target_stem_pair_ids,
        context.target_stem_pair_stem,
        tgt_mask,
    )
    return pred_lengths, pred_pair_ids, pred_pair_stem, tgt_lengths, tgt_pair_ids, tgt_pair_stem


def stem_match_indices(
    pred_lengths: Tensor,
    pred_pair_ids: Tensor,
    pred_pair_stem: Tensor,
    tgt_lengths: Tensor,
    tgt_pair_ids: Tensor,
    tgt_pair_stem: Tensor,
    *,
    weight_by_length: bool = True,
) -> Tuple[Tensor, Tensor, Tensor]:
    if pred_lengths.numel() == 0 or tgt_lengths.numel() == 0:
        empty_idx = pred_lengths.new_empty((0,), dtype=torch.long)
        empty_inter = pred_lengths.new_empty((0,), dtype=torch.float32)
        return empty_idx, empty_idx, empty_inter
    if pred_pair_ids.numel() == 0 or tgt_pair_ids.numel() == 0:
        empty_idx = pred_lengths.new_empty((0,), dtype=torch.long)
        empty_inter = pred_lengths.new_empty((0,), dtype=torch.float32)
        return empty_idx, empty_idx, empty_inter

    all_ids = torch.cat([pred_pair_ids, tgt_pair_ids], dim=0)
    uniq_ids, counts = torch.unique(all_ids, return_counts=True)
    common_ids = uniq_ids[counts > 1]
    if common_ids.numel() == 0:
        empty_idx = pred_lengths.new_empty((0,), dtype=torch.long)
        empty_inter = pred_lengths.new_empty((0,), dtype=torch.float32)
        return empty_idx, empty_idx, empty_inter

    pred_mask = torch.isin(pred_pair_ids, common_ids)
    tgt_mask = torch.isin(tgt_pair_ids, common_ids)
    pred_ids = pred_pair_ids[pred_mask]
    pred_stems = pred_pair_stem[pred_mask]
    tgt_ids = tgt_pair_ids[tgt_mask]
    tgt_stems = tgt_pair_stem[tgt_mask]
    if pred_ids.numel() == 0 or tgt_ids.numel() == 0:
        empty_idx = pred_lengths.new_empty((0,), dtype=torch.long)
        empty_inter = pred_lengths.new_empty((0,), dtype=torch.float32)
        return empty_idx, empty_idx, empty_inter

    order_pred = torch.argsort(pred_ids)
    order_tgt = torch.argsort(tgt_ids)
    pred_ids = pred_ids[order_pred]
    pred_stems = pred_stems[order_pred]
    tgt_ids = tgt_ids[order_tgt]
    tgt_stems = tgt_stems[order_tgt]

    pred_count = int(pred_lengths.shape[0])
    tgt_count = int(tgt_lengths.shape[0])
    flat = tgt_stems * pred_count + pred_stems
    uniq_flat, inter_counts = torch.unique(flat, return_counts=True)
    gi = uniq_flat // pred_count
    pj = uniq_flat % pred_count
    inter = inter_counts.to(dtype=torch.float32)
    pred_len = pred_lengths[pj].to(dtype=torch.float32)
    tgt_len = tgt_lengths[gi].to(dtype=torch.float32)
    denom = pred_len + tgt_len - inter
    coef = torch.where(denom > 0, inter / denom, torch.zeros_like(inter))
    base_score = inter if weight_by_length else torch.ones_like(inter, dtype=torch.float32)
    score_mat = pred_lengths.new_full((pred_count, tgt_count), fill_value=-1.0, dtype=torch.float32)
    tgt_len_f = tgt_lengths[gi].to(dtype=torch.float32)
    score_mat[pj, gi] = base_score + (coef * MATCH_TIEBREAK_OVERLAP) + (tgt_len_f * MATCH_TIEBREAK_SIZE)
    inter_mat = pred_lengths.new_zeros((pred_count, tgt_count), dtype=torch.float32)
    inter_mat[pj, gi] = inter

    matched_pred, matched_tgt = bipartite_match(score_mat)
    if matched_pred.numel() == 0:
        empty_idx = pred_lengths.new_empty((0,), dtype=torch.long)
        empty_inter = pred_lengths.new_empty((0,), dtype=torch.float32)
        return empty_idx, empty_idx, empty_inter
    matched_inter = inter_mat[matched_pred, matched_tgt]
    return matched_pred, matched_tgt, matched_inter


def stem_confusion_from_arrays(
    pred_lengths: Tensor,
    pred_pair_ids: Tensor,
    pred_pair_stem: Tensor,
    tgt_lengths: Tensor,
    tgt_pair_ids: Tensor,
    tgt_pair_stem: Tensor,
) -> Tensor:
    device = pred_lengths.device

    if pred_lengths.numel() == 0 and tgt_lengths.numel() == 0:
        return torch.zeros((2, 2), dtype=torch.float32, device=device)

    pred_total = pred_lengths.sum().to(dtype=torch.float32)
    tgt_total = tgt_lengths.sum().to(dtype=torch.float32)
    if pred_lengths.numel() == 0:
        zero = tgt_total.new_zeros(())
        return make_confusion_matrix(zero, zero, tgt_total)
    if tgt_lengths.numel() == 0:
        zero = pred_total.new_zeros(())
        return make_confusion_matrix(zero, pred_total, zero)
    _, _, matched_inter = stem_match_indices(
        pred_lengths,
        pred_pair_ids,
        pred_pair_stem,
        tgt_lengths,
        tgt_pair_ids,
        tgt_pair_stem,
    )
    tp_len = matched_inter.sum().to(dtype=torch.float32)
    fn_len = tgt_total - tp_len
    fp_len = pred_total - tp_len
    return make_confusion_matrix(tp_len, fp_len, fn_len)


def stem_pairs_confusion(context: RnaSecondaryStructureContext) -> Tensor:
    return context.stem_confusion


def stem_confusion(context: RnaSecondaryStructureContext) -> Tensor:
    pred_total, target_total, _, _, mapping = context._stem_assignment
    tp = torch.tensor(len(mapping), device=context.device, dtype=torch.get_default_dtype())
    return make_confusion_matrix(tp, pred_total - tp, target_total - tp)


def stem_f1(context: RnaSecondaryStructureContext) -> Tensor:
    cm = stem_confusion(context)
    return f1_from_confusion(cm, context.device)


def stem_precision(context: RnaSecondaryStructureContext) -> Tensor:
    cm = stem_confusion(context)
    return precision_from_confusion(cm, context.device)


def stem_recall(context: RnaSecondaryStructureContext) -> Tensor:
    cm = stem_confusion(context)
    return recall_from_confusion(cm, context.device)


def stem_pairs_f1(context: RnaSecondaryStructureContext) -> Tensor:
    cm = stem_pairs_confusion(context)
    return f1_from_confusion(cm, context.device)


def stem_pairs_precision(context: RnaSecondaryStructureContext) -> Tensor:
    cm = stem_pairs_confusion(context)
    return precision_from_confusion(cm, context.device)


def stem_pairs_recall(context: RnaSecondaryStructureContext) -> Tensor:
    cm = stem_pairs_confusion(context)
    return recall_from_confusion(cm, context.device)


def stem_precision_recall_curve(context: RnaSecondaryStructureContext) -> Tuple[Tensor, Tensor, Tensor]:
    return stem_candidate_curve(context)


def stem_candidate_curve(
    context: RnaSecondaryStructureContext, *, crossing: bool = False
) -> Tuple[Tensor, Tensor, Tensor]:
    scores, _, _, lengths, pair_ids, pair_stem = stem_candidate_segments(context.pred)
    if scores.numel() == 0:
        return binary_precision_recall_curve(scores, lengths.new_empty(0))
    labels = stem_labels_from_gt(
        lengths,
        context.target_stem_lengths,
        cand_pair_ids=pair_ids,
        cand_pair_stem=pair_stem,
        gt_pair_ids=context.target_stem_pair_ids,
        gt_pair_stem=context.target_stem_pair_stem,
        gt_mask=torch.isin(context.target_stem_ids, context.target_crossing_stem_ids) if crossing else None,
    )
    return binary_precision_recall_curve(scores, labels)


def stem_candidate_segments(scores: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    if scores.is_floating_point():
        pairs = _torch_contact_map_to_pairs_float(scores, scores > 0, unsafe=True, matching="greedy")
    else:
        pairs = contact_map_to_pairs(scores, unsafe=True)
    base = int(scores.shape[0]) + 1
    start_i, start_j, lengths, pair_ids, stem_ids = stem_segment_data(pairs, base)
    keep = lengths >= _STEM_PR_MIN_LEN
    lengths, pair_ids, stem_ids = subset_stem_data(lengths, pair_ids, stem_ids, keep)
    pair_scores = ranking_scores(scores[pair_ids // base, pair_ids % base])
    cand_scores = pair_scores.new_zeros(lengths.shape)
    cand_scores.scatter_reduce_(0, stem_ids, pair_scores, reduce="amin", include_self=False)

    return cand_scores, start_i[keep], start_j[keep], lengths, pair_ids, stem_ids


def stem_labels_from_gt(
    cand_lengths: Tensor,
    gt_lengths: Tensor,
    *,
    cand_pair_ids: Tensor,
    cand_pair_stem: Tensor,
    gt_pair_ids: Tensor,
    gt_pair_stem: Tensor,
    gt_mask: Optional[Tensor] = None,
) -> Tensor:
    if cand_lengths.numel() == 0:
        return cand_lengths.new_empty((0,), dtype=torch.int64)
    if gt_lengths.numel() == 0:
        return cand_lengths.new_zeros((cand_lengths.shape[0],), dtype=torch.int64)

    if gt_mask is not None:
        gt_lengths, gt_pair_ids, gt_pair_stem = subset_stem_data(gt_lengths, gt_pair_ids, gt_pair_stem, gt_mask)
        if gt_lengths.numel() == 0:
            return cand_lengths.new_zeros((cand_lengths.shape[0],), dtype=torch.int64)

    matched_pred, _, _ = stem_match_indices(
        cand_lengths,
        cand_pair_ids,
        cand_pair_stem,
        gt_lengths,
        gt_pair_ids,
        gt_pair_stem,
    )
    labels = cand_lengths.new_zeros((cand_lengths.shape[0],), dtype=torch.int64)
    if matched_pred.numel():
        labels[matched_pred] = 1
    return labels
