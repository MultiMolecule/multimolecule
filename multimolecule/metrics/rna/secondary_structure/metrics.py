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
from collections.abc import Sequence
from typing import List

import torch
from danling import NestedTensor
from danling.metrics import AverageMeters
from torch import Tensor

from ....utils.rna.secondary_structure import LoopSegmentType, LoopType
from .common import (
    f1_from_confusion,
    pair_error_rate,
    pair_exact_match,
    precision_from_confusion,
    recall_from_confusion,
)
from .context import RnaSecondaryStructureContext
from .functional import binary_auprc, binary_auroc, binary_prf_mcc
from .graph import loop_helix_graph_ged
from .noncanonical import noncanonical_pairs_confusion
from .pair import _pair_scores_and_labels
from .pseudoknot import crossing_pairs_confusion
from .stems import stem_confusion


class RnaSecondaryStructureMetrics(AverageMeters):

    threshold: float

    def __init__(self, *, threshold: float = 0.5) -> None:
        super().__init__()
        # Avoid chanfig meter coercion for plain attributes.
        self.setattr("threshold", float(threshold))

    def update(
        self,
        preds: Tensor | NestedTensor | Sequence[Tensor],
        targets: Tensor | NestedTensor | Sequence[Tensor],
        *,
        sequences: str | Sequence[str] | None = None,
        threshold: float | None = None,
    ) -> None:
        if sequences is None:
            raise ValueError("sequences are required for RNA secondary structure metrics")
        pred_list = _as_tensor_list(preds, name="preds")
        target_list = _as_tensor_list(targets, name="targets")
        if len(pred_list) != len(target_list):
            raise ValueError("preds and targets must have the same batch size")
        seq_list = _as_sequence_list(sequences, expected=len(pred_list))
        if threshold is None:
            threshold = self.threshold
        # Commit only complete batches, even if a later sample fails validation.
        updates: list[tuple[str, float]] = []

        def _update_meter(name: str, value: Tensor | float) -> None:
            if isinstance(value, Tensor):
                scalar = float(value.detach().item())
            else:
                scalar = float(value)
            if not math.isfinite(scalar):
                return
            updates.append((name, scalar))

        def _update_confusion_family(prefix: str, confusion: Tensor, *, device: torch.device) -> None:
            _update_meter(f"{prefix}_precision", precision_from_confusion(confusion, device))
            _update_meter(f"{prefix}_recall", recall_from_confusion(confusion, device))
            _update_meter(f"{prefix}_f1", f1_from_confusion(confusion, device))

        def _update_binary_family(prefix: str, pred_labels: Tensor, target_labels: Tensor) -> None:
            precision, recall, f1, mcc = binary_prf_mcc(pred_labels, target_labels)
            _update_meter(f"{prefix}_precision", precision)
            _update_meter(f"{prefix}_recall", recall)
            _update_meter(f"{prefix}_f1", f1)
            _update_meter(f"{prefix}_mcc", mcc)

        def _update_overlap_family(prefix: str, precision: Tensor, recall: Tensor, f1: Tensor) -> None:
            _update_meter(f"{prefix}_precision", precision)
            _update_meter(f"{prefix}_recall", recall)
            _update_meter(f"{prefix}_f1", f1)

        for pred_map, target_map, sequence in zip(pred_list, target_list, seq_list):
            context = RnaSecondaryStructureContext(pred_map, target_map, sequence, threshold=threshold)
            pred_scores, pred_labels, target_labels = _pair_scores_and_labels(context)
            _update_binary_family("binary", pred_labels, target_labels)
            _update_meter("binary_auroc", binary_auroc(pred_scores, target_labels))
            _update_meter("binary_auprc", binary_auprc(pred_scores, target_labels))
            pred_pairs = context.pred_pairs
            target_pairs = context.target_pairs
            _update_meter("pair_exact_match", pair_exact_match(pred_pairs, target_pairs, context.device))
            _update_meter("pair_error_rate", pair_error_rate(pred_pairs, target_pairs, context.device))
            paired_preds, paired_targets = context.paired_labels
            _update_binary_family("paired_nucleotides", paired_preds, paired_targets)

            loop_families = (
                ("hairpin", LoopType.HAIRPIN, LoopSegmentType.HAIRPIN),
                ("bulge", LoopType.BULGE, LoopSegmentType.BULGE),
                ("internal", LoopType.INTERNAL, LoopSegmentType.INTERNAL),
                ("multiloop", LoopType.MULTILOOP, LoopSegmentType.BRANCH),
                ("external", LoopType.EXTERNAL, LoopSegmentType.EXTERNAL),
            )
            for loop_prefix, loop_type, segment_type in loop_families:
                _update_overlap_family(f"{loop_prefix}_loops", *context.loop_overlap_scores(loop_type))
                nt_preds, nt_targets = context.loop_nt_labels(loop_type)
                _update_binary_family(f"{loop_prefix}_nucleotides", nt_preds, nt_targets)
                _update_overlap_family(f"{loop_prefix}_segments", *context.segment_overlap_scores(segment_type))

            _update_overlap_family("end_segments", *context.segment_overlap_scores(LoopSegmentType.END))

            _update_confusion_family("loop_helix_edges", context.loop_helix_edges_confusion, device=context.device)
            _update_meter("loop_helix_graph_ged", loop_helix_graph_ged(context))
            _update_confusion_family("topology", context.topology_confusion, device=context.device)
            _update_meter("topology_ged", context.topology_ged)

            stem_topology_confusion = stem_confusion(context)
            _update_confusion_family("stem", stem_topology_confusion, device=context.device)
            _update_confusion_family("stem_pairs", context.stem_confusion, device=context.device)
            _update_confusion_family("crossing_stem", context.crossing_stem_confusion, device=context.device)
            _update_confusion_family("noncanonical_pairs", noncanonical_pairs_confusion(context), device=context.device)
            _update_confusion_family("crossing_pairs", crossing_pairs_confusion(context), device=context.device)

            crossing_preds, crossing_targets = context.crossing_nt_labels
            _update_binary_family("crossing_nucleotides", crossing_preds, crossing_targets)
            _update_confusion_family("crossing_events", context.crossing_events_confusion, device=context.device)

        for name, scalar in updates:
            self[name].update(scalar, n=1)


def _as_tensor_list(values: Tensor | NestedTensor | Sequence[Tensor], *, name: str) -> List[Tensor]:
    if isinstance(values, (Tensor, NestedTensor)):
        if values.ndim == 2:
            return [values]
        if values.ndim == 3:
            return list(values)
        if values.ndim != 4 or values.shape[-1] != 1:
            raise ValueError(f"{name} must be a 2D, 3D, or (B, L, L, 1) tensor")
    elif isinstance(values, Sequence):
        values = [item if isinstance(item, Tensor) else torch.as_tensor(item) for item in values]
    else:
        raise TypeError(f"{name} must be a Tensor, NestedTensor, or sequence of tensors")
    return [item.squeeze(-1) if item.ndim == 3 else item for item in values]


def _as_sequence_list(sequences: str | Sequence[str], *, expected: int) -> List[str]:
    if isinstance(sequences, str):
        seq_list = [sequences]
    elif isinstance(sequences, Sequence):
        seq_list = [str(seq) for seq in sequences]
    else:
        raise TypeError("sequences must be a string or sequence of strings")
    if len(seq_list) != expected:
        raise ValueError("number of sequences must match batch size")
    return seq_list
