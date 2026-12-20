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

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor

from .common import f1_from_confusion, precision_from_confusion, recall_from_confusion

if TYPE_CHECKING:
    from .context import RnaSecondaryStructureContext


def _count_typed_edge_matches(
    pred_edges: set[tuple[int, int, int]], target_edges: set[tuple[int, int, int]], mapping: dict[int, int]
) -> int:
    return sum(
        (mapping[src], mapping[dst], edge_type) in target_edges
        for src, dst, edge_type in pred_edges
        if src in mapping and dst in mapping
    )


def topology_f1(context: RnaSecondaryStructureContext) -> Tensor:
    cm = context.topology_confusion
    return f1_from_confusion(cm, context.device)


def topology_precision(context: RnaSecondaryStructureContext) -> Tensor:
    cm = context.topology_confusion
    return precision_from_confusion(cm, context.device)


def topology_recall(context: RnaSecondaryStructureContext) -> Tensor:
    cm = context.topology_confusion
    return recall_from_confusion(cm, context.device)


def topology_ged(context: RnaSecondaryStructureContext) -> Tensor:
    return context.topology_ged
