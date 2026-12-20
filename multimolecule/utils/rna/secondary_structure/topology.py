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

from bisect import bisect_right
from collections.abc import Sequence
from functools import cached_property
from itertools import chain
from typing import Dict, Generic, Iterator, List, Set, Tuple, TypeVar, overload

import numpy as np
import torch
from torch import Tensor

from multimolecule.graph import DirectedGraph, UndirectedGraph

from .noncanonical import noncanonical_pairs as noncanonical_pairs
from .notations import dot_bracket_to_pairs
from .pairs import (
    Pair,
    PairMap,
    Pairs,
    Segment,
    ensure_pairs_list,
    normalize_pairs,
    pairs_to_helix_segment_arrays,
)
from .pseudoknot import (
    crossing_arcs,
    crossing_events,
    crossing_nucleotides,
    crossing_pairs,
    pseudoknot_tiers,
    split_pseudoknot_pairs,
)
from .types import (
    Edge,
    EdgeType,
    EndSide,
    HelixSegment,
    Loop,
    LoopContext,
    LoopRole,
    LoopSegment,
    LoopSegmentContext,
    LoopSegmentType,
    LoopSpan,
    LoopType,
    LoopView,
    PseudoknotType,
    StemEdge,
    StemEdgeType,
    StemSegment,
    StructureView,
)

_PAIRS_TYPE_ERROR = "pairs must be a torch.Tensor or sequence of (i, j) pairs"

SegmentT = TypeVar("SegmentT", StemSegment, HelixSegment)


def compute_loop_spans(
    open_to_close: Tensor | Sequence[int], length: int
) -> Tuple[List[int], List[List[int]], List[Tuple[int, int, LoopSegmentType, EndSide | None]]]:
    """
    Build loop intervals and opener/child relationships from an open-to-close map.

    This centralizes span construction so LoopSegments and bpRNA consumers
    share the same traversal.
    """
    if isinstance(open_to_close, Tensor):
        open_to_close_list = open_to_close.cpu().tolist()
    else:
        open_to_close_list = list(open_to_close)

    roots, children = LoopSegments._build_tree(open_to_close_list, length)
    intervals = LoopSegments._build_intervals(open_to_close_list, roots, children, length)
    return roots, children, intervals


class RnaSecondaryStructureTopology(UndirectedGraph):
    def __init__(
        self,
        sequence: str,
        secondary_structure: str | Tensor,
        device: torch.device | None = None,
        **kwargs,
    ):

        length = len(sequence)
        if isinstance(secondary_structure, torch.Tensor):
            pairs = secondary_structure
            if device is None:
                device = pairs.device
            elif pairs.device != device:
                pairs = pairs.to(device)
        elif isinstance(secondary_structure, str):
            if len(sequence) != len(secondary_structure):
                raise ValueError("sequence and secondary_structure must have the same length")
            pairs = torch.as_tensor(dot_bracket_to_pairs(secondary_structure), device=device)
            if device is None:
                device = pairs.device
        else:
            raise TypeError("secondary_structure must be a str or torch.Tensor")
        pairs = normalize_pairs(pairs)
        if device is None:
            device = pairs.device
        nested_pairs, pseudoknot_pairs = split_pseudoknot_pairs(pairs)

        if length > 1:
            backbone_idx = torch.arange(length - 1, dtype=torch.long, device=device)
            backbone_edges = torch.stack((backbone_idx, backbone_idx + 1), dim=1)
        else:
            backbone_edges = torch.empty((0, 2), dtype=torch.long, device=device)

        edge_index_parts: List[Tensor] = []
        edge_type_parts: List[Tensor] = []
        if len(backbone_edges):
            edge_index_parts.append(backbone_edges)
            edge_type_parts.append(
                torch.full((len(backbone_edges), 1), EdgeType.BACKBONE.value, dtype=torch.long, device=device)
            )
        if len(nested_pairs):
            edge_index_parts.append(nested_pairs)
            edge_type_parts.append(
                torch.full(
                    (len(nested_pairs), 1), EdgeType.NESTED_PAIRS.value, dtype=torch.long, device=nested_pairs.device
                )
            )
        if len(pseudoknot_pairs):
            edge_index_parts.append(pseudoknot_pairs)
            edge_type_parts.append(
                torch.full(
                    (len(pseudoknot_pairs), 1),
                    EdgeType.PSEUDOKNOT_PAIR.value,
                    dtype=torch.long,
                    device=pseudoknot_pairs.device,
                )
            )

        if edge_index_parts:
            edge_index = torch.cat(edge_index_parts, dim=0)
            edge_types = torch.cat(edge_type_parts, dim=0)
        else:
            edge_index = torch.empty((0, 2), dtype=torch.long, device=device)
            edge_types = torch.empty((0, 1), dtype=torch.long, device=device)

        self.sequence = sequence
        self.secondary_structure = secondary_structure
        self._all_pairs = pairs
        self._nested_pairs = nested_pairs
        self._pseudoknot_pairs = pseudoknot_pairs
        kwargs.setdefault("nodes", torch.arange(length, dtype=torch.long, device=device))
        super().__init__(edge_index=edge_index, edge_features={"type": edge_types}, device=device, **kwargs)

    @property
    def all_pairs(self) -> Tensor:
        return self._all_pairs

    @property
    def nested_pairs(self) -> Tensor:
        return self._nested_pairs

    @property
    def pseudoknot_pairs(self) -> Tensor:
        return self._pseudoknot_pairs

    def pairs(self, view: StructureView | str | None = None) -> Tensor:
        view = StructureView.parse(view)
        if view == StructureView.ALL:
            return self._all_pairs
        if view == StructureView.NESTED:
            return self._nested_pairs
        if view == StructureView.PSEUDOKNOT:
            return self._pseudoknot_pairs
        raise ValueError("view must be 'all', 'nested', or 'pseudoknot'")

    @cached_property
    def crossing_events(self) -> Tensor:
        return crossing_events(self._all_pairs)

    @cached_property
    def crossing_arcs(self) -> Tensor:
        return crossing_arcs(self._all_pairs)

    @cached_property
    def crossing_pairs(self) -> Tensor:
        return crossing_pairs(self._all_pairs)

    @cached_property
    def crossing_nucleotides(self) -> Tensor:
        return crossing_nucleotides(self._all_pairs)

    @cached_property
    def tiers(self) -> List[Tier]:
        if len(self) == 0:
            return []
        pair_tiers = [self._nested_pairs, *pseudoknot_tiers(self._pseudoknot_pairs)]
        return [Tier(idx, pairs, len(self)) for idx, pairs in enumerate(pair_tiers)]

    @cached_property
    def nested_stem_segments(self) -> StemSegments:
        return StemSegments(self._nested_pairs, 0)

    @cached_property
    def all_stem_segments(self) -> StemSegments:
        return StemSegments(self._all_pairs, 0)

    @cached_property
    def nested_helix_segments(self) -> HelixSegments:
        return HelixSegments(self._nested_pairs, 0)

    @cached_property
    def all_helix_segments(self) -> HelixSegments:
        return HelixSegments(self._all_pairs, 0)

    @cached_property
    def nested_loop_segments(self) -> LoopSegments:
        return LoopSegments(self._nested_pairs, len(self), self._nested_pairs.device, 0)

    def loop_segment_contexts(
        self,
        level: int | None = None,
        *,
        view: StructureView | str | None = None,
    ) -> List[LoopSegmentContext]:
        if view is not None and level is not None:
            raise ValueError("view and level are mutually exclusive")
        if view is None:
            if level is None:
                return self.nested_loop_segments.contexts(self._pseudoknot_pairs)
            return self.tier_at(level).loop_segments.contexts(self._pseudoknot_pairs)
        view = StructureView.parse(view)
        if view == StructureView.NESTED:
            return self.nested_loop_segments.contexts(self._pseudoknot_pairs)
        raise ValueError("view must be 'nested' when requesting a single LoopSegments")

    def _tiers_for_view(self, view: StructureView | str | None) -> List[Tier]:
        view = StructureView.parse(view)
        if view == StructureView.ALL:
            return self.tiers
        if view == StructureView.NESTED:
            return self.tiers[:1]
        if view == StructureView.PSEUDOKNOT:
            return self.tiers[1:]
        raise ValueError("view must be 'all', 'nested', or 'pseudoknot'")

    def stems(self, view: StructureView | str | None = None) -> List[StemSegment]:
        tiers = self._tiers_for_view(view)
        return [segment for tier in tiers for segment in tier.stem_segments.segments]

    def helices(self, view: StructureView | str | None = None) -> List[HelixSegment]:
        tiers = self._tiers_for_view(view)
        return [segment for tier in tiers for segment in tier.helix_segments.segments]

    def loop_segments(self, view: StructureView | str | None = None) -> List[LoopSegment]:
        """Return flattened loop segments for the requested structure view."""
        tiers = self._tiers_for_view(view)
        return [segment for tier in tiers for segment in tier.loop_segments.segments]

    def stem_graph_components(
        self,
        view: StructureView | str | None = None,
    ) -> Tuple[List[StemSegment], List[Tuple[int, int, int]]]:
        """Return flattened stem segments and globally indexed stem edges."""
        tiers = self._tiers_for_view(view)
        segments: List[StemSegment] = []
        edges: List[Tuple[int, int, int]] = []
        offset = 0
        for tier in tiers:
            tier_segments = tier.stem_segments.segments
            segments.extend(tier_segments)
            for edge in tier.stem_segments.edges:
                edges.append((int(edge.src) + offset, int(edge.dst) + offset, int(edge.type)))
            offset += len(tier_segments)
        return segments, edges

    def helix_graph_components(
        self,
        view: StructureView | str | None = None,
    ) -> Tuple[List[HelixSegment], List[Tuple[int, int, int]]]:
        """Return flattened helix segments and globally indexed helix edges."""
        tiers = self._tiers_for_view(view)
        segments: List[HelixSegment] = []
        edges: List[Tuple[int, int, int]] = []
        offset = 0
        for tier in tiers:
            tier_segments = tier.helix_segments.segments
            segments.extend(tier_segments)
            for edge in tier.helix_segments.edges:
                edges.append((int(edge.src) + offset, int(edge.dst) + offset, int(edge.type)))
            offset += len(tier_segments)
        return segments, edges

    @cached_property
    def _partner_map_all(self) -> Tensor:
        return self._partner_map_from_pairs(self._all_pairs, len(self))

    @staticmethod
    def _partner_map_from_pairs(pairs: Tensor, length: int) -> Tensor:
        pair_map = pairs.new_full((length,), -1, dtype=torch.long)
        if pairs.numel() == 0:
            return pair_map
        left = torch.minimum(pairs[:, 0], pairs[:, 1]).to(torch.long)
        right = torch.maximum(pairs[:, 0], pairs[:, 1]).to(torch.long)
        pair_map[left] = right
        pair_map[right] = left
        return pair_map

    def partner_at(
        self,
        pos: int,
        level: int | None = None,
        *,
        view: StructureView | str | None = None,
    ) -> int | None:
        if pos >= len(self):
            raise IndexError("position is out of range")
        if view is not None and level is not None:
            raise ValueError("view and level are mutually exclusive")
        if view is not None:
            view = StructureView.parse(view)
            if view == StructureView.ALL:
                partner = int(self._partner_map_all[pos].item())
                return None if partner < 0 else partner
            pair_map = self._partner_map_from_pairs(self.pairs(view=view), len(self))
            partner = int(pair_map[pos].item())
            return None if partner < 0 else partner
        if level is None:
            partner = int(self._partner_map_all[pos].item())
            return None if partner < 0 else partner
        pair_map = self._partner_map_from_pairs(self.tier_at(level).pairs, len(self))
        partner = int(pair_map[pos].item())
        return None if partner < 0 else partner

    def paired_positions(self, view: StructureView | str | None = None) -> List[int]:
        return StemSegments._paired_positions_from_pairs(self.pairs(view=view))

    def unpaired_positions(self, view: StructureView | str | None = None) -> List[int]:
        view = StructureView.parse(view)
        if view == StructureView.ALL:
            pair_map = self._partner_map_all
        else:
            pair_map = self._partner_map_from_pairs(self.pairs(view=view), len(self))
        if pair_map.numel() == 0:
            return []
        return [idx for idx, partner in enumerate(pair_map.tolist()) if partner < 0]

    def noncanonical_pairs(
        self,
        view: StructureView | str | None = None,
        *,
        unsafe: bool = True,
    ) -> Tensor:
        pairs = self.pairs(view=view)
        return noncanonical_pairs(pairs, self.sequence, unsafe=unsafe)

    @cached_property
    def _stem_pair_map(self) -> Dict[Pair, StemSegment]:
        return StemSegments.pair_map_by_tiers(ensure_pairs_list(self._all_pairs))

    @cached_property
    def _helix_pair_map(self) -> Dict[Pair, HelixSegment]:
        mapping: Dict[Pair, HelixSegment] = {}
        for tier in self.tiers:
            mapping.update(tier.helix_segments.pair_map)
        return mapping

    def stem_at(
        self,
        pos: int,
        level: int | None = None,
        *,
        view: StructureView | str | None = None,
    ) -> StemSegment | None:
        if view is not None and level is not None:
            raise ValueError("view and level are mutually exclusive")
        if view is not None:
            view = StructureView.parse(view)
            partner = self.partner_at(pos, view=view)
            if partner is None:
                return None
            pair = (min(pos, partner), max(pos, partner))
            if view == StructureView.NESTED:
                return self.tier_at(0).stem_segments.pair_map.get(pair)
            if view == StructureView.PSEUDOKNOT:
                segment = self._stem_pair_map.get(pair)
                return segment if segment is not None and segment.tier > 0 else None
            return self._stem_pair_map.get(pair)
        partner = self.partner_at(pos, level=level)
        if partner is None:
            return None
        pair = (min(pos, partner), max(pos, partner))
        if level is None:
            return self._stem_pair_map.get(pair)
        return self.tier_at(level).stem_segments.pair_map.get(pair)

    def helix_at(
        self,
        pos: int,
        level: int | None = None,
        *,
        view: StructureView | str | None = None,
    ) -> HelixSegment | None:
        if view is not None and level is not None:
            raise ValueError("view and level are mutually exclusive")
        if view is not None:
            view = StructureView.parse(view)
            partner = self.partner_at(pos, view=view)
            if partner is None:
                return None
            pair = (min(pos, partner), max(pos, partner))
            if view == StructureView.NESTED:
                return self.tier_at(0).helix_segments.pair_map.get(pair)
            if view == StructureView.PSEUDOKNOT:
                segment = self._helix_pair_map.get(pair)
                return segment if segment is not None and segment.tier > 0 else None
            return self._helix_pair_map.get(pair)
        partner = self.partner_at(pos, level=level)
        if partner is None:
            return None
        pair = (min(pos, partner), max(pos, partner))
        if level is None:
            return self._helix_pair_map.get(pair)
        return self.tier_at(level).helix_segments.pair_map.get(pair)

    @staticmethod
    def _select_preferred_region(
        regions: Sequence[StemSegment | HelixSegment | LoopSegment],
        tier_preference: StructureView | str | None,
    ) -> StemSegment | HelixSegment | LoopSegment | None:
        if not regions:
            return None
        if tier_preference is None:
            return regions[0]
        preference = str(tier_preference).lower()
        if preference == "last":
            return regions[-1]
        if preference == "nested":
            return next((region for region in regions if region.tier == 0), None)
        if preference == "pseudoknot":
            return next((region for region in regions if region.tier > 0), None)
        return regions[0]

    def region_at(
        self,
        pos: int,
        *,
        view: StructureView | str | None = None,
        paired: str = "stem",
        tier_preference: StructureView | str | None = None,
        unpaired: str = "segment",
    ) -> StemSegment | HelixSegment | LoopSegment | Loop | None:
        if unpaired not in ("segment", "loop"):
            raise ValueError("unpaired must be 'segment' or 'loop'")
        if unpaired == "loop":
            if paired not in ("stem", "helix"):
                raise ValueError("paired must be 'stem' or 'helix'")
            selected_view = view
            if tier_preference is not None and selected_view is None:
                prefer_str = str(tier_preference).lower()
                if prefer_str == "nested":
                    selected_view = StructureView.NESTED
                elif prefer_str == "pseudoknot":
                    selected_view = StructureView.PSEUDOKNOT
            partner = self.partner_at(pos, view=selected_view)
            if partner is not None:
                if paired == "helix":
                    return self.helix_at(pos, view=selected_view)
                return self.stem_at(pos, view=selected_view)
            return self.loop_at(pos, view=selected_view)
        regions = self.regions_at(pos, view=view, paired=paired)
        if not regions:
            return None
        if tier_preference is None:
            for region in regions:
                if not isinstance(region, LoopSegment):
                    return region
            return regions[0]
        return self._select_preferred_region(regions, tier_preference)

    def regions_at(
        self,
        pos: int,
        *,
        view: StructureView | str | None = None,
        paired: str = "stem",
    ) -> List[StemSegment | HelixSegment | LoopSegment]:
        if pos >= len(self):
            raise IndexError("position is out of range")
        view = StructureView.parse(view)
        if paired not in ("stem", "helix"):
            raise ValueError("paired must be 'stem' or 'helix'")

        segments: List[StemSegment | HelixSegment | LoopSegment] = []
        for tier in self._tiers_for_view(view):
            pair_map = self._partner_map_from_pairs(tier.pairs, len(self))
            partner = int(pair_map[pos].item())
            segment: StemSegment | HelixSegment | LoopSegment | None = None
            if partner >= 0:
                pair = (min(pos, partner), max(pos, partner))
                if paired == "helix":
                    segment = tier.helix_segments.pair_map.get(pair)
                else:
                    segment = tier.stem_segments.pair_map.get(pair)
                if segment is not None:
                    segments.append(segment)
                continue
            segment = tier.loop_segments.segment_at(pos)
            if segment is not None:
                segments.append(segment)
        return segments

    def loop_at(
        self,
        pos: int,
        *,
        view: StructureView | str | None = None,
        mode: LoopView | str | None = None,
    ) -> Loop | None:
        if pos >= len(self):
            raise IndexError("position is out of range")
        return self.loops(view=view, mode=mode).loop_at(pos)

    def loop_segment_at(
        self,
        pos: int,
        *,
        view: StructureView | str | None = None,
        tier_preference: StructureView | str | None = None,
    ) -> LoopSegment | None:
        if pos >= len(self):
            raise IndexError("position is out of range")
        view = StructureView.parse(view)
        segments: List[LoopSegment] = []
        for tier in self._tiers_for_view(view):
            segment = tier.loop_segments.segment_at(pos)
            if segment is not None:
                segments.append(segment)
        selected = self._select_preferred_region(segments, tier_preference)
        return selected if isinstance(selected, LoopSegment) else None

    def loop_contexts(self) -> List[LoopContext]:
        """
        Return nested-loop contexts annotated with pseudoknot pairs.

        Loops are defined on nested pairs only; pseudoknot pairs are reported
        as inside or crossing each loop's spans.
        """
        loops = self.nested_loops
        pk_pairs = self._pseudoknot_pairs
        if not loops:
            return []
        if pk_pairs.numel() == 0:
            return [LoopContext(loop, pk_pairs, pk_pairs) for loop in loops]

        left = pk_pairs[:, 0].view(1, -1)
        right = pk_pairs[:, 1].view(1, -1)
        out: List[LoopContext] = []
        for loop in loops:
            if not loop.spans:
                empty = pk_pairs.new_empty((0, 2))
                out.append(LoopContext(loop, empty, empty))
                continue
            starts = torch.tensor(
                [span.start for span in loop.spans],
                device=pk_pairs.device,
                dtype=pk_pairs.dtype,
            ).view(-1, 1)
            stops = torch.tensor(
                [span.stop for span in loop.spans],
                device=pk_pairs.device,
                dtype=pk_pairs.dtype,
            ).view(-1, 1)
            in_left = (left >= starts) & (left <= stops)
            in_right = (right >= starts) & (right <= stops)
            left_mask = in_left.any(dim=0)
            right_mask = in_right.any(dim=0)
            inside_mask = left_mask & right_mask
            crossing_mask = left_mask ^ right_mask
            out.append(LoopContext(loop, pk_pairs[inside_mask], pk_pairs[crossing_mask]))
        return out

    def _resolve_loop_inputs(
        self,
        *,
        view: StructureView | str | None,
        mode: LoopView | str | None,
        pairs: Tensor | np.ndarray | Pairs | None,
    ) -> Tuple[Tensor | np.ndarray | Pairs, StructureView, Loops]:
        mode = LoopView.Topological if mode is None else LoopView.parse(mode)
        if pairs is not None:
            if view is not None:
                raise ValueError("view and pairs are mutually exclusive")
            pairs = normalize_pairs(pairs)
        else:
            if mode == LoopView.Nested:
                if view is not None and view != StructureView.NESTED:
                    raise ValueError("mode 'nested' requires view='nested'")
                view = StructureView.NESTED
            pairs = self.pairs(view=view)
        factory = Loops.taxonomy_from_pairs if mode == LoopView.Taxonomy else Loops.from_pairs
        return pairs, StructureView.parse(view), factory(pairs, len(self))

    def tier_at(self, level: int) -> Tier:
        if level < 0 or level >= len(self.tiers):
            raise IndexError("level is out of range")
        return self.tiers[level]

    @cached_property
    def nested_loops(self) -> Loops:
        return Loops.from_pairs(self._nested_pairs, len(self))

    @cached_property
    def all_loops(self) -> Loops:
        return Loops.from_pairs(self._all_pairs, len(self))

    @cached_property
    def taxonomy_loops(self) -> Loops:
        helix_segments = self.helices(view=StructureView.ALL)
        pair_to_helix = HelixSegments._pair_map_for_segments(helix_segments)
        pairs_list = ensure_pairs_list(self._all_pairs)
        crossing = crossing_pairs(pairs_list)
        flat_helix_segments = self.all_helix_segments
        return Loops.taxonomy_from_pairs(
            pairs_list,
            len(self),
            pair_to_helix=pair_to_helix,
            crossing=crossing,
            helix_segments=flat_helix_segments.segments,
            helix_edges=flat_helix_segments.edges,
            nested_pairs=self._nested_pairs,
            pseudoknot_pairs=self._pseudoknot_pairs,
        )

    def loops(
        self,
        view: StructureView | str | None = None,
        *,
        pairs: Tensor | np.ndarray | Pairs | None = None,
        mode: LoopView | str | None = None,
    ) -> Loops:
        """Group unpaired spans along the boundaries of the selected base pairs.

        The default follows the backbone across each pair. Use ``mode="nested"`` to omit
        pseudoknot pairs or ``mode="taxonomy"`` to distinguish pseudoknot loop roles.
        """
        _, _, loops = self._resolve_loop_inputs(view=view, mode=mode, pairs=pairs)
        return loops

    def loop_helix_graph(
        self,
        pairs: Tensor | np.ndarray | Pairs | None = None,
        *,
        view: StructureView | str | None = None,
        mode: LoopView | str | None = None,
        level: int | None = None,
    ) -> LoopHelixGraph:
        pairs, _, loops = self._resolve_loop_inputs(view=view, mode=mode, pairs=pairs)
        device = pairs.device if isinstance(pairs, Tensor) else self._all_pairs.device
        level_indices = None if level is None else (level,)
        helices = HelixSegments.segments_by_tier(pairs, tiers=level_indices, device=device)

        loop_count = len(loops)
        loop_nodes = torch.arange(loop_count, dtype=torch.long, device=device)
        helix_nodes = torch.arange(loop_count, loop_count + len(helices), dtype=torch.long, device=device)
        graph = UndirectedGraph(nodes=torch.cat((loop_nodes, helix_nodes)), device=device)

        helix_key_to_idx = {(*helix.key, helix.tier): idx for idx, helix in enumerate(helices)}
        edge_indices: List[Edge] = []
        edge_tiers: List[int] = []
        for loop_idx, loop in enumerate(loops):
            for helix in loop.anchor_helices:
                key = (*helix.key, helix.tier)
                helix_idx = helix_key_to_idx.get(key)
                if helix_idx is None:
                    continue
                edge_indices.append((loop_idx, loop_count + helix_idx))
                edge_tiers.append(helix.tier)
        graph.add_edges(
            torch.tensor(edge_indices, dtype=torch.long, device=device).reshape(-1, 2),
            attrs={"tier": torch.tensor(edge_tiers, dtype=torch.long, device=device)},
        )

        return LoopHelixGraph(graph, loops, tuple(helices), loop_nodes, helix_nodes)

    def loop_span_sequences(self, loop: Loop) -> Tuple[str, ...]:
        return tuple(self.sequence[span.start : span.stop + 1] for span in loop.spans)

    def loop_sequence(self, loop: Loop, *, joiner: str = "") -> str:
        return joiner.join(self.loop_span_sequences(loop))

    def loop_anchor_pair_sequences(self, loop: Loop) -> Tuple[str, ...]:
        return tuple(self.sequence[i] + self.sequence[j] for i, j in loop.anchor_pairs)

    def stem_strands(self, stem: StemSegment, *, orientation: str = "5p-3p") -> Tuple[str, str]:
        return self._duplex_strands(stem.start_5p, stem.stop_5p, stem.start_3p, stem.stop_3p, orientation=orientation)

    def helix_strands(self, helix: HelixSegment, *, orientation: str = "5p-3p") -> Tuple[str, str]:
        return self._duplex_strands(
            helix.start_5p,
            helix.stop_5p,
            helix.start_3p,
            helix.stop_3p,
            orientation=orientation,
        )

    def _duplex_strands(
        self,
        start_5p: int,
        stop_5p: int,
        start_3p: int,
        stop_3p: int,
        *,
        orientation: str,
    ) -> Tuple[str, str]:
        if orientation not in ("5p-3p", "index"):
            raise ValueError("orientation must be '5p-3p' or 'index'")
        strand_5p = self.sequence[start_5p : stop_5p + 1]
        strand_3p = self.sequence[stop_3p : start_3p + 1]
        if orientation == "5p-3p":
            strand_3p = strand_3p[::-1]
        return strand_5p, strand_3p

    def annotate_positions(
        self,
        *,
        view: StructureView | str | None = None,
        paired: str = "stem",
        mode: LoopView | str | None = None,
        tier_preference: StructureView | str | None = None,
    ) -> List[Dict[str, object]]:
        """
        Return per-position annotations for paired/loop context.

        Each entry includes partner, paired flag, tier, segment/loop objects,
        and indices where available. Negative indexing follows normal Python rules.
        """
        if paired not in ("stem", "helix"):
            raise ValueError("paired must be 'stem' or 'helix'")
        pairs, view, loops = self._resolve_loop_inputs(view=view, mode=mode, pairs=None)
        loop_index_map = loops._position_to_loop_index
        segments: Sequence[HelixSegment | StemSegment] = (
            self.helices(view=view) if paired == "helix" else self.stems(view=view)
        )
        segment_by_pair = {pair: idx for idx, segment in enumerate(segments) for pair in segment.pairs}
        partners = PairMap(pairs)

        annotations: List[Dict[str, object]] = []
        for pos in range(len(self)):
            partner = partners.get(pos)
            is_paired = partner is not None
            segment: StemSegment | HelixSegment | None = None
            segment_index: int | None = None
            segment_type: str | None = None
            loop_segment: LoopSegment | None = None
            loop: Loop | None = None
            loop_index: int | None = None
            loop_kind: LoopType | None = None
            tier: int | None = None

            if is_paired:
                segment_type = paired
                segment_index = segment_by_pair.get((min(pos, partner), max(pos, partner)))
                if segment_index is not None:
                    segment = segments[segment_index]
                    tier = segment.tier
            else:
                loop_segment = self.loop_segment_at(pos, view=view, tier_preference=tier_preference)
                if loop_segment is not None:
                    tier = loop_segment.tier
                if pos < len(loop_index_map):
                    idx = loop_index_map[pos]
                    if idx != -1:
                        loop_index = idx
                        loop = loops[idx]
                        loop_kind = loop.kind

            annotations.append(
                {
                    "pos": pos,
                    "partner": partner,
                    "paired": is_paired,
                    "tier": tier,
                    "segment_type": segment_type,
                    "segment_index": segment_index,
                    "segment": segment,
                    "loop_segment": loop_segment,
                    "loop_index": loop_index,
                    "loop": loop,
                    "loop_kind": loop_kind,
                }
            )
        return annotations

    def __repr__(self) -> str:
        parts = [
            f"length={len(self)}",
            f"pairs={int(self._all_pairs.shape[0])}",
            f"nested={int(self._nested_pairs.shape[0])}",
            f"pseudoknot={int(self._pseudoknot_pairs.shape[0])}",
        ]
        tiers = self.__dict__.get("tiers")
        if tiers is not None:
            parts.append(f"tiers={len(tiers)}")
        parts.append(f"device='{self._all_pairs.device}'")
        return f"{self.__class__.__name__}({', '.join(parts)})"

    def __len__(self) -> int:
        return len(self.sequence)


class LoopHelixGraph:
    def __init__(
        self,
        graph: UndirectedGraph,
        loops: Loops,
        helices: Sequence[HelixSegment],
        loop_nodes: Tensor,
        helix_nodes: Tensor,
    ) -> None:
        self.graph = graph
        self.loops = loops
        self.helices = tuple(helices)
        self.loop_nodes = torch.as_tensor(loop_nodes, dtype=graph.edge_index.dtype, device=graph.device)
        self.helix_nodes = torch.as_tensor(helix_nodes, dtype=graph.edge_index.dtype, device=graph.device)

    def __repr__(self) -> str:
        edge_count = int(self.graph.edge_index.shape[0])
        parts = [
            f"loops={len(self.loops)}",
            f"helices={len(self.helices)}",
            f"edges={edge_count}",
        ]
        if self.helices:
            tiers = tuple(sorted({helix.tier for helix in self.helices}))
            parts.append(f"tiers={tiers}")
        return f"{self.__class__.__name__}({', '.join(parts)})"

    def loop_helix_indices(self, loop_idx: int) -> Tensor:
        loop_node = self.loop_nodes[loop_idx]
        return self._neighbor_indices(loop_node, loop_nodes=False)

    def loop_neighbor_nodes(self, loop_idx: int) -> Tensor:
        return self._neighbors(self.loop_nodes[loop_idx])

    def helix_loop_indices(self, helix_idx: int) -> Tensor:
        helix_node = self.helix_nodes[helix_idx]
        return self._neighbor_indices(helix_node, loop_nodes=True)

    def helix_neighbor_nodes(self, helix_idx: int) -> Tensor:
        return self._neighbors(self.helix_nodes[helix_idx])

    def loop_helices(self, loop_idx: int) -> Tuple[HelixSegment, ...]:
        return tuple(self.helices[idx] for idx in self.loop_helix_indices(loop_idx))

    def helix_loops(self, helix_idx: int) -> Tuple[Loop, ...]:
        return tuple(self.loops[idx] for idx in self.helix_loop_indices(helix_idx))

    def loop_helix_edges(self) -> Tensor:
        edge_index = self.graph.edge_index
        loop_count = len(self.loops)
        source, target = edge_index.unbind(1)
        forward = (source < loop_count) & (target >= loop_count)
        reverse = (target < loop_count) & (source >= loop_count)
        loops = torch.where(forward, source, target)
        helices = torch.where(forward, target, source) - loop_count
        return torch.stack((loops, helices), dim=1)[forward | reverse]

    def edge_list(self) -> Tensor:
        return self._edge_list()

    def adjacency_matrix(self, dtype: torch.dtype = torch.bool) -> Tensor:
        node_count = len(self.loop_nodes) + len(self.helix_nodes)
        adj = torch.zeros((node_count, node_count), dtype=dtype, device=self.graph.edge_index.device)
        edge_index = self.graph.edge_index
        if edge_index.numel() == 0:
            return adj
        adj[edge_index[:, 0], edge_index[:, 1]] = True if dtype == torch.bool else 1
        adj[edge_index[:, 1], edge_index[:, 0]] = True if dtype == torch.bool else 1
        return adj

    def _neighbors(self, node: int | Tensor) -> Tensor:
        return self.graph.neighbors(node)

    def _neighbor_indices(self, node: int | Tensor, *, loop_nodes: bool) -> Tensor:
        neighbors = self._neighbors(node)
        loop_count = len(self.loops)
        if loop_nodes:
            return neighbors[neighbors < loop_count]
        return neighbors[neighbors >= loop_count] - loop_count

    def _edge_list(self) -> Tensor:
        return self.graph.edge_list()


class Tier:
    def __init__(self, level: int, pairs: Tensor, length: int):
        self.level = level
        self.pairs = pairs
        self.length = length

    def __repr__(self) -> str:
        pair_count = int(self.pairs.shape[0])
        return f"{self.__class__.__name__}(level={self.level}, pairs={pair_count}, length={self.length})"

    @cached_property
    def loop_segments(self) -> LoopSegments:
        return LoopSegments(self.pairs, self.length, self.pairs.device, self.level)

    @cached_property
    def stem_segments(self) -> StemSegments:
        return StemSegments(self.pairs, self.level)

    @cached_property
    def helix_segments(self) -> HelixSegments:
        return HelixSegments(self.pairs, self.level)


class Loops:
    def __init__(self, loops: List[Loop], length: int):
        self._loops = loops
        self._length = length

    def __repr__(self) -> str:
        count = len(self._loops)
        parts = [f"count={count}", f"length={self._length}"]
        kind_counts = {
            LoopType.HAIRPIN: 0,
            LoopType.BULGE: 0,
            LoopType.INTERNAL: 0,
            LoopType.MULTILOOP: 0,
            LoopType.EXTERNAL: 0,
        }
        pk_counts: Dict[str, int] = {}
        for loop in self._loops:
            kind_counts[loop.kind] += 1
            pk_value = loop.pseudoknot_type.value if loop.pseudoknot_type is not None else "none"
            pk_counts[pk_value] = pk_counts.get(pk_value, 0) + 1
        parts.append(f"hairpin={kind_counts[LoopType.HAIRPIN]}")
        parts.append(f"bulge={kind_counts[LoopType.BULGE]}")
        parts.append(f"internal={kind_counts[LoopType.INTERNAL]}")
        parts.append(f"multiloop={kind_counts[LoopType.MULTILOOP]}")
        parts.append(f"external={kind_counts[LoopType.EXTERNAL]}")
        if pk_counts and (len(pk_counts) > 1 or pk_counts.get("none", 0) != count):
            ordered_pk = {k: pk_counts[k] for k in sorted(pk_counts)}
            parts.append(f"pk={ordered_pk}")
        return f"{self.__class__.__name__}({', '.join(parts)})"

    @classmethod
    def from_pairs(
        cls,
        pairs: Tensor | np.ndarray | Pairs,
        length: int,
        *,
        pseudoknot_type: PseudoknotType | None = None,
        is_nested: bool | None = None,
    ) -> Loops:
        return cls._from_pairs_list(
            ensure_pairs_list(pairs),
            length,
            pseudoknot_type=pseudoknot_type,
            is_nested=is_nested,
        )

    @classmethod
    def _from_pairs_list(
        cls,
        pairs_list: List[Pair],
        length: int,
        *,
        pair_to_helix: Dict[Pair, HelixSegment] | None = None,
        has_crossing: bool | None = None,
        pseudoknot_type: PseudoknotType | None = None,
        is_nested: bool | None = None,
        h_type_stems: Tuple[StemSegment, StemSegment] | None = None,
        pk_bounds: List[int] | None = None,
    ) -> Loops:
        if has_crossing is None:
            has_crossing = bool(crossing_pairs(pairs_list)) if pairs_list else False
        if pseudoknot_type is None:
            pseudoknot_type = PseudoknotType.NONE if not has_crossing else PseudoknotType.UNKNOWN
        if is_nested is None:
            is_nested = not has_crossing
        pair_map = PairMap(pairs_list, length=length)

        if pair_to_helix is None:
            if not has_crossing:
                pairs_tensor = torch.tensor(pairs_list, dtype=torch.long)
                helix_segments = HelixSegments._from_pairs(pairs_tensor, 0)
                pair_to_helix = HelixSegments._pair_map_for_segments(helix_segments)
            else:
                pair_to_helix = cls._helix_pair_map_by_tiers(pairs_list)

        cuts: Dict[int, LoopRole | None] = {}
        bypass: Dict[int, int] = {}
        if h_type_stems is not None:
            # Each linker starts just after the indicated stem end. The fourth path lies outside the knot.
            first, second = h_type_stems
            cuts = {
                first.stop_5p: LoopRole.L1,
                second.stop_5p: LoopRole.L2,
                first.start_3p: LoopRole.L3,
                second.start_3p: None,
            }
            # Count stems in the complete pairing, independent of how crossings were assigned to tiers.
            stem_ids = {pair: i for i, stem in enumerate(pair_map.segments) for pair in stem}
        elif pk_bounds is not None:
            # Follow each knot from the first jump to the last. The outside path skips the knot.
            for left, right in zip(pk_bounds[::2], pk_bounds[1::2]):
                entry = pair_map[left]
                cuts[entry] = cuts[right] = None
                bypass[entry] = right

        loops: List[Loop] = []
        for start, external, spans, anchors in cls._loop_boundaries(pair_map.to_list(), cuts, bypass):
            role = cuts.get(start)
            outside = (h_type_stems is not None and role is None) or (
                pk_bounds is not None and bisect_right(pk_bounds, start) % 2 == 0
            )
            if outside and start in cuts:
                # Only knot ends flanking an outside span anchor that fragment.
                flanks = {i for span in spans for i in (span.start - 1, span.stop + 1)}
                anchors = {pair for pair in anchors if cuts.keys().isdisjoint(pair) or not flanks.isdisjoint(pair)}

            anchor_pairs = tuple(sorted(anchors))
            anchor_helices = cls._anchor_helices(anchor_pairs, pair_to_helix)
            branches = len(anchor_helices)
            if role is not None:
                branches = len({stem_ids[pair] for pair in anchor_pairs})
            loops.append(
                Loop(
                    cls._classify_loop(external, len(spans), branches),
                    spans,
                    anchor_pairs,
                    anchor_helices,
                    sorted({segment.tier for segment in anchor_helices}),
                    external,
                    role=role,
                    pseudoknot_type=PseudoknotType.NONE if outside else pseudoknot_type,
                    is_nested=is_nested or outside,
                )
            )
        return cls(cls._sorted_loops(loops, length), length)

    @classmethod
    def taxonomy_from_pairs(
        cls,
        pairs: Tensor | np.ndarray | Pairs,
        length: int,
        *,
        pair_to_helix: Dict[Pair, HelixSegment] | None = None,
        crossing: List[Pair] | None = None,
        helix_segments: List[HelixSegment] | None = None,
        helix_edges: List[StemEdge] | None = None,
        nested_pairs: Tensor | np.ndarray | Pairs | None = None,
        pseudoknot_pairs: Tensor | np.ndarray | Pairs | None = None,
    ) -> Loops:
        pairs_list = normalize_pairs(ensure_pairs_list(pairs))
        if nested_pairs is not None and pseudoknot_pairs is not None and len(pseudoknot_pairs) == 0:
            return cls._from_pairs_list(pairs_list, length, pair_to_helix=pair_to_helix, has_crossing=False)
        if crossing is None:
            crossing = crossing_pairs(pairs_list)
        has_crossing = bool(crossing)

        pk_type, h_type_stems, kissing, pk_bounds = cls._classify_pseudoknot(
            pairs_list,
            length,
            crossing=crossing,
            helix_segments=helix_segments,
            helix_edges=helix_edges,
            nested_pairs=nested_pairs,
            pseudoknot_pairs=pseudoknot_pairs,
        )
        if pk_type == PseudoknotType.KISSING_HAIRPIN and kissing is not None:
            return kissing
        return cls._from_pairs_list(
            pairs_list,
            length,
            pair_to_helix=pair_to_helix,
            has_crossing=has_crossing,
            pseudoknot_type=pk_type,
            is_nested=pk_type in (PseudoknotType.NONE, PseudoknotType.H_TYPE),
            h_type_stems=h_type_stems,
            pk_bounds=pk_bounds,
        )

    @cached_property
    def hairpin_loops(self) -> List[Loop]:
        return [loop for loop in self._loops if loop.kind == LoopType.HAIRPIN]

    @cached_property
    def bulge_loops(self) -> List[Loop]:
        return [loop for loop in self._loops if loop.kind == LoopType.BULGE]

    @cached_property
    def internal_loops(self) -> List[Loop]:
        return [loop for loop in self._loops if loop.kind == LoopType.INTERNAL]

    @cached_property
    def multi_loops(self) -> List[Loop]:
        return [loop for loop in self._loops if loop.kind == LoopType.MULTILOOP]

    @cached_property
    def external_loops(self) -> List[Loop]:
        return [loop for loop in self._loops if loop.kind == LoopType.EXTERNAL]

    def spans(self) -> List[LoopSpan]:
        return [span for loop in self._loops for span in loop.spans]

    def __iter__(self) -> Iterator[Loop]:
        return iter(self._loops)

    def __len__(self) -> int:
        return len(self._loops)

    @overload
    def __getitem__(self, idx: int) -> Loop: ...

    @overload
    def __getitem__(self, idx: slice) -> Loops: ...

    def __getitem__(self, idx: int | slice) -> Loop | Loops:
        if isinstance(idx, slice):
            return Loops(self._loops[idx], self._length)
        return self._loops[idx]

    def loop_at(self, pos: int) -> Loop | None:
        if pos >= self._length:
            raise IndexError("position is out of range")
        idx = self._position_to_loop_index[pos]
        return None if idx == -1 else self._loops[idx]

    @cached_property
    def _position_to_loop_index(self) -> List[int]:
        if not self._loops:
            if self._length is None:
                return []
            return [-1] * self._length
        max_stop = max(span.stop for loop in self._loops for span in loop.spans)
        size = max_stop + 1
        if self._length is not None and self._length > size:
            size = self._length
        mapping = torch.full((size,), -1, dtype=torch.long)
        for idx, loop in enumerate(self._loops):
            for span in loop.spans:
                if span.start <= span.stop:
                    mapping[span.start : span.stop + 1] = idx
        return mapping.tolist()

    @staticmethod
    def _loop_sort_key(loop: Loop, length: int) -> int:
        if not loop.spans:
            return length
        return min(span.start for span in loop.spans)

    @classmethod
    def _sorted_loops(cls, loops: List[Loop], length: int) -> List[Loop]:
        loops.sort(key=lambda loop: cls._loop_sort_key(loop, length))
        return loops

    @staticmethod
    def _loop_boundaries(
        partners: List[int], cuts: Dict[int, LoopRole | None], bypass: Dict[int, int]
    ) -> Iterator[Tuple[int, bool, List[LoopSpan], Set[Pair]]]:
        """Walk each boundary along the backbone, crossing a pair before taking the next step."""
        length = len(partners)
        seen = bytearray(length)
        # Start at cuts before walking any remaining closed boundaries.
        for start in chain(cuts, range(length)):
            if seen[start]:
                continue
            pos = start
            external = False
            spans: List[LoopSpan] = []
            anchors: Set[Pair] = set()
            while True:
                partner = partners[pos]
                if partner != -1:
                    anchors.add((pos, partner) if pos < partner else (partner, pos))
                if pos != start and pos in cuts:
                    if pos not in bypass:
                        break
                    pos = bypass[pos]
                    partner = partners[pos]
                    anchors.add((partner, pos))
                if seen[pos]:
                    break
                seen[pos] = 1
                if partner == -1:
                    left = pos
                    while pos + 1 < length and partners[pos + 1] == -1:
                        pos += 1
                        seen[pos] = 1
                    spans.append(LoopSpan(left, pos))

                # The step from the last position back to the first is on the exterior.
                pos += 1
                if pos == length:
                    external = True
                    pos = 0
                if partners[pos] != -1:
                    pos = partners[pos]
            if spans:
                spans.sort(key=lambda span: span.start)
                yield start, external, spans, anchors

    @staticmethod
    def _classify_loop(is_external: bool, span_count: int, anchor_helix_count: int) -> LoopType:
        if is_external:
            return LoopType.EXTERNAL
        if anchor_helix_count <= 1:
            return LoopType.HAIRPIN
        if anchor_helix_count == 2:
            return LoopType.BULGE if span_count <= 1 else LoopType.INTERNAL
        return LoopType.MULTILOOP

    @staticmethod
    def _anchor_helices(
        anchor_pairs: Sequence[Pair],
        pair_to_helix: Dict[Pair, HelixSegment],
    ) -> List[HelixSegment]:
        if not anchor_pairs or not pair_to_helix:
            return []
        anchors = {pair_to_helix[pair] for pair in anchor_pairs if pair in pair_to_helix}
        return sorted(anchors, key=HelixSegments._segment_sort_key)

    @classmethod
    def _classify_pseudoknot(
        cls,
        pairs: List[Pair],
        length: int,
        *,
        crossing: List[Pair],
        helix_segments: List[HelixSegment] | None = None,
        helix_edges: List[StemEdge] | None = None,
        nested_pairs: Tensor | np.ndarray | Pairs | None = None,
        pseudoknot_pairs: Tensor | np.ndarray | Pairs | None = None,
    ) -> Tuple[PseudoknotType, Tuple[StemSegment, StemSegment] | None, Loops | None, List[int] | None]:
        if not crossing:
            return PseudoknotType.NONE, None, None, None
        h_type_stems = cls._h_type_pseudoknot_stems(pairs, crossing=crossing)
        if h_type_stems is not None:
            return PseudoknotType.H_TYPE, h_type_stems, None, None
        kissing_signature = cls._kissing_hairpin_signature(
            pairs,
            length,
            nested_pairs=nested_pairs,
            pseudoknot_pairs=pseudoknot_pairs,
        )
        if kissing_signature is not None:
            nested_loops, loop_pair, helix_count = kissing_signature
            if helix_count == 1:
                kissing = cls._kissing_hairpin_loops(nested_loops, loop_pair, length)
                return PseudoknotType.KISSING_HAIRPIN, None, kissing, None
        if helix_segments is None:
            pairs_tensor = torch.tensor(pairs, dtype=torch.long)
            helix_segments = HelixSegments._from_pairs(pairs_tensor, 0)
        pair_to_helix = HelixSegments._pair_map_for_segments(helix_segments)
        crossing_stems = {pair_to_helix[pair] for pair in crossing if pair in pair_to_helix}
        if kissing_signature is not None:
            pk_type = PseudoknotType.COMPLEX
        else:
            pk_type = cls._taxonomy_type_from_stems(pairs, crossing_stems, helix_segments, helix_edges)
        if pk_type in (PseudoknotType.M_TYPE, PseudoknotType.COMPLEX):
            # Merge overlapping crossing arcs into disjoint [left, right) backbone intervals.
            pk_bounds: List[int] = []
            for left, right in sorted(crossing):
                if not pk_bounds or left > pk_bounds[-1]:
                    pk_bounds.extend((left, right))
                else:
                    pk_bounds[-1] = max(pk_bounds[-1], right)
            return pk_type, None, None, pk_bounds
        return PseudoknotType.UNKNOWN, None, None, None

    @staticmethod
    def _h_type_pseudoknot_stems(pairs: List[Pair], *, crossing: List[Pair]) -> Tuple[StemSegment, StemSegment] | None:
        # Bulges can separate the pairs of a stem, so use its actual endpoints.
        crossed = set(crossing)
        segments = [segment for segment in PairMap(pairs).segments if not crossed.isdisjoint(segment)]
        if len(segments) != 2:
            return None
        stem1, stem2 = StemSegments._from_segment_list(segments, tier=0)
        if not (stem1.start_5p < stem2.start_5p < stem1.start_3p < stem2.start_3p):
            return None
        if stem1.stop_5p >= stem2.start_5p or stem2.stop_5p >= stem1.stop_3p:
            return None
        if stem1.start_3p >= stem2.stop_3p:
            return None
        return stem1, stem2

    @classmethod
    def _helix_pair_map_by_tiers(cls, pairs: List[Pair]) -> Dict[Pair, HelixSegment]:
        if not pairs:
            return {}
        pairs_tensor = torch.tensor(pairs, dtype=torch.long)
        tiers = StemSegments._tier_pairs(pairs_tensor)
        mapping: Dict[Pair, HelixSegment] = {}
        for tier_idx, tier_pairs in enumerate(tiers):
            segments = HelixSegments._from_pairs(tier_pairs, tier_idx)
            mapping.update(HelixSegments._pair_map_for_segments(segments))
        return mapping

    @staticmethod
    def _taxonomy_type_from_stems(
        pairs: List[Pair],
        pseudoknot_stems: Set[HelixSegment],
        helix_segments: List[HelixSegment],
        helix_edges: List[StemEdge] | None,
    ) -> PseudoknotType:
        if len(pseudoknot_stems) < 3:
            return PseudoknotType.UNKNOWN
        pseudoknot_indices = {idx for idx, stem in enumerate(helix_segments) if stem in pseudoknot_stems}
        if len(pseudoknot_indices) != len(pseudoknot_stems):
            return PseudoknotType.UNKNOWN
        if helix_edges is None:
            pairs_tensor = torch.tensor(pairs, dtype=torch.long)
            paired_positions = StemSegments._paired_positions_from_pairs(pairs_tensor)
            _graph, helix_edges = StemSegments._build_stem_graph_from_segments(
                helix_segments,
                paired_positions,
                tier=0,
                device=pairs_tensor.device,
            )
        pk_adjacency: Dict[int, Set[int]] = {idx: set() for idx in pseudoknot_indices}
        for edge in helix_edges:
            src = int(edge.src)
            dst = int(edge.dst)
            if src in pk_adjacency and dst in pk_adjacency:
                pk_adjacency[src].add(dst)
                pk_adjacency[dst].add(src)
        if not any(pk_adjacency[idx] for idx in pseudoknot_indices):
            return PseudoknotType.UNKNOWN
        if len(pseudoknot_indices) == 3 and all(len(neighbors) == 2 for neighbors in pk_adjacency.values()):
            return PseudoknotType.M_TYPE
        return PseudoknotType.COMPLEX

    @classmethod
    def _kissing_hairpin_signature(
        cls,
        pairs: List[Pair],
        length: int,
        *,
        nested_pairs: Tensor | np.ndarray | Pairs | None = None,
        pseudoknot_pairs: Tensor | np.ndarray | Pairs | None = None,
    ) -> Tuple[Loops, Pair, int] | None:
        if nested_pairs is None or pseudoknot_pairs is None:
            nested_pairs, pseudoknot_pairs = split_pseudoknot_pairs(pairs)

        segments = PairMap(pseudoknot_pairs).segments
        if not segments:
            return None
        helix_count = 0
        current_len = len(segments[0])
        for previous, following in zip(segments, segments[1:]):
            prev_i, prev_j = previous[-1]
            next_i, next_j = following[0]
            if 1 <= next_i - prev_i <= 2 and 1 <= prev_j - next_j <= 2:
                current_len += len(following)
            else:
                if current_len >= 2:
                    helix_count += 1
                current_len = len(following)
        if current_len >= 2:
            helix_count += 1
        if helix_count == 0:
            return None
        nested_loops = cls._from_pairs_list(ensure_pairs_list(nested_pairs), length, has_crossing=False)
        loop_by_pos = nested_loops._position_to_loop_index
        loop_indices: Set[int] = set()
        for segment in segments:
            for i, j in segment:
                if i < 0 or j >= length:
                    return None
                left, right = loop_by_pos[i], loop_by_pos[j]
                if left == -1 or right == -1 or left == right:
                    return None
                loop_indices.update((left, right))
        if len(loop_indices) != 2 or any(nested_loops[idx].kind != LoopType.HAIRPIN for idx in loop_indices):
            return None
        idx1, idx2 = sorted(loop_indices)
        return nested_loops, (idx1, idx2), helix_count

    @classmethod
    def _kissing_hairpin_loops(cls, nested_loops: Loops, loop_pair: Pair, length: int) -> Loops:
        idx1, idx2 = loop_pair
        loops: List[Loop] = []
        for idx, loop in enumerate(nested_loops):
            if idx == idx1:
                loops.append(loop.with_taxonomy(PseudoknotType.KISSING_HAIRPIN, True, role=LoopRole.K1))
            elif idx == idx2:
                loops.append(loop.with_taxonomy(PseudoknotType.KISSING_HAIRPIN, True, role=LoopRole.K2))
            else:
                loops.append(loop)
        return cls(loops, length)


class LoopSegments:
    tier: int
    _intervals_all: Tuple[Tuple[int, int, LoopSegmentType, EndSide | None], ...]
    _intervals_by_kind: Dict[LoopSegmentType, List[Tuple[int, int, EndSide | None]]]
    _positions: Tensor

    def __init__(
        self,
        pairs: Tensor | np.ndarray | Pairs,
        length: int,
        device: torch.device | None = None,
        tier: int = 0,
    ):
        self.tier = tier
        pairs_list = ensure_pairs_list(normalize_pairs(pairs))
        pairs_device = pairs.device if isinstance(pairs, Tensor) else None
        if device is None:
            device = pairs_device
        if pairs_list and crossing_pairs(pairs_list):
            raise ValueError("LoopSegments does not support crossing pairs")
        self.open_to_close_map = LoopSegments.open_to_close(pairs, length)
        if device is not None and self.open_to_close_map.device != device:
            self.open_to_close_map = self.open_to_close_map.to(device)
        open_to_close_tensor = self.open_to_close_map.to(dtype=torch.long).view(-1)
        length = open_to_close_tensor.numel()
        if length == 0:
            self._intervals_all = ()
            self._intervals_by_kind = {
                LoopSegmentType.HAIRPIN: [],
                LoopSegmentType.BULGE: [],
                LoopSegmentType.INTERNAL: [],
                LoopSegmentType.BRANCH: [],
                LoopSegmentType.EXTERNAL: [],
                LoopSegmentType.END: [],
            }
            self._positions = torch.arange(0, dtype=torch.long, device=device)
            return

        roots, children, intervals = compute_loop_spans(open_to_close_tensor, length)

        intervals_by_kind: Dict[LoopSegmentType, List[Tuple[int, int, EndSide | None]]] = {
            LoopSegmentType.HAIRPIN: [],
            LoopSegmentType.BULGE: [],
            LoopSegmentType.INTERNAL: [],
            LoopSegmentType.BRANCH: [],
            LoopSegmentType.EXTERNAL: [],
            LoopSegmentType.END: [],
        }
        for start, end, code, side in intervals:
            intervals_by_kind[code].append((start, end, side))
        self._intervals_all = tuple(intervals)
        self._intervals_by_kind = intervals_by_kind
        self._positions = torch.arange(length, dtype=torch.long, device=device)

    def __repr__(self) -> str:
        length = int(self.open_to_close_map.numel())
        segment_count = len(self._intervals_all)
        parts = [f"tier={self.tier}", f"length={length}", f"segments={segment_count}"]
        parts.append(f"hairpin={len(self._intervals_by_kind[LoopSegmentType.HAIRPIN])}")
        parts.append(f"bulge={len(self._intervals_by_kind[LoopSegmentType.BULGE])}")
        parts.append(f"internal={len(self._intervals_by_kind[LoopSegmentType.INTERNAL])}")
        parts.append(f"branch={len(self._intervals_by_kind[LoopSegmentType.BRANCH])}")
        parts.append(f"external={len(self._intervals_by_kind[LoopSegmentType.EXTERNAL])}")
        parts.append(f"end={len(self._intervals_by_kind[LoopSegmentType.END])}")
        return f"{self.__class__.__name__}({', '.join(parts)})"

    @staticmethod
    def _build_tree(open_to_close: List[int], length: int) -> Tuple[List[int], List[List[int]]]:
        children: List[List[int]] = [[] for _ in range(length)]
        roots: List[int] = []
        stack: List[int] = []
        openers = [idx for idx, close in enumerate(open_to_close) if close != -1]
        closers = sorted(open_to_close[idx] for idx in openers) if openers else []
        open_idx = 0
        close_idx = 0
        while open_idx < len(openers) or close_idx < len(closers):
            next_open = openers[open_idx] if open_idx < len(openers) else length + 1
            next_close = closers[close_idx] if close_idx < len(closers) else length + 1
            if next_open < next_close:
                stack.append(next_open)
                open_idx += 1
                continue
            if stack and open_to_close[stack[-1]] == next_close:
                opener = stack.pop()
                parent = stack[-1] if stack else -1
                if parent == -1:
                    roots.append(opener)
                else:
                    children[parent].append(opener)
            close_idx += 1
        return roots, children

    @staticmethod
    def _build_intervals(
        open_to_close: List[int],
        roots: List[int],
        children: List[List[int]],
        length: int,
    ) -> List[Tuple[int, int, LoopSegmentType, EndSide | None]]:
        intervals: List[Tuple[int, int, LoopSegmentType, EndSide | None]] = []

        def mark(start: int, end: int, code: LoopSegmentType, side: EndSide | None = None) -> None:
            if start < end:
                intervals.append((start, end, code, side))

        prev_end = -1
        has_roots = bool(roots)
        for opener in roots:
            if prev_end + 1 < opener:
                if prev_end == -1:
                    mark(prev_end + 1, opener, LoopSegmentType.END, EndSide.FIVE_PRIME)
                else:
                    mark(prev_end + 1, opener, LoopSegmentType.EXTERNAL)
            prev_end = open_to_close[opener]

        if prev_end + 1 < length:
            side = None if not has_roots else EndSide.THREE_PRIME
            mark(prev_end + 1, length, LoopSegmentType.END, side)

        stack = roots[::-1]
        while stack:
            opener = stack.pop()
            closer = open_to_close[opener]
            child_openers = children[opener]
            if not child_openers:
                mark(opener + 1, closer, LoopSegmentType.HAIRPIN)
                continue

            if len(child_openers) == 1:
                child = child_openers[0]
                child_close = open_to_close[child]
                seg1 = (opener + 1, child) if opener + 1 < child else None
                seg2 = (child_close + 1, closer) if child_close + 1 < closer else None
                if seg1 and seg2:
                    mark(seg1[0], seg1[1], LoopSegmentType.INTERNAL)
                    mark(seg2[0], seg2[1], LoopSegmentType.INTERNAL)
                elif seg1:
                    mark(seg1[0], seg1[1], LoopSegmentType.BULGE)
                elif seg2:
                    mark(seg2[0], seg2[1], LoopSegmentType.BULGE)
            else:
                prev = opener
                for child in child_openers:
                    child_close = open_to_close[child]
                    if prev + 1 < child:
                        mark(prev + 1, child, LoopSegmentType.BRANCH)
                    prev = child_close
                if prev + 1 < closer:
                    mark(prev + 1, closer, LoopSegmentType.BRANCH)

            stack.extend(reversed(child_openers))

        intervals.sort(key=lambda seg: seg[0])
        if not intervals:
            paired = [False] * length
            for idx, close in enumerate(open_to_close):
                if close != -1:
                    paired[idx] = True
                    if 0 <= close < length:
                        paired[close] = True
            if all(paired):
                return []
            raise ValueError("no loop intervals could be constructed")
        return intervals

    @cached_property
    def _segments_cache(self) -> Tuple[LoopSegment, ...]:
        out_segments: List[LoopSegment] = []
        for start, end_exclusive, kind, side in self._intervals_all:
            stop = end_exclusive - 1
            if stop < start:
                continue
            out_segments.append(LoopSegment(kind, start, stop, self.tier, side))
        return tuple(out_segments)

    @cached_property
    def _interval_bounds(self) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        if not self._intervals_all:
            return (), ()
        starts = tuple(start for start, _, _, _ in self._intervals_all)
        end_exclusive = tuple(end for _, end, _, _ in self._intervals_all)
        return starts, end_exclusive

    @cached_property
    def segments(self) -> List[LoopSegment]:
        return list(self._segments_cache)

    def segment_at(self, pos: int) -> LoopSegment | None:
        starts, end_exclusive = self._interval_bounds
        if not starts:
            return None
        idx = bisect_right(starts, pos) - 1
        if idx >= 0 and pos < end_exclusive[idx]:
            return self._segments_cache[idx]
        return None

    def positions(self, kind: LoopSegmentType | None = None, *, side: EndSide | None = None) -> List[Tensor]:
        if kind is None:
            intervals_all = self._intervals_all
            if side is None:
                return [self._positions[start:end] for start, end, _, _ in intervals_all]
            return [self._positions[start:end] for start, end, _, seg_side in intervals_all if seg_side == side]
        intervals_by_kind = self._intervals_by_kind[kind]
        if side is None:
            return [self._positions[start:end] for start, end, _ in intervals_by_kind]
        return [self._positions[start:end] for start, end, seg_side in intervals_by_kind if seg_side == side]

    @cached_property
    def hairpin_loops(self) -> List[LoopSegment]:
        return [segment for segment in self.segments if segment.kind == LoopSegmentType.HAIRPIN]

    @cached_property
    def bulge_segments(self) -> List[LoopSegment]:
        return [segment for segment in self.segments if segment.kind == LoopSegmentType.BULGE]

    @cached_property
    def internal_segments(self) -> List[LoopSegment]:
        return [segment for segment in self.segments if segment.kind == LoopSegmentType.INTERNAL]

    @cached_property
    def branch_segments(self) -> List[LoopSegment]:
        return [segment for segment in self.segments if segment.kind == LoopSegmentType.BRANCH]

    @cached_property
    def external_segments(self) -> List[LoopSegment]:
        return [segment for segment in self.segments if segment.kind == LoopSegmentType.EXTERNAL]

    @cached_property
    def end_5p(self) -> LoopSegment | None:
        segments = [segment for segment in self.segments if segment.kind == LoopSegmentType.END]
        for segment in segments:
            if segment.side == EndSide.FIVE_PRIME:
                return segment
        for segment in segments:
            if segment.side is None:
                return segment
        return None

    @cached_property
    def end_3p(self) -> LoopSegment | None:
        segments = [segment for segment in self.segments if segment.kind == LoopSegmentType.END]
        for segment in segments:
            if segment.side == EndSide.THREE_PRIME:
                return segment
        for segment in segments:
            if segment.side is None:
                return segment
        return None

    def contexts(self, pseudoknot_pairs: Tensor) -> List[LoopSegmentContext]:
        segments = self.segments
        pairs = pseudoknot_pairs
        if pairs.numel() == 0:
            return [LoopSegmentContext(segment, pairs, pairs) for segment in segments]
        if not segments:
            return []
        starts = torch.tensor([segment.start for segment in segments], device=pairs.device, dtype=pairs.dtype).view(
            -1, 1
        )
        stops = torch.tensor([segment.stop for segment in segments], device=pairs.device, dtype=pairs.dtype).view(-1, 1)
        left = pairs[:, 0].view(1, -1)
        right = pairs[:, 1].view(1, -1)
        in_left = (left >= starts) & (left <= stops)
        in_right = (right >= starts) & (right <= stops)
        inside_masks = in_left & in_right
        crossing_masks = in_left ^ in_right
        out: List[LoopSegmentContext] = []
        for idx, segment in enumerate(segments):
            inside = pairs[inside_masks[idx]]
            crossing = pairs[crossing_masks[idx]]
            out.append(LoopSegmentContext(segment, inside, crossing))
        return out

    @staticmethod
    def open_to_close(pairs: Tensor | np.ndarray | Pairs, length: int) -> Tensor:
        pairs = normalize_pairs(pairs)
        if isinstance(pairs, Tensor):
            if pairs.numel() == 0:
                return pairs.new_full((length,), -1, dtype=torch.long)
            pairs_tensor = pairs.to(dtype=torch.long)
        elif isinstance(pairs, np.ndarray):
            if pairs.size == 0:
                return torch.full((length,), -1, dtype=torch.long)
            pairs_tensor = torch.as_tensor(pairs, dtype=torch.long)
        else:
            if not pairs:
                return torch.full((length,), -1, dtype=torch.long)
            pairs_tensor = torch.as_tensor(pairs, dtype=torch.long)
        open_to_close = pairs_tensor.new_full((length,), -1, dtype=torch.long)
        left = torch.minimum(pairs_tensor[:, 0], pairs_tensor[:, 1])
        right = torch.maximum(pairs_tensor[:, 0], pairs_tensor[:, 1])
        open_to_close[left] = right
        return open_to_close


class DuplexSegmentsBase(Generic[SegmentT]):
    pairs: Tensor
    tier: int
    edges: List[StemEdge]
    graph: DirectedGraph

    def __init__(self, pairs: Tensor, tier: int):
        self.pairs = pairs
        self.tier = tier
        self.graph, self.edges = self._build_stem_graph()

    @classmethod
    def from_pairs(
        cls,
        pairs: Tensor | np.ndarray | Pairs,
        *,
        tier: int = 0,
        device: torch.device | None = None,
    ) -> DuplexSegmentsBase[SegmentT]:
        normalized = normalize_pairs(pairs)
        pairs_tensor = torch.as_tensor(normalized, dtype=torch.long, device=device).reshape(-1, 2)
        return cls(pairs_tensor, tier)

    @classmethod
    def from_segment_list(
        cls,
        segments: Sequence[Segment],
        *,
        tier: int = 0,
        device: torch.device | None = None,
    ) -> DuplexSegmentsBase[SegmentT]:
        pairs_list: List[Pair] = []
        for segment in segments:
            for i, j in segment:
                pairs_list.append((int(i), int(j)))
        if pairs_list:
            pairs_list = normalize_pairs(pairs_list)
            pairs_tensor = torch.tensor(pairs_list, dtype=torch.long, device=device)
        else:
            pairs_tensor = torch.empty((0, 2), dtype=torch.long, device=device)
        instance = cls.__new__(cls)
        instance.pairs = pairs_tensor
        instance.tier = tier
        segment_objs = cls._from_segment_list(segments, tier)
        instance.__dict__["segments"] = segment_objs
        paired_positions = cls._paired_positions_from_pairs(pairs_tensor)
        instance.graph, instance.edges = cls._build_stem_graph_from_segments(
            segment_objs,
            paired_positions,
            tier=tier,
            device=pairs_tensor.device,
        )
        return instance

    def __repr__(self) -> str:
        pair_count = int(self.pairs.shape[0])
        segments = self.__dict__.get("segments")
        segment_repr = "segments=?" if segments is None else f"segments={len(segments)}"
        parts = [
            f"tier={self.tier}",
            f"pairs={pair_count}",
            segment_repr,
            f"edges={len(self.edges)}",
        ]
        return f"{self.__class__.__name__}({', '.join(parts)})"

    def _build_stem_graph(self) -> Tuple[DirectedGraph, List[StemEdge]]:
        segments = self.segments
        paired_positions = self._paired_positions_from_pairs(self.pairs)
        return self._build_stem_graph_from_segments(
            segments,
            paired_positions,
            tier=self.tier,
            device=self.pairs.device,
        )

    @classmethod
    def segments_by_tier(
        cls,
        pairs: Tensor | np.ndarray | Pairs,
        *,
        tiers: Sequence[int] | None = None,
        device: torch.device | None = None,
    ) -> List[SegmentT]:
        normalized = normalize_pairs(pairs)
        if len(normalized) == 0:
            return []
        pairs_tensor = torch.as_tensor(normalized, dtype=torch.long, device=device)
        tier_pairs = cls._tier_pairs(pairs_tensor)
        tier_indices: Sequence[int]
        if tiers is None:
            tier_indices = range(len(tier_pairs))
        else:
            for tier_idx in tiers:
                if tier_idx < 0 or tier_idx >= len(tier_pairs):
                    raise IndexError("tier is out of range")
            tier_indices = tuple(tiers)
        segments: List[SegmentT] = []
        for tier_idx in tier_indices:
            segments.extend(cls._from_pairs(tier_pairs[tier_idx], tier_idx))
        segments.sort(key=cls._segment_sort_key)
        return segments

    @cached_property
    def segments(self) -> List[SegmentT]:
        return self._from_pairs(self.pairs, self.tier)

    @cached_property
    def pair_map(self) -> Dict[Pair, SegmentT]:
        return self._pair_map_for_segments(self.segments)

    @staticmethod
    def _segment_sort_key(segment: StemSegment | HelixSegment) -> Tuple[int, int, int, int, int]:
        return (segment.tier, segment.start_5p, segment.start_3p, segment.stop_5p, segment.stop_3p)

    @staticmethod
    def _from_pairs(pairs: Tensor, tier: int) -> List[SegmentT]:
        raise NotImplementedError

    @staticmethod
    def _from_segment_list(segments: Sequence[Segment], tier: int) -> List[SegmentT]:
        raise NotImplementedError

    @staticmethod
    def _pair_map_for_segments(segments: List[SegmentT]) -> Dict[Pair, SegmentT]:
        return {(min(i, j), max(i, j)): segment for segment in segments for i, j in segment.pairs}

    @staticmethod
    def _paired_positions_from_pairs(pairs: Tensor) -> List[int]:
        return torch.unique(pairs, sorted=True).tolist()

    @staticmethod
    def _tier_pairs(pairs: Tensor) -> List[Tensor]:
        nested: Tensor
        pseudoknot: Tensor
        nested, pseudoknot = split_pseudoknot_pairs(pairs)
        return [nested, *pseudoknot_tiers(pseudoknot)]

    @staticmethod
    def _build_stem_graph_from_segments(
        segments: Sequence[StemSegment | HelixSegment],
        paired_positions: List[int],
        *,
        tier: int,
        device: torch.device,
    ) -> Tuple[DirectedGraph, List[StemEdge]]:
        graph = DirectedGraph(
            nodes=torch.arange(len(segments), dtype=torch.long, device=device), device=device, allow_multi_edges=True
        )
        edges: List[StemEdge] = []
        if not segments:
            return graph, edges
        start_pos_to_segments: Dict[int, List[int]] = {}
        stop_pos_to_segments: Dict[int, List[int]] = {}
        for idx, segment in enumerate(segments):
            start_pos_to_segments.setdefault(segment.start_5p, []).append(idx)
            stop_pos_to_segments.setdefault(segment.stop_3p, []).append(idx)

        endpoints = [segment.start_3p for segment in segments]
        endpoints.extend(segment.stop_5p for segment in segments)
        next_pos_by_endpoint = DuplexSegmentsBase._next_positions_map(paired_positions, endpoints)

        for idx, segment in enumerate(segments):
            next_start = next_pos_by_endpoint.get(segment.start_3p)
            if next_start is not None:
                for dst in start_pos_to_segments.get(next_start, []):
                    if dst == idx:
                        continue
                    edges.append(StemEdge(idx, dst, segment.start_3p, next_start, StemEdgeType.START_START, tier))
                for dst in stop_pos_to_segments.get(next_start, []):
                    if dst == idx:
                        continue
                    edges.append(StemEdge(idx, dst, segment.start_3p, next_start, StemEdgeType.START_STOP, tier))

            stop_pos = segment.stop_5p
            next_stop = next_pos_by_endpoint.get(stop_pos)
            if next_stop is not None:
                for dst in start_pos_to_segments.get(next_stop, []):
                    if dst == idx:
                        continue
                    edges.append(StemEdge(idx, dst, stop_pos, next_stop, StemEdgeType.STOP_START, tier))
                for dst in stop_pos_to_segments.get(next_stop, []):
                    if dst == idx:
                        continue
                    edges.append(StemEdge(idx, dst, stop_pos, next_stop, StemEdgeType.STOP_STOP, tier))
        graph.add_edges(
            torch.tensor([(edge.src, edge.dst) for edge in edges], dtype=torch.long, device=device).reshape(-1, 2),
            attrs={"type": torch.tensor([edge.type.value for edge in edges], dtype=torch.long, device=device)},
        )
        return graph, edges

    @staticmethod
    def _next_positions_map(positions: List[int], endpoints: Sequence[int]) -> Dict[int, int | None]:
        if not endpoints:
            return {}
        if not positions:
            return dict.fromkeys(sorted(endpoints), None)
        return {pos: DuplexSegmentsBase._next_paired_position(positions, pos) for pos in set(endpoints)}

    @staticmethod
    def _next_paired_position(positions: List[int], pos: int) -> int | None:
        if not positions:
            return None
        idx = bisect_right(positions, pos)
        if idx >= len(positions):
            return None
        return positions[idx]


class HelixSegments(DuplexSegmentsBase[HelixSegment]):

    pairs: Tensor
    tier: int
    edges: List[StemEdge]
    graph: DirectedGraph

    @staticmethod
    def _from_pairs(pairs: Tensor, tier: int) -> List[HelixSegment]:
        if pairs.numel() == 0:
            return []
        out_segments: List[HelixSegment] = []
        start_i, start_j, lengths = pairs_to_helix_segment_arrays(pairs)
        count = int(start_i.numel()) if isinstance(start_i, Tensor) else int(start_i.size)
        for idx in range(count):
            seg_len = int(lengths[idx])
            if seg_len <= 0:
                continue
            start_5p = int(start_i[idx])
            start_3p = int(start_j[idx])
            stop_5p = start_5p + seg_len - 1
            stop_3p = start_3p - seg_len + 1
            pairs_list = tuple((start_5p + offset, start_3p - offset) for offset in range(seg_len))
            out_segments.append(
                HelixSegment(
                    start_5p,
                    stop_5p,
                    start_3p,
                    stop_3p,
                    pairs_list,
                    tier,
                )
            )
        out_segments.sort(key=lambda segment: (segment.start_5p, segment.start_3p, segment.stop_5p, segment.stop_3p))
        return out_segments

    @staticmethod
    def _from_segment_list(segments: Sequence[Segment], tier: int) -> List[HelixSegment]:
        out_segments: List[HelixSegment] = []
        for segment in segments:
            if not segment:
                continue
            first = segment[0]
            last = segment[-1] if len(segment) > 1 else first
            start_5p, start_3p = first
            stop_5p, stop_3p = last
            pairs_list = tuple((int(i), int(j)) for i, j in segment)
            out_segments.append(
                HelixSegment(
                    int(start_5p),
                    int(stop_5p),
                    int(start_3p),
                    int(stop_3p),
                    pairs_list,
                    tier,
                )
            )
        out_segments.sort(key=lambda segment: (segment.start_5p, segment.start_3p, segment.stop_5p, segment.stop_3p))
        return out_segments


class StemSegments(DuplexSegmentsBase[StemSegment]):

    pairs: Tensor
    tier: int
    edges: List[StemEdge]
    graph: DirectedGraph

    @classmethod
    def pair_map_by_tiers(cls, pairs: List[Pair]) -> Dict[Pair, StemSegment]:
        if not pairs:
            return {}
        pairs_tensor = torch.tensor(pairs, dtype=torch.long)
        tiers = cls._tier_pairs(pairs_tensor)
        mapping: Dict[Pair, StemSegment] = {}
        for tier_idx, tier_pairs in enumerate(tiers):
            segments = cls._from_pairs(tier_pairs, tier_idx)
            mapping.update(cls._pair_map_for_segments(segments))
        return mapping

    def adjacency(self) -> Dict[int, Set[int]]:
        stems = self.segments
        if not stems:
            return {}
        paired_positions = self._paired_positions()
        if not paired_positions:
            return {idx: set() for idx in range(len(stems))}
        endpoint_to_stems: Dict[int, List[int]] = {}
        endpoints: List[int] = []
        for idx, stem in enumerate(stems):
            for pos in (stem.start_5p, stem.stop_5p, stem.start_3p, stem.stop_3p):
                endpoint_to_stems.setdefault(pos, []).append(idx)
                endpoints.append(pos)
        next_pos_by_endpoint = self._next_positions_map(paired_positions, endpoints)
        adjacency: Dict[int, Set[int]] = {idx: set() for idx in range(len(stems))}
        for idx, stem in enumerate(stems):
            for pos in (stem.start_5p, stem.stop_5p, stem.start_3p, stem.stop_3p):
                next_pos = next_pos_by_endpoint.get(pos)
                if next_pos is None:
                    continue
                for dst in endpoint_to_stems.get(next_pos, []):
                    if dst == idx:
                        continue
                    adjacency[idx].add(dst)
                    adjacency[dst].add(idx)
        return adjacency

    @staticmethod
    def _from_pairs(pairs: Tensor | Pairs, tier: int) -> List[StemSegment]:
        return StemSegments._from_segment_list(PairMap(pairs).segments, tier)

    @staticmethod
    def _from_segment_list(segments: Sequence[Segment], tier: int) -> List[StemSegment]:
        out_segments: List[StemSegment] = []
        for segment in segments:
            if not segment:
                continue
            first = segment[0]
            last = segment[-1] if len(segment) > 1 else first
            start_5p, start_3p = first
            stop_5p, stop_3p = last
            pairs = tuple((int(i), int(j)) for i, j in segment)
            out_segments.append(StemSegment(int(start_5p), int(stop_5p), int(start_3p), int(stop_3p), tier, pairs))
        out_segments.sort(key=lambda segment: (segment.start_5p, segment.start_3p, segment.stop_5p, segment.stop_3p))
        return out_segments

    def _paired_positions(self) -> List[int]:
        return self._paired_positions_from_pairs(self.pairs)
