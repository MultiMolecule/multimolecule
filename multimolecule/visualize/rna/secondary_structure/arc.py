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

from typing import Any, Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from multimolecule.utils.rna.secondary_structure.notations import dot_bracket_to_pairs

from ..palettes import resolve_nucleotide_colors
from .comparison import _add_comparison_legend
from .probability import (
    _DEFAULT_MFE_PROBABILITY_ALPHA,
    _DEFAULT_MFE_PROBABILITY_COLOR,
    _DEFAULT_MFE_PROBABILITY_LINEWIDTH,
    _collect_probability_tracks,
)
from .tracks import (
    RegionTrack,
    Track,
    _collect_color_track,
    _collect_region_tracks,
    _collect_sequence_diff_track,
    _sequence_diff_mask,
)
from .utils import (
    _PANEL_TITLE_FONTSIZE,
    _PANEL_TITLE_Y,
    _add_panel_title,
    _add_track_legends,
    _arc_height_scale,
    _color_track_rgba,
    _comparison_pair_specs,
    _pair_tier_color_map,
    _primary_pair_set,
    _region_colors,
    _resolve_panel_axes,
    _resolve_show_bases,
    _structure_preflight,
)

_ARC_MIN_FIGURE_HEIGHT = 1.0
_REGION_LABEL_FONTSIZE = 7


def plot_arc_diagram(
    dot_bracket: str,
    sequence: str | None = None,
    *,
    ax: Axes | None = None,
    title: str | None = None,
    show_bases: bool | None = None,
    tracks: Sequence[Track] | None = None,
    reference_dot_bracket: str | None = None,
    comparison_style: str = "overlay",
    show_pseudoknot_tiers: bool = True,
    pair_color: str = "#2563eb",
    reference_pair_color: str = "#666666",
    backbone_color: str = "#404040",
    arc_height_scale: float = 1.0,
    base_font_size: float = 6.0,
    palette: str = "nature",
    base_colors: Mapping[str, str] | None = None,
) -> Figure:
    """
    Plot a dot-bracket RNA secondary structure as an arc diagram.

    Args:
        dot_bracket: Dot-bracket notation.
        sequence: RNA sequence. It is only used for optional base labels. Use ``None`` when sequence information is
            not available.
        ax: Optional matplotlib axes.
        title: Plot title.
        show_bases: Whether to render base labels. Defaults to true for structures up to 160 nt.
        tracks: Optional sequence of overlay tracks. [BaseValueTrack][] and
            [BaseCategoryTrack][] render as colored markers along the baseline;
            [RegionTrack][] renders as an x-range band with a label;
            [PairProbabilityTrack][] renders probability arcs; and
            [SequenceDiffTrack][] emphasizes changed base labels.
            [PairAnnotationTrack][] is ignored on arc diagrams.
        reference_dot_bracket: Optional reference dot-bracket. When provided, see
            ``comparison_style`` for how the comparison is drawn.
        comparison_style: ``"overlay"`` colors arcs as TP / FP / FN on a single set of arcs
            above the baseline. ``"dual"`` draws the predicted structure above and the reference
            below the baseline (R-chie idiom).
        show_pseudoknot_tiers: When ``True``, pairs from non-primary brackets are colored from
            [PSEUDOKNOT_TIER_COLORS][] so crossing tiers are visually distinguishable. When
            ``False`` every pair uses ``pair_color`` regardless of nesting tier.
        pair_color: Predicted-arc color (used when there is no reference, or in ``"dual"`` mode).
        reference_pair_color: Reference-arc color used in ``"dual"`` mode below the baseline.
        backbone_color: Backbone line color.
        arc_height_scale: Vertical scale for arc height. ``1.0`` gives classical semicircles.
            Values above 1.0 produce taller arcs; smaller values flatten arcs. The axes keep
            equal data-unit geometry, so this controls the rendered curvature directly.
        base_font_size: Font size for base labels.
        palette: Name from [NUCLEOTIDE_PALETTES][]. Base labels along the baseline are
            colored by nucleotide, matching [plot_planar_graph][] and [plot_circular_diagram][].
        base_colors: Optional per-base color overrides for label coloring. Forwarded to
            [resolve_nucleotide_colors][].

    Returns:
        The matplotlib figure containing the plot.

    Raises:
        ValueError: If ``dot_bracket`` is empty, ``sequence`` or ``reference_dot_bracket``
            length disagrees with ``dot_bracket``, ``comparison_style`` is not
            ``"overlay"`` or ``"dual"``, or ``arc_height_scale`` is not a positive
            number ``<= 2.0``.

    Examples:
        >>> from multimolecule.visualize.rna import plot_arc_diagram
        >>> fig = plot_arc_diagram("(((...)))", "GGGAAAUCC")
        >>> type(fig).__name__
        'Figure'
    """
    if comparison_style not in {"overlay", "dual"}:
        raise ValueError(f"comparison_style must be 'overlay' or 'dual'; got {comparison_style!r}.")

    length, pairs = _structure_preflight(dot_bracket, sequence, reference_dot_bracket)
    is_dual = reference_dot_bracket is not None and comparison_style == "dual"
    probability_tracks = _collect_probability_tracks(tracks, length, haze_alpha=0.14)
    height_scale = _arc_height_scale(arc_height_scale)
    fig_height = 5.2 if is_dual else 3.2
    show_bases = _resolve_show_bases(sequence, show_bases, length, max_length=160)
    fig_width = min(14.0, max(7.0, length / 32, length * base_font_size / 72 if show_bases else 0))
    fig, ax, created_ax = _resolve_panel_axes(ax, figsize=(fig_width, fig_height))

    ax.plot([0, length - 1], [0, 0], color=backbone_color, linewidth=1.0, zorder=2)

    color_source = _collect_color_track(tracks, length)
    rgba, color_scale = _color_track_rgba(color_source)
    if rgba is not None:
        ax.scatter(np.arange(length), np.zeros(length), s=16, c=rgba, edgecolors="none", zorder=3)

    diff_track = _collect_sequence_diff_track(tracks)
    diff_mask = _sequence_diff_mask(diff_track, sequence, length)

    if show_bases:
        assert sequence is not None
        label_colors = resolve_nucleotide_colors(palette, base_colors)
        for index, base in enumerate(sequence[:length]):
            base_upper = base.upper()
            if diff_track is not None and diff_mask[index]:
                color = diff_track.highlight_color
            else:
                color = label_colors.get(base_upper, label_colors["N"])
            weight = "bold" if (diff_track is not None and diff_track.bold_label and diff_mask[index]) else "normal"
            ax.text(
                index,
                -0.12,
                base_upper,
                ha="center",
                va="top",
                fontsize=base_font_size,
                color=color,
                fontweight=weight,
            )
    elif length > 1:
        ax.text(0, -0.12, "5'", ha="left", va="top", fontsize=8)
        ax.text(length - 1, -0.12, "3'", ha="right", va="top", fontsize=8)

    max_top = 0.0
    ref_specs: list[ArcSpec] = []
    for layer in probability_tracks:
        for band in (layer.haze, layer.pairs):
            max_top = max(max_top, _draw_arc_collection(ax, band, sign=1, height_scale=height_scale))

    if reference_dot_bracket is None and not probability_tracks:
        pair_tier_colors = _pair_tier_color_map(
            pairs, _primary_pair_set(dot_bracket, pairs), pair_color, show_pseudoknot_tiers
        )
        specs = [(i, j, pair_tier_colors[i, j], 1.15, 0.82, "-") for i, j in pairs.tolist()]
    elif reference_dot_bracket is None:
        # Probability arcs are the main rendering; draw MFE arcs as a quiet reference layer.
        specs = [
            (
                i,
                j,
                _DEFAULT_MFE_PROBABILITY_COLOR,
                _DEFAULT_MFE_PROBABILITY_LINEWIDTH,
                _DEFAULT_MFE_PROBABILITY_ALPHA,
                "-",
            )
            for i, j in pairs.tolist()
        ]
    elif comparison_style == "overlay":
        specs = _comparison_pair_specs(
            dot_bracket,
            reference_dot_bracket,
            fn_linewidth=1.0,
            tp_linewidth=1.2,
            fn_alpha=0.72,
            tp_alpha=0.9,
        )
    else:
        specs = [(i, j, pair_color, 1.15, 0.82, "-") for i, j in pairs.tolist()]
        ref_pairs = dot_bracket_to_pairs(reference_dot_bracket)
        ref_specs = [(i, j, reference_pair_color, 1.15, 0.82, "-") for i, j in ref_pairs.tolist()]
    max_top = max(max_top, _draw_arc_collection(ax, specs, sign=1, height_scale=height_scale))
    max_bottom = _draw_arc_collection(ax, ref_specs, sign=-1, height_scale=height_scale)

    # Convert text line heights from points to base spacings along the backbone.
    ax.set_xlim(-0.5, length - 0.5)
    line_spacing = 1.2
    padding = 2
    point = length * fig.dpi / (72 * ax.bbox.width)
    label_size = base_font_size if show_bases else 8
    y_min = min(-0.35, -0.12 - line_spacing * label_size * point)
    if is_dual:
        y_max = max(max_top, max_bottom, -y_min)
        y_min = -y_max
    else:
        y_max = max(max_top, 0.1)

    region_tracks = _collect_region_tracks(tracks, length)
    region_height = 0.0
    if any(label for track in region_tracks if track.show_labels for _, _, label in track.regions):
        region_height = line_spacing * _REGION_LABEL_FONTSIZE + 2 * padding
    title_height = line_spacing * _PANEL_TITLE_FONTSIZE * (title.count("\n") + 1) + padding if title else 0
    title_y = _PANEL_TITLE_Y if title else 1
    if not created_ax:
        # With equal aspect the available height can limit the scale.
        height = ax.bbox.height * 72 / fig.dpi * title_y - title_height - region_height
        point = max(point, (y_max - y_min) / height)
    _arc_render_regions(ax, region_tracks, y_min - padding * point)
    y_min -= region_height * point
    y_span = (y_max - y_min + title_height * point) / title_y
    ax.set_ylim(y_min, y_min + y_span)
    preserve_equal_aspect = True
    if created_ax:
        raw_fig_height = fig_width * y_span / length
        fig_height = max(_ARC_MIN_FIGURE_HEIGHT, raw_fig_height)
        preserve_equal_aspect = raw_fig_height >= _ARC_MIN_FIGURE_HEIGHT
        fig.set_size_inches(fig_width, fig_height, forward=True)
    ax.set_aspect("equal" if preserve_equal_aspect else "auto", adjustable="box")
    ax.axis("off")
    if reference_dot_bracket is not None and comparison_style == "overlay":
        _add_comparison_legend(ax)
    _add_track_legends(fig, ax, color_source, color_scale, probability_tracks, created_ax=created_ax)
    _add_panel_title(ax, title)
    return fig


def _arc_render_regions(ax: Axes, region_tracks: list[RegionTrack], label_y: float) -> None:
    offset = 0
    for track in region_tracks:
        colors = _region_colors(track, offset=offset)
        for (start, stop, label), color in zip(track.regions, colors):
            start_x = start - 0.5
            stop_x = stop + 0.5
            ax.axvspan(start_x, stop_x, ymin=0.0, ymax=0.04, color=color, alpha=track.alpha, zorder=1)
            if track.show_labels and label:
                ax.text(
                    (start_x + stop_x) / 2,
                    label_y,
                    label,
                    color=color,
                    fontsize=_REGION_LABEL_FONTSIZE,
                    fontweight="bold",
                    ha="center",
                    va="top",
                    zorder=5,
                )
        offset += len(track.regions)


ArcSpec = tuple[int, int, Any, float, float, str]


def _arc_segment(i: int, j: int, *, sign: int, height_scale: float) -> tuple[np.ndarray, float]:
    center = (i + j) / 2
    radius = (j - i) / 2
    height = radius * height_scale
    theta = np.linspace(0, np.pi, 100)
    xs = center + radius * np.cos(theta)
    ys = sign * height * np.sin(theta)
    return np.column_stack((xs, ys)), float(height)


def _draw_arc_collection(
    ax: Axes,
    specs: Sequence[ArcSpec],
    *,
    sign: int,
    height_scale: float,
    zorder: float = 3,
) -> float:
    if not specs:
        return 0.0

    max_height = 0.0
    by_style: dict[str, tuple[list[np.ndarray], list[Any], list[float]]] = {}
    for i, j, color, linewidth, alpha, linestyle in specs:
        segment, height = _arc_segment(i, j, sign=sign, height_scale=height_scale)
        max_height = max(max_height, height)
        segments, colors, linewidths = by_style.setdefault(linestyle, ([], [], []))
        segments.append(segment)
        colors.append(to_rgba(color, alpha=alpha))
        linewidths.append(linewidth)

    for linestyle, (segments, colors, linewidths) in by_style.items():
        ax.add_collection(
            LineCollection(
                segments,
                colors=colors,
                linewidths=linewidths,
                linestyles=linestyle,
                zorder=zorder,
            )
        )
    return max_height
