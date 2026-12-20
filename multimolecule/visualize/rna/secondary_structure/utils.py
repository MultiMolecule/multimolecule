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

from typing import Mapping, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

from multimolecule.utils.rna.secondary_structure import pseudoknot_tiers
from multimolecule.utils.rna.secondary_structure.notations import dot_bracket_to_pairs

from ..palettes import LOOP_TYPE_PALETTE, PAIR_COMPARISON_COLORS, PSEUDOKNOT_TIER_COLORS
from .comparison import compare_secondary_structures
from .layout import _primary_layout_pairs
from .probability import _ProbabilityLayer
from .tracks import BaseCategoryTrack, BaseValueTrack, ColorTrack, RegionTrack

Category = Union[str, int]
Pair = tuple[int, int]

_DEFAULT_REGION_PALETTE = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)
_PANEL_TITLE_X = 0.5
_PANEL_TITLE_Y = 0.99
_PANEL_TITLE_FONTSIZE = 12
_PANEL_TITLE_COLOR = "#111111"
_PANEL_TITLE_ZORDER = 10
_LW_EDGE_TO_MARKER: dict[str, str] = {"WC": "o", "H": "s", "S": "^"}


def _create_panel_axes(*, figsize: tuple[float, float]):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    return fig, ax


def _fill_panel_axes(ax: Axes) -> None:
    ax.set_position((0.0, 0.0, 1.0, 1.0))


def _add_panel_title(ax: Axes, title: str | None) -> None:
    if title:
        ax.text(
            _PANEL_TITLE_X,
            _PANEL_TITLE_Y,
            title,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=_PANEL_TITLE_FONTSIZE,
            color=_PANEL_TITLE_COLOR,
            zorder=_PANEL_TITLE_ZORDER,
        )


def _default_bead_size(length: int) -> float:
    if length <= 80:
        return 24.0
    if length <= 180:
        return 18.0
    if length <= 240:
        return 12.0
    if length <= 500:
        return 8.0
    return 6.0


def _default_structure_figsize(length: int) -> float:
    if length <= 180:
        return 5.0
    if length <= 400:
        return 6.5
    return 7.5


def _add_colorbars(fig: Figure, ax: Axes, scales: Sequence[tuple[ScalarMappable, str]], *, created_ax: bool) -> None:
    """Keep scales on the parent axes so clearing a panel clears its scales too."""
    if not scales:
        return
    if created_ax:
        fig.set_figheight(fig.get_figheight() + 0.5)
        bottom = 0.5 / fig.get_figheight()
        ax.set_position((0.0, bottom, 1.0, 1.0 - bottom))
        transform = blended_transform_factory(ax.transAxes, fig.dpi_scale_trans + ScaledTranslation(0, 0, ax.transAxes))
    for index, (scale, name) in enumerate(scales):
        if created_ax:
            left = (index + 0.1) / len(scales)
            cax = ax.inset_axes([left, -0.16, 0.8 / len(scales), 0.08], transform=transform)
            bar = fig.colorbar(scale, cax=cax, orientation="horizontal")
        else:
            cax = ax.inset_axes([1.01 + 0.2 * index, 0.15, 0.025, 0.7])
            bar = fig.colorbar(scale, cax=cax)
        bar.ax.tick_params(labelsize=8, pad=1, length=2)
        bar.set_label(name, fontsize=8, labelpad=1)


def _check_sequence_length(sequence: str | None, length: int, *, target: str = "structure") -> None:
    if sequence is not None and len(sequence) != length:
        raise ValueError(f"sequence length {len(sequence)} != {target} length {length}.")


def _check_reference_dot_bracket_length(reference_dot_bracket: str | None, length: int) -> None:
    if reference_dot_bracket is not None and len(reference_dot_bracket) != length:
        raise ValueError(f"reference_dot_bracket length {len(reference_dot_bracket)} != dot_bracket length {length}.")


def _arc_height_scale(arc_height_scale: float) -> float:
    value = float(arc_height_scale)
    if not np.isfinite(value) or value <= 0.0 or value > 2.0:
        raise ValueError("arc_height_scale must be a positive number <= 2.0.")
    return value


def _resolve_show_bases(sequence: str | None, show_bases: bool | None, length: int, *, max_length: int) -> bool:
    if show_bases is None:
        return sequence is not None and length <= max_length
    if show_bases and sequence is None:
        raise ValueError("sequence is required when show_bases=True.")
    return show_bases


def _value_track_rgba(track: BaseValueTrack) -> tuple[np.ndarray, ScalarMappable]:
    """Resolve a [BaseValueTrack][] to an Nx4 RGBA array and a ScalarMappable for colorbars."""
    values = track.values_array()
    finite = np.isfinite(values)
    finite_values = values[finite]
    if finite_values.size:
        data_min = float(finite_values.min())
        data_max = float(finite_values.max())
    else:
        data_min, data_max = 0.0, 1.0
    vmin = track.vmin if track.vmin is not None else data_min
    vmax = track.vmax if track.vmax is not None else data_max
    if vmax <= vmin:
        # Avoid a degenerate Normalize range (matplotlib divides by vmax - vmin).
        vmax = vmin + 1e-9
    norm = Normalize(vmin=vmin, vmax=vmax)
    mappable = ScalarMappable(norm=norm, cmap=colormaps[track.cmap])
    rgba = mappable.to_rgba(np.where(finite, values, vmin))
    rgba[~finite] = (0.65, 0.65, 0.65, 1.0)
    return rgba, mappable


def _category_palette(track: BaseCategoryTrack) -> dict[Category, str]:
    """Return a category -> color mapping, falling back to LOOP_TYPE_PALETTE + cycle defaults."""
    if track.palette is not None:
        return dict(track.palette)
    palette: dict[Category, str] = {}
    fallback_index = 0
    for category in dict.fromkeys(track.categories):
        key = category.lower() if isinstance(category, str) else category
        if isinstance(key, str) and key in LOOP_TYPE_PALETTE:
            palette[category] = LOOP_TYPE_PALETTE[key]
        else:
            palette[category] = _DEFAULT_REGION_PALETTE[fallback_index % len(_DEFAULT_REGION_PALETTE)]
            fallback_index += 1
    return palette


def _color_track_rgba(
    track: ColorTrack | None,
) -> tuple[np.ndarray | None, ScalarMappable | dict[Category, str] | None]:
    """Return per-base colors and the corresponding scale for the legend."""
    if track is None:
        return None, None
    if isinstance(track, BaseValueTrack):
        rgba, mappable = _value_track_rgba(track)
        return rgba, mappable if track.show_colorbar else None
    palette = _category_palette(track)
    rgba = np.asarray([to_rgba(palette.get(category, "#999999")) for category in track.categories])
    return rgba, palette if track.show_legend else None


def _resolve_bead_colors(
    sequence: str | None,
    length: int,
    palette_colors: Mapping[str, str],
    rgba: np.ndarray | None,
) -> list[str] | np.ndarray:
    if rgba is not None:
        return rgba
    if sequence is None:
        return [palette_colors["N"]] * length
    return [palette_colors.get(base.upper(), palette_colors["N"]) for base in sequence]


def _add_track_legends(
    fig: Figure,
    ax: Axes,
    color_track: ColorTrack | None,
    scale: ScalarMappable | dict[Category, str] | None,
    probability_tracks: Sequence[_ProbabilityLayer],
    *,
    created_ax: bool,
) -> None:
    scales = []
    if color_track is not None and isinstance(scale, ScalarMappable):
        scales.append((scale, color_track.name))
    if probability_tracks:
        track = probability_tracks[-1]
        scales.append((ScalarMappable(norm=Normalize(0, 1), cmap=track.cmap), track.name))
    _add_colorbars(fig, ax, scales, created_ax=created_ax)
    if color_track is None or not isinstance(scale, dict):
        return

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            markersize=6,
            markerfacecolor=color,
            markeredgecolor="#333333",
            linestyle="",
            label=str(label),
        )
        for label, color in scale.items()
    ]
    if handles:
        previous_legend = ax.get_legend()
        ax.legend(
            handles=handles,
            title=color_track.name,
            loc="upper right",
            frameon=False,
            fontsize=7,
            title_fontsize=8,
            handlelength=1.0,
        )
        if previous_legend is not None:
            ax.add_artist(previous_legend)


def _region_colors(track: RegionTrack, offset: int = 0) -> list[str]:
    if isinstance(track.colors, str):
        return [track.colors] * len(track.regions)
    if track.colors is None:
        return [_DEFAULT_REGION_PALETTE[(offset + i) % len(_DEFAULT_REGION_PALETTE)] for i in range(len(track.regions))]
    colors_list = list(track.colors)
    if not colors_list:
        return [_DEFAULT_REGION_PALETTE[(offset + i) % len(_DEFAULT_REGION_PALETTE)] for i in range(len(track.regions))]
    return [colors_list[i % len(colors_list)] for i in range(len(track.regions))]


def _pair_tier_color_map(
    pairs: np.ndarray,
    layout_pair_set: set[Pair],
    default_color: str,
    show_pseudoknot_tiers: bool,
) -> dict[Pair, str]:
    colors = {(i, j): default_color for i, j in pairs.tolist()}
    if not show_pseudoknot_tiers:
        return colors

    secondary = [pair for pair in colors if pair not in layout_pair_set]
    if secondary:
        for index, tier in enumerate(pseudoknot_tiers(np.asarray(secondary, dtype=int))):
            color = PSEUDOKNOT_TIER_COLORS[index % len(PSEUDOKNOT_TIER_COLORS)]
            for i, j in tier.tolist():
                colors[i, j] = color
    return colors


def _primary_pair_set(dot_bracket: str, pairs: np.ndarray) -> set[Pair]:
    return {(i, j) for i, j in _primary_layout_pairs(dot_bracket, pairs).tolist()}


def _structure_preflight(
    dot_bracket: str,
    sequence: str | None,
    reference_dot_bracket: str | None,
) -> tuple[int, np.ndarray]:
    """Validate dot-bracket inputs and return ``(length, pairs)``. Common entry guard for plot_* functions."""
    if len(dot_bracket) == 0:
        raise ValueError("dot_bracket is empty.")
    length = len(dot_bracket)
    _check_sequence_length(sequence, length)
    _check_reference_dot_bracket_length(reference_dot_bracket, length)
    return length, dot_bracket_to_pairs(dot_bracket)


def _resolve_panel_axes(ax: Axes | None, *, figsize: tuple[float, float]) -> tuple[Figure, Axes, bool]:
    """Resolve the (fig, ax, created_ax) triple shared by every plot_* entry point."""
    if ax is None:
        fig, ax = _create_panel_axes(figsize=figsize)
        return fig, ax, True
    return ax.figure, ax, False


def _comparison_pair_specs(
    dot_bracket: str,
    reference_dot_bracket: str,
    *,
    fn_linewidth: float,
    tp_linewidth: float,
    fn_alpha: float,
    tp_alpha: float,
) -> list[tuple[int, int, str, float, float, str]]:
    """Build pair specs colored by TP/FP/FN classification for an overlay comparison rendering.

    FN pairs are dashed; TP and FP are solid. Per-renderer width/alpha are exposed so the
    three orchestrators can keep their visual tuning while sharing the loop body.
    """
    comparison = compare_secondary_structures(dot_bracket, reference_dot_bracket)
    specs: list[tuple[int, int, str, float, float, str]] = [
        (i, j, PAIR_COMPARISON_COLORS["false_negative"], fn_linewidth, fn_alpha, "--")
        for i, j in comparison["false_negative_pairs"]
    ]
    specs += [
        (i, j, PAIR_COMPARISON_COLORS["true_positive"], tp_linewidth, tp_alpha, "-")
        for i, j in comparison["true_positive_pairs"]
    ]
    specs += [
        (i, j, PAIR_COMPARISON_COLORS["false_positive"], tp_linewidth, tp_alpha, "-")
        for i, j in comparison["false_positive_pairs"]
    ]
    return specs


def _draw_lw_glyphs(
    ax: Axes,
    *,
    points: Sequence[tuple[float, float]],
    edge: str,
    orientation: str,
    size: float,
    color: str,
) -> None:
    """Render Leontis-Westhof edge glyphs. cis pairs use a filled marker; trans pairs use an open marker."""
    if not points:
        return
    marker = _LW_EDGE_TO_MARKER[edge]
    face = color if orientation == "cis" else "white"
    xy = np.asarray(points, dtype=float)
    ax.scatter(
        xy[:, 0],
        xy[:, 1],
        s=size,
        marker=marker,
        facecolors=face,
        edgecolors=color,
        linewidths=0.9,
        zorder=4,
    )
