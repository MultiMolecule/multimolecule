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

import matplotlib.pyplot as plt
import pytest
from matplotlib.colors import to_hex

from multimolecule.visualize.rna import PSEUDOKNOT_TIER_COLORS, RegionTrack, plot_arc_diagram

from ._plots import StructurePlotTests, strokes


class TestArcDiagram(StructurePlotTests):
    plot = staticmethod(plot_arc_diagram)


@pytest.mark.parametrize(
    "structure, sequence, title",
    [("." * 100, "ACGU" * 25, "Panel title"), ("(((...)))", "GGGAAACCC", "Prediction\nSecondary Structure")],
)
def test_title_clearance(structure, sequence, title):
    fig = plot_arc_diagram(structure, sequence, title=title)
    fig.canvas.draw()
    ax = fig.gca()
    label = next(t for t in ax.texts if t.get_text() == title)
    assert label.get_window_extent().y0 > ax.transData.transform_bbox(ax.dataLim).y1
    plt.close(fig)


@pytest.mark.parametrize("dual", [False, True])
def test_region_labels(nested_structure, dual):
    sequence, structure = nested_structure
    track = RegionTrack.from_topology(structure, loop_kinds=("hairpin",))
    fig = plot_arc_diagram(
        structure, sequence, tracks=[track], reference_dot_bracket=structure if dual else None, comparison_style="dual"
    )
    fig.canvas.draw()
    ax = fig.gca()
    bases = [t.get_window_extent() for t in ax.texts if t.get_text() in sequence]
    hairpins = [t.get_window_extent() for t in ax.texts if t.get_text() == "Hairpin"]
    assert min(box.y0 for box in hairpins) >= ax.bbox.y0
    assert max(box.y1 for box in hairpins) <= min(box.y0 for box in bases)
    assert max(box.y1 for box in hairpins) <= ax.transData.transform_bbox(ax.dataLim).y0
    plt.close(fig)


@pytest.mark.parametrize("style, reference_sign", [("overlay", 1), ("dual", -1)])
def test_comparison_arcs(style, reference_sign):
    fig = plot_arc_diagram("(...).....", reference_dot_bracket=".....(...)", comparison_style=style)
    heights = {round(path[:, 0].min()): path[:, 1].mean() for path, _ in strokes(fig.gca()) if path[:, 1].any()}
    assert heights[0] > 0
    assert heights[5] * reference_sign > 0
    plt.close(fig)


def test_rejects_unknown_comparison_style(nested_structure) -> None:
    seq, dbn = nested_structure
    with pytest.raises(ValueError):
        plot_arc_diagram(dbn, seq, reference_dot_bracket=dbn, comparison_style="???")


def test_dual_mode_rejects_reference_length_mismatch(nested_structure) -> None:
    seq, dbn = nested_structure
    with pytest.raises(ValueError):
        plot_arc_diagram(dbn, seq, reference_dot_bracket=dbn + ".", comparison_style="dual")


def test_arc_height_scale() -> None:
    fig = plot_arc_diagram("(...)", arc_height_scale=1.5)
    height = max(path[:, 1].max() for path, _ in strokes(fig.gca()))
    assert height == pytest.approx(3.0, rel=0.001)
    plt.close(fig)


def test_rejects_zero_height_scale(nested_structure) -> None:
    seq, dbn = nested_structure
    with pytest.raises(ValueError):
        plot_arc_diagram(dbn, seq, arc_height_scale=0.0)


def test_palette_colors_base_labels() -> None:
    """Arc-diagram base labels are colored by nucleotide — matches planar / circular defaults."""
    fig = plot_arc_diagram("(..)", "ACGU")
    label_colors = {to_hex(t.get_color()) for t in fig.axes[0].texts if t.get_text() in set("ACGU")}
    assert "#000000" not in label_colors
    assert len(label_colors) >= 2
    plt.close(fig)


def test_base_color_overrides_apply_with_default_palette() -> None:
    fig = plot_arc_diagram("....", "AAAA", base_colors={"A": "#ff0000"})
    label_colors = {to_hex(t.get_color()) for t in fig.axes[0].texts if t.get_text() == "A"}
    assert label_colors == {"#ff0000"}
    plt.close(fig)


def test_primary_bracket_color():
    fig = plot_arc_diagram("[(])", pair_color="#111111")
    colors = {tuple(sorted(path[[0, -1], 0].round().astype(int))): color for path, color in strokes(fig.gca())}
    assert colors[1, 3] == "#111111"
    assert colors[0, 2] == PSEUDOKNOT_TIER_COLORS[0]
    plt.close(fig)
