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
import numpy as np
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from multimolecule.visualize.rna import PAIR_COMPARISON_COLORS, plot_planar_graph

from ._plots import StructurePlotTests, strokes


class TestPlanarGraph(StructurePlotTests):
    plot = staticmethod(plot_planar_graph)


def test_rejects_empty_dot_bracket() -> None:
    with pytest.raises(ValueError):
        plot_planar_graph("", "")


def test_g4_motifs_render() -> None:
    sequence = "GGGTTGGGTTGGGTTGGG"
    dot_bracket = "." * len(sequence)
    motif = [[0, 1, 2], [5, 6, 7], [10, 11, 12], [15, 16, 17]]
    fig = plot_planar_graph(dot_bracket, sequence, g4_motifs=[motif], g4_color="#123456")
    assert "#123456" in {color for _, color in strokes(fig.gca())}
    assert isinstance(fig, Figure)
    plt.close(fig)


def test_g4_motifs_reject_wrong_tract_count() -> None:
    with pytest.raises(ValueError):
        plot_planar_graph("." * 7, "GGGAGGG", g4_motifs=[[[0, 1, 2], [4, 5, 6]]])


def test_g4_motifs_reject_out_of_bounds() -> None:
    with pytest.raises(ValueError):
        plot_planar_graph("." * 7, "GGGAGGG", g4_motifs=[[[0, 1, 99], [2], [3], [4]]])


@pytest.mark.parametrize("sequence, expected", [("CGGCG", False), ("CGGCA", True)])
def test_marks_noncanonical_pairs(sequence, expected) -> None:
    # Only the outer pair changes from C-G to C-A.
    fig = plot_planar_graph("((.))", sequence, show_noncanonical_pairs=True, noncanonical_marker_color="#ff00ff")
    fig.canvas.draw()
    red, green, blue, _ = np.asarray(fig.canvas.buffer_rgba()).transpose(2, 0, 1)
    assert np.any((red > 220) & (green < 80) & (blue > 220)) == expected
    plt.close(fig)


def test_rejects_noncanonical_markers_without_sequence(nested_structure) -> None:
    _, dbn = nested_structure
    with pytest.raises(ValueError):
        plot_planar_graph(dbn, show_noncanonical_pairs=True)


def test_with_reference_adds_legend(nested_structure, nested_reference) -> None:
    seq, dbn = nested_structure
    fig = plot_planar_graph(dbn, seq, reference_dot_bracket=nested_reference)
    assert any(ax.get_legend() is not None for ax in fig.axes)
    plt.close(fig)


def test_comparison_uses_documented_pair_colors() -> None:
    """TP/FP/FN pair lines must render in ``PAIR_COMPARISON_COLORS`` — a documented contract."""
    # predicted=(((...))), reference=((.....)) → TP={(0,8),(1,7)}, FP={(2,6)}, FN={}.
    fig = plot_planar_graph("(((...)))", "GGGAAAUCC", reference_dot_bracket="((.....))")
    rendered = {color for _, color in strokes(fig.axes[0])}
    assert to_hex(PAIR_COMPARISON_COLORS["true_positive"]) in rendered
    assert to_hex(PAIR_COMPARISON_COLORS["false_positive"]) in rendered
    plt.close(fig)

    # FN-only: predicted misses a pair that reference has.
    fig = plot_planar_graph("((......))", "GGGAAAAUCC", reference_dot_bracket="(((....)))")
    rendered = {color for _, color in strokes(fig.axes[0])}
    assert to_hex(PAIR_COMPARISON_COLORS["false_negative"]) in rendered
    plt.close(fig)
