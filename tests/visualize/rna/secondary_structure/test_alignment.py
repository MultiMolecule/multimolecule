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

from multimolecule.visualize.rna import plot_alignment_arcs

from ._plots import assert_panel_title, strokes


def test_title() -> None:
    fig = plot_alignment_arcs(["(((....)))", "((......))"], ["GGGAAAUCCC", "GGGAAAUCCC"], title="Panel title")
    assert_panel_title(fig)
    plt.close(fig)


def test_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError):
        plot_alignment_arcs(["....", "..."], ["AAAA", "AAA"])


def test_rejects_row_count_mismatch() -> None:
    with pytest.raises(ValueError):
        plot_alignment_arcs(["....", "...."], ["AAAA"])


def test_with_gaps_and_conservation() -> None:
    sequences = ["GGGAAUCCC", "GG-AAUCCC", "GGGA-UCCC"]
    structures = ["(((...)))", "((....)).", "(((..)).)"]
    fig = plot_alignment_arcs(structures, sequences, show_conservation=True)
    assert sum(t.get_text() == "-" for t in fig.gca().texts) == 2
    plt.close(fig)


def test_accepts_dot_bracket_gap_columns() -> None:
    fig = plot_alignment_arcs(["(-)", "(.)"], ["AAA", "AAA"])
    arcs = [path for path, _ in strokes(fig.gca()) if path[:, 1].max() > 0]
    assert len(arcs) == 2
    for arc in arcs:
        np.testing.assert_allclose(sorted(arc[[0, -1], 0]), [0, 2])
    plt.close(fig)


def test_rejects_invalid_dot_bracket_symbols() -> None:
    with pytest.raises(ValueError):
        plot_alignment_arcs(["(?)"], ["AAA"])


def test_rejects_bad_height_scale() -> None:
    with pytest.raises(ValueError):
        plot_alignment_arcs(["...."], ["AAAA"], arc_height_scale=0.0)


def test_rejects_empty_structure_colors() -> None:
    with pytest.raises(ValueError):
        plot_alignment_arcs(["...."], ["AAAA"], structure_colors=[])


@pytest.mark.parametrize("palette", [list, iter])
def test_structure_colors_cycle(palette) -> None:
    fig = plot_alignment_arcs(["(...)", "(..).", ".(.)."], ["AAAAA"] * 3, structure_colors=palette(["red", "blue"]))
    colors = {tuple(sorted(path[[0, -1], 0].round().astype(int))): color for path, color in strokes(fig.gca())}
    assert colors[0, 4] == "#ff0000"
    assert colors[0, 3] == "#0000ff"
    assert colors[1, 3] == "#ff0000"
    plt.close(fig)


def test_conserved_columns_are_darker():
    fig = plot_alignment_arcs(["..."] * 3, ["AAU", "ACU", "AGU"], show_conservation=True)
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())
    ax = fig.gca()

    def brightness(column):
        # Compare the background around each base, excluding the arcs and legend.
        x, y = ax.transData.transform((column, -1.5)).round().astype(int)
        row = len(pixels) - y
        return np.median(pixels[row - 10 : row + 10, x - 10 : x + 10, :3].mean(axis=-1))

    assert brightness(0) < brightness(1)
    plt.close(fig)
