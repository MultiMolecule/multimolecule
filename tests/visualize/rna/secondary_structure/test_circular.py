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

from multimolecule.visualize.rna import PSEUDOKNOT_TIER_COLORS, BaseCategoryTrack, RegionTrack, plot_circular_diagram

from ._plots import StructurePlotTests, strokes


class TestCircularDiagram(StructurePlotTests):
    plot = staticmethod(plot_circular_diagram)


def test_single_base_region() -> None:
    track = RegionTrack([(1, 1, "")], colors="magenta", alpha=1)
    fig = plot_circular_diagram("....", tracks=[track], show_ends=False)
    fig.canvas.draw()
    red, green, blue, _ = np.asarray(fig.canvas.buffer_rgba()).transpose(2, 0, 1)
    rows, columns = np.nonzero((red > 220) & (green < 40) & (blue > 220))
    # Base 1 is on the right. Its region covers the quarter circle centered on that base.
    angles = np.arctan2(red.shape[0] / 2 - rows, columns - red.shape[1] / 2)
    np.testing.assert_allclose([angles.min(), angles.max()], [-np.pi / 4, np.pi / 4], atol=0.03)
    plt.close(fig)


def test_region_preserves_categories():
    categories = BaseCategoryTrack(["X"] * 4, palette={"X": "lime"}, show_legend=False)
    region = RegionTrack([(0, 2, "")], colors="magenta", alpha=1)
    fig = plot_circular_diagram("....", tracks=[categories, region], show_ends=False, bead_size=0)
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3]

    def radii(color):
        rows, cols = np.nonzero(np.all(pixels == color, axis=-1))
        return np.hypot(rows - pixels.shape[0] / 2, cols - pixels.shape[1] / 2)

    assert radii([0, 255, 0]).max() < radii([255, 0, 255]).min()
    plt.close(fig)


def test_shows_5_prime_3_prime_by_default(nested_structure) -> None:
    seq, dbn = nested_structure
    fig = plot_circular_diagram(dbn, seq)
    labels = {t.get_text(): t for t in fig.axes[0].texts}
    assert "5'" in labels
    assert "3'" in labels
    plt.close(fig)


def test_hides_end_labels_when_show_ends_false(nested_structure) -> None:
    seq, dbn = nested_structure
    fig = plot_circular_diagram(dbn, seq, show_ends=False)
    texts = {t.get_text() for t in fig.axes[0].texts}
    assert "5'" not in texts
    assert "3'" not in texts
    plt.close(fig)


def test_mfe_pair_color_override(nested_structure) -> None:
    from multimolecule.visualize.rna import PairProbabilityTrack

    seq, dbn = nested_structure
    matrix = np.zeros((len(dbn), len(dbn)))
    fig = plot_circular_diagram(
        dbn,
        seq,
        tracks=[PairProbabilityTrack(matrix=matrix, threshold=0.5)],
        mfe_pair_color="#123456",
    )
    rendered = {color for _, color in strokes(fig.axes[0])}
    assert "#123456" in rendered
    plt.close(fig)


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0, "auto"])
def test_chord_curvature(nested_structure, value):
    seq, dbn = nested_structure
    fig = plot_circular_diagram(dbn, seq, chord_curvature=value)
    plt.close(fig)


def test_primary_bracket_color():
    fig = plot_circular_diagram("[(])", pair_color="#111111")
    colors = [color for _, color in strokes(fig.gca())]
    assert colors.count("#111111") == 1
    assert colors.count(PSEUDOKNOT_TIER_COLORS[0]) == 1
    plt.close(fig)


def test_plain_pair_color():
    fig = plot_circular_diagram("((..[[..))..]]", pair_color="#111111", show_pseudoknot_tiers=False)
    colors = [color for _, color in strokes(fig.gca())]
    assert colors.count("#111111") == 4
    assert PSEUDOKNOT_TIER_COLORS[0] not in colors
    plt.close(fig)
