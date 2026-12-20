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

from itertools import cycle

import matplotlib.pyplot as plt
import pytest
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex
from matplotlib.legend import Legend
from matplotlib.text import Text

from multimolecule.visualize.rna import PSEUDOKNOT_TIER_COLORS, BaseCategoryTrack


def strokes(ax):
    """Yield paths with their display colors, whether drawn separately or batched."""
    for line in ax.lines:
        if line.get_visible():
            yield line.get_xydata(), to_hex(line.get_color())
    for lines in ax.collections:
        if isinstance(lines, LineCollection) and lines.get_visible():
            for segment, color in zip(lines.get_segments(), cycle(lines.get_colors())):
                yield segment, to_hex(color)


def assert_panel_title(fig):
    fig.canvas.draw()
    ax = fig.gca()
    (title,) = (t for t in ax.findobj(Text) if t.get_visible() and t.get_text() == "Panel title")
    assert ax.bbox.contains(*title.get_window_extent().get_points().mean(axis=0))


class StructurePlotTests:
    @pytest.mark.parametrize("with_sequence", [True, False])
    def test_structure(self, nested_structure, with_sequence):
        seq, dbn = nested_structure
        fig = self.plot(dbn, seq, title="Panel title") if with_sequence else self.plot(dbn)
        assert any(path.size for path, _ in strokes(fig.gca()))
        if with_sequence:
            assert_panel_title(fig)
        plt.close(fig)

    def test_sequence_length_mismatch(self, nested_structure):
        _, dbn = nested_structure
        with pytest.raises(ValueError):
            self.plot(dbn, "ACGU")

    def test_reference_length_mismatch(self, nested_structure):
        seq, dbn = nested_structure
        with pytest.raises(ValueError):
            self.plot(dbn, seq, reference_dot_bracket=dbn + ".")

    def test_comparison_and_category_legends(self, nested_structure, nested_reference):
        seq, dbn = nested_structure
        track = BaseCategoryTrack(["stem"] * len(dbn))
        fig = self.plot(dbn, seq, reference_dot_bracket=nested_reference, tracks=[track])
        labels = {t.get_text() for legend in fig.findobj(Legend) if legend.get_visible() for t in legend.get_texts()}
        assert {"TP", "FP", "FN", "stem"} <= labels
        plt.close(fig)

    @pytest.mark.parametrize("show", [True, False])
    def test_pseudoknot_tiers(self, pseudoknot_structure, show):
        seq, dbn = pseudoknot_structure
        fig = self.plot(dbn, seq, show_pseudoknot_tiers=show)
        colors = {color for _, color in strokes(fig.gca())}
        assert (PSEUDOKNOT_TIER_COLORS[0] in colors) == show
        plt.close(fig)
