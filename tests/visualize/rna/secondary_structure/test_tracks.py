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
from matplotlib.axes import Axes
from matplotlib.colors import to_hex, to_rgb

from multimolecule.visualize.rna import (
    STRUCTURAL_CLASS_PALETTE,
    BaseCategoryTrack,
    BaseValueTrack,
    LeontisWesthof,
    PairAnnotationTrack,
    PairProbabilityTrack,
    RegionTrack,
    SequenceDiffTrack,
    plot_arc_diagram,
    plot_circular_diagram,
    plot_contact_map,
    plot_planar_graph,
)

from ._plots import strokes

STRUCTURE_PLOTS = [
    pytest.param(plot_planar_graph, id="planar"),
    pytest.param(plot_arc_diagram, id="arc"),
    pytest.param(plot_circular_diagram, id="circular"),
]


def rendered_rgb(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3]


def scales(fig):
    return {ax.get_xlabel() or ax.get_ylabel(): ax for ax in fig.findobj(Axes) if ax.get_visible()}


def assert_color_visible(pixels, color):
    rgb = np.round(np.array(to_rgb(color)) * 255)
    assert np.any(np.all(np.abs(pixels - rgb) <= 1, axis=-1)), color


@pytest.mark.parametrize("plot", STRUCTURE_PLOTS)
class TestStructureTracks:
    @pytest.mark.parametrize("show_colorbar", [True, False])
    def test_value_colors(self, plot, show_colorbar):
        track = BaseValueTrack([2, 3, 4, 6], cmap="viridis", show_colorbar=show_colorbar)
        fig = plot("....", tracks=[track])
        fig.canvas.draw()
        assert (track.name in scales(fig)) == show_colorbar
        if show_colorbar:
            bounds = scales(fig)[track.name].get_tightbbox(fig.canvas.get_renderer())
            assert all(fig.bbox.contains(*point) for point in bounds.get_points())
        pixels = np.asarray(fig.canvas.copy_from_bbox(fig.gca().bbox))[..., :3]
        for fraction in (0.0, 0.25, 0.5, 1.0):
            assert_color_visible(pixels, plt.get_cmap("viridis")(fraction))
        plt.close(fig)

    def test_rejects_value_length(self, plot):
        with pytest.raises(ValueError):
            plot("....", tracks=[BaseValueTrack([0.0, 1.0])])

    def test_last_color_track_wins(self, plot):
        track = BaseCategoryTrack(["X", "Y", "X", "Y"], palette={"X": "lime", "Y": "magenta"}, show_legend=False)
        fig = plot("....", tracks=[BaseValueTrack([1.0] * 4), track])
        pixels = rendered_rgb(fig)
        assert_color_visible(pixels, "lime")
        assert_color_visible(pixels, "magenta")
        plt.close(fig)

    def test_tracks_stack(self, plot):
        tracks = [
            BaseValueTrack([0.0, 1.0, 2.0, 3.0], name="reactivity"),
            RegionTrack([(1, 2, "loop")], colors="blue"),
            SequenceDiffTrack("aGgu", highlight_color="magenta"),
        ]
        fig, ax = plt.subplots()
        plot("....", ax=ax, tracks=[BaseValueTrack(range(4), name="previous")])
        ax.clear()
        plot("....", "ACGU", ax=ax, tracks=tracks)
        labels = {t.get_text(): t for t in fig.gca().texts if t.get_visible()}
        assert to_hex(labels["loop"].get_color()) == "#0000ff"
        assert to_hex(labels["C"].get_color()) == "#ff00ff"
        assert labels["C"].get_fontweight() == "bold"
        assert all(to_hex(labels[base].get_color()) != "#ff00ff" for base in "AGU")
        assert "reactivity" in scales(fig) and "previous" not in scales(fig)
        plt.close(fig)

    def test_probability_bands(self, plot):
        matrix = np.zeros((4, 4))
        matrix[0, 1], matrix[0, 2], matrix[0, 3] = 0.1, 0.25, 0.75
        matrix[3, 1] = 1.0
        track = PairProbabilityTrack(matrix.tolist(), threshold=0.75, haze_threshold=0.25, cmap="viridis")
        fig = plot("....", tracks=[track])
        colors = [color for _, color in strokes(fig.gca())]
        cmap = plt.get_cmap("viridis")
        assert to_hex(cmap(0.1)) not in colors
        assert to_hex(cmap(0.25)) in colors
        assert to_hex(cmap(0.75)) in colors
        assert to_hex(cmap(1.0)) not in colors
        plt.close(fig)


class TestContactTracks:
    def test_sidebar_colors(self):
        tracks = [
            BaseCategoryTrack(["X", "Y"], palette={"X": "magenta", "Y": "lime"}),
            BaseValueTrack([2, 4], cmap="viridis"),
            RegionTrack([(0, 1, "domain")]),
        ]
        fig = plot_contact_map(np.eye(2), colorbar=False, tracks=tracks)
        pixels = rendered_rgb(fig)
        for color in ("magenta", "lime", plt.get_cmap("viridis")(0.0), plt.get_cmap("viridis")(1.0)):
            assert_color_visible(pixels, color)
        assert "domain" in {t.get_text() for t in fig.gca().texts if t.get_visible()}
        plt.close(fig)

    def test_probability_track_ignored(self):
        matrix = np.eye(4)
        track = PairProbabilityTrack(1 - matrix)
        plain = plot_contact_map(matrix, colorbar=False)
        overlay = plot_contact_map(matrix, colorbar=False, tracks=[track])
        np.testing.assert_array_equal(rendered_rgb(overlay), rendered_rgb(plain))
        plt.close(plain)
        plt.close(overlay)

    @pytest.mark.parametrize("bold, weight", [(True, "bold"), (False, "heavy")])
    def test_changed_ticks(self, bold, weight):
        fig, ax = plt.subplots()
        plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), fontweight="heavy")
        track = SequenceDiffTrack("AAAA", highlight_color="#123456", bold_label=bold)
        plot_contact_map(np.eye(4), sequence="CAAG", ax=ax, tracks=[track])
        for labels in (ax.get_xticklabels(), ax.get_yticklabels()):
            assert [label.get_text() for label in labels] == ["0", "3"]
            assert all(label.get_color() == "#123456" and label.get_fontweight() == weight for label in labels)
        plt.close(fig)

    def test_requires_sequence(self):
        with pytest.raises(ValueError):
            plot_contact_map(np.eye(4), tracks=[SequenceDiffTrack("AAAA")])


@pytest.mark.parametrize(("sequence", "reference"), [("AC", "ACG"), ("ACGU", "ACG"), ("ACG", "AC")])
def test_diff_mask_lengths(sequence, reference):
    with pytest.raises(ValueError):
        SequenceDiffTrack(reference).diff_mask(sequence, length=3)


def test_pair_probability_track_rejects_shape_mismatch(nested_structure) -> None:
    seq, dbn = nested_structure
    with pytest.raises(ValueError, match="matrix shape"):
        plot_planar_graph(dbn, seq, tracks=[PairProbabilityTrack(matrix=np.zeros((5, 5)))])


@pytest.mark.parametrize("bad_value", [-0.1, 1.1, np.nan, np.inf])
def test_pair_probability_track_rejects_invalid_probabilities(bad_value) -> None:
    matrix = np.zeros((2, 2), dtype=float)
    matrix[0, 1] = bad_value
    with pytest.raises(ValueError, match="matrix values"):
        PairProbabilityTrack(matrix=matrix).validate(2)


def test_pair_probability_track_rejects_invalid_haze_interval() -> None:
    track = PairProbabilityTrack(matrix=np.zeros((5, 5)), threshold=0.2, haze_threshold=0.2)
    with pytest.raises(ValueError, match="haze_threshold"):
        track.validate(5)


def test_base_category_track_from_topology_returns_known_loop_kinds(nested_structure) -> None:
    _, dbn = nested_structure
    track = BaseCategoryTrack.from_topology(dbn)
    assert {"hairpin", "stem", "external"}.issubset(set(track.categories))


def test_base_category_track_from_topology_structural_class_mode(nested_structure) -> None:
    _, dbn = nested_structure
    track = BaseCategoryTrack.from_topology(dbn, mode="structural_class")
    assert set(track.categories).issubset(set("SHBIMXE"))
    assert track.palette is not None
    assert track.palette["H"] == STRUCTURAL_CLASS_PALETTE["H"]


def test_base_category_track_from_topology_rejects_unknown_mode(nested_structure) -> None:
    _, dbn = nested_structure
    with pytest.raises(ValueError, match="Unknown mode"):
        BaseCategoryTrack.from_topology(dbn, mode="not-a-mode")


def test_base_category_track_from_sequence(nested_structure) -> None:
    seq, _ = nested_structure
    track = BaseCategoryTrack.from_sequence(seq)
    assert track.categories == [c.upper() for c in seq]
    assert track.palette is not None
    assert {"A", "C", "G", "U"}.issubset(track.palette)


def test_base_category_track_from_sequence_maps_unknown_bases_to_n() -> None:
    """Unknown / non-canonical bases collapse to ``N`` so renderers always have a palette entry."""
    track = BaseCategoryTrack.from_sequence("AXN")
    assert track.categories == ["A", "N", "N"]


def test_base_category_track_from_sequence_rejects_unknown_palette() -> None:
    with pytest.raises(ValueError, match="Unknown nucleotide palette"):
        BaseCategoryTrack.from_sequence("AAAA", palette="not-real")


def test_region_track_from_topology_finds_hairpins(nested_structure) -> None:
    _, dbn = nested_structure  # fixture has two hairpins
    track = RegionTrack.from_topology(dbn, loop_kinds=("hairpin",))
    assert len(track.regions) == 2
    for start, stop, label in track.regions:
        assert label == "Hairpin"
        assert start <= stop


def test_region_track_from_topology_rejects_unknown_loop_kind(nested_structure) -> None:
    _, dbn = nested_structure
    with pytest.raises(ValueError, match="Unknown loop_kinds"):
        RegionTrack.from_topology(dbn, loop_kinds=("hairpins",))


def test_leontis_westhof_validates_edges_and_orientation() -> None:
    with pytest.raises(ValueError, match="edge_5p"):
        LeontisWesthof(edge_5p="X", edge_3p="WC")
    with pytest.raises(ValueError, match="edge_3p"):
        LeontisWesthof(edge_5p="WC", edge_3p="Q")
    with pytest.raises(ValueError, match="orientation"):
        LeontisWesthof(edge_5p="WC", edge_3p="WC", orientation="other")


@pytest.mark.parametrize("key", [(1,), (1, 5, 7), (1.5, 5), (1, "5")])
def test_rejects_invalid_pair_indices(key):
    with pytest.raises(ValueError):
        PairAnnotationTrack({key: LeontisWesthof("WC", "WC")})


def test_pair_annotation_track_rejects_reversed_key() -> None:
    with pytest.raises(ValueError, match="must be ordered"):
        PairAnnotationTrack(annotations={(5, 1): LeontisWesthof("WC", "WC")})


def test_pair_annotation_track_rejects_self_pair() -> None:
    with pytest.raises(ValueError, match="self-pair"):
        PairAnnotationTrack(annotations={(3, 3): LeontisWesthof("WC", "WC")})


def test_pair_annotation_track_rejects_non_lw_value() -> None:
    with pytest.raises(TypeError, match="LeontisWesthof"):
        PairAnnotationTrack(annotations={(1, 5): "WC-WC"})  # type: ignore[dict-item]


def test_pair_annotation_track_rejects_pair_outside_structure(nested_structure) -> None:
    _, dbn = nested_structure
    track = PairAnnotationTrack(annotations={(0, len(dbn)): LeontisWesthof("WC", "WC")})
    with pytest.raises(ValueError, match="outside structure length"):
        plot_planar_graph(dbn, None, tracks=[track])


def test_pair_annotation_track_rejects_pair_absent_from_structure(nested_structure) -> None:
    _, dbn = nested_structure
    track = PairAnnotationTrack(annotations={(0, 7): LeontisWesthof("WC", "WC")})
    with pytest.raises(ValueError, match="not present"):
        plot_planar_graph(dbn, None, tracks=[track])


@pytest.mark.parametrize("plot", [plot_planar_graph, plot_circular_diagram])
def test_pair_glyphs(plot):
    track = PairAnnotationTrack(
        {(np.int64(0), 6): LeontisWesthof("WC", "WC", "cis"), (1, 5): LeontisWesthof("H", "S", "trans")},
        glyph_color="magenta",
        glyph_size=80,
    )
    fig = plot("((...))", tracks=[track])
    assert_color_visible(rendered_rgb(fig), "magenta")
    plt.close(fig)


def test_finite_color_bounds():
    track = BaseValueTrack([np.inf, 2, np.nan, 4, -np.inf, 6], cmap="viridis", name="score")
    fig = plot_circular_diagram("......", tracks=[track])
    finite = BaseValueTrack([np.nan, 2, np.nan, 4, np.nan, 6], cmap="viridis", name="score", vmin=2, vmax=6)
    expected = plot_circular_diagram("......", tracks=[finite])
    np.testing.assert_array_equal(rendered_rgb(fig), rendered_rgb(expected))
    scale = scales(fig)["score"]
    np.testing.assert_allclose(scale.get_xlim() if scale.get_xlabel() else scale.get_ylim(), (2, 6))
    plt.close(expected)
    plt.close(fig)


def test_missing_values_are_gray():
    track = BaseValueTrack([0, np.nan, 1], show_colorbar=False)
    fig = plot_arc_diagram("...", tracks=[track])
    pixels = rendered_rgb(fig)
    x, y = fig.gca().transData.transform((1, 0)).astype(int)
    np.testing.assert_allclose(pixels[-1 - y, x] / 255, 0.65, atol=1 / 255)
    plt.close(fig)
