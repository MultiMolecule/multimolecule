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

from multimolecule.visualize.rna import BaseValueTrack, plot_contact_map

from ._plots import assert_panel_title


def test_title(random_contact_map) -> None:
    fig = plot_contact_map(random_contact_map, title="Panel title")
    assert_panel_title(fig)
    plt.close(fig)


def test_rejects_non_2d() -> None:
    with pytest.raises(ValueError):
        plot_contact_map(np.zeros((4, 4, 4)))


def test_rejects_non_square() -> None:
    with pytest.raises(ValueError):
        plot_contact_map(np.zeros((3, 4)))


def test_rejects_sequence_length_mismatch(random_contact_map) -> None:
    with pytest.raises(ValueError):
        plot_contact_map(random_contact_map, sequence="ACGU")


def test_dot_bracket_reference() -> None:
    fig = plot_contact_map(np.zeros((5, 5)), reference="(...)")
    displayed = fig.gca().get_images()[0].get_array()
    assert displayed[4, 0] == 1
    assert displayed[0, 4] == 0
    plt.close(fig)


def test_rejects_shape_mismatch(random_contact_map) -> None:
    with pytest.raises(ValueError):
        plot_contact_map(random_contact_map, reference=np.zeros((5, 5)))


def test_dual_triangle_assignment_is_correct() -> None:
    """Documented contract: upper triangle is ``contact_map``, lower triangle is ``reference``."""
    length = 6
    predicted = np.ones((length, length))
    reference = np.zeros((length, length))
    fig = plot_contact_map(predicted, reference=reference)
    displayed = fig.gca().get_images()[0].get_array()
    np.testing.assert_array_equal(displayed[np.triu_indices(length, k=1)], 1.0)
    np.testing.assert_array_equal(displayed[np.tril_indices(length, k=-1)], 0.0)
    np.testing.assert_array_equal(predicted, 1.0)
    np.testing.assert_array_equal(reference, 0.0)
    plt.close(fig)


def test_sidebar_alignment() -> None:
    values = np.linspace(0.0, 1.0, 32)
    matrix = np.zeros((len(values), len(values)))
    matrix[0, -1] = matrix[-1, 0] = 1
    fig = plot_contact_map(matrix, cmap="gray_r", colorbar=True, tracks=[BaseValueTrack(values, cmap="viridis")])
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())
    ax = fig.gca()
    columns = ax.transData.transform([(i + 0.4, 0) for i in range(len(values))])[:, 0].astype(int)
    row = len(pixels) - int(ax.bbox.y1) + 2
    np.testing.assert_allclose(pixels[row, columns], plt.get_cmap("viridis")(values, bytes=True), atol=1)
    x, y = ax.transData.transform(np.argwhere(matrix)).astype(int).T
    np.testing.assert_array_equal(pixels[-1 - y, x, :3], 0)
    plt.close(fig)
