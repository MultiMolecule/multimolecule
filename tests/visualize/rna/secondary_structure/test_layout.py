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

import numpy as np

from multimolecule.visualize.rna import secondary_structure_layout


def test_layout_returns_per_position_arrays(nested_structure) -> None:
    _, dbn = nested_structure
    xs, ys = secondary_structure_layout(dbn)
    assert xs.shape == (len(dbn),)
    assert ys.shape == (len(dbn),)
    assert np.all(np.isfinite(xs))
    assert np.all(np.isfinite(ys))


def test_normalization_fills_span(nested_structure) -> None:
    _, dbn = nested_structure
    xs, ys = secondary_structure_layout(dbn, half_span=2.5)
    np.testing.assert_allclose(max(np.ptp(xs), np.ptp(ys)), 5.0)
    np.testing.assert_allclose([xs.max(), ys.max()], [-xs.min(), -ys.min()])


def test_counterclockwise_rotation(nested_structure) -> None:
    _, dbn = nested_structure
    x, y = secondary_structure_layout(dbn, normalize=False)
    u, v = secondary_structure_layout(dbn, normalize=False, rotate=90)
    np.testing.assert_allclose(np.diff(u), -np.diff(y), atol=1e-12)
    np.testing.assert_allclose(np.diff(v), np.diff(x), atol=1e-12)


def test_deep_stem() -> None:
    depth = 3000
    structure = "(" * depth + "..." + ")" * depth
    x, y = secondary_structure_layout(structure, normalize=False)
    points = np.column_stack((x, y))
    assert points.shape == (len(structure), 2)
    assert np.isfinite(points).all()
    widths = np.linalg.norm(points[:depth] - points[-depth:][::-1], axis=1)
    assert widths.min() > 0
    assert np.all(np.hypot(np.diff(x), np.diff(y)) > 0)


def test_empty_layout_handled() -> None:
    xs, ys = secondary_structure_layout("")
    assert xs.shape == (0,)
    assert ys.shape == (0,)
