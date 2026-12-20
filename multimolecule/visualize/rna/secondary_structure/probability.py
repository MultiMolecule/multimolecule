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

from dataclasses import dataclass
from typing import Sequence, TypeAlias

import matplotlib as mpl
import numpy as np

from .tracks import PairProbabilityTrack, Track

ProbabilitySpec: TypeAlias = tuple[int, int, object, float, float, str]

_DEFAULT_MFE_PROBABILITY_COLOR = "#253247"
_DEFAULT_MFE_PROBABILITY_ALPHA = 0.34
_DEFAULT_MFE_PROBABILITY_LINEWIDTH = 0.45
_PROBABILITY_HAZE_LINEWIDTH = 0.25
_PROBABILITY_LINEWIDTH_MIN = 0.35
_PROBABILITY_LINEWIDTH_MAX = 1.05
_PROBABILITY_ALPHA_MIN = 0.28
_PROBABILITY_ALPHA_MAX = 0.72


@dataclass
class _ProbabilityLayer:
    name: str
    cmap: mpl.colors.Colormap
    haze: list[ProbabilitySpec]
    pairs: list[ProbabilitySpec]


def _collect_probability_tracks(
    tracks: Sequence[Track] | None,
    length: int,
    *,
    haze_alpha: float = 0.12,
) -> list[_ProbabilityLayer]:
    layers = []
    for track in tracks or ():
        if not isinstance(track, PairProbabilityTrack):
            continue
        track.validate(length)
        matrix = track.matrix_array()
        low = track.threshold if track.haze_threshold is None else track.haze_threshold
        rows, cols = np.nonzero(np.triu(matrix >= low, k=1))
        values = matrix[rows, cols]
        cmap = mpl.colormaps[track.cmap]
        layer = _ProbabilityLayer(track.name, cmap, [], [])
        for i, j, p, color in zip(rows.tolist(), cols.tolist(), values.tolist(), cmap(values)):
            if p < track.threshold:
                layer.haze.append((i, j, color, _PROBABILITY_HAZE_LINEWIDTH, haze_alpha, "-"))
                continue
            width = 0.65
            if track.width_by_probability:
                width = _PROBABILITY_LINEWIDTH_MIN + (_PROBABILITY_LINEWIDTH_MAX - _PROBABILITY_LINEWIDTH_MIN) * p
            alpha = _PROBABILITY_ALPHA_MIN + (_PROBABILITY_ALPHA_MAX - _PROBABILITY_ALPHA_MIN) * p
            layer.pairs.append((i, j, color, width, alpha, "-"))
        layers.append(layer)
    return layers
