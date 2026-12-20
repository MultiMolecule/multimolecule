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

import torch
from chanfig import FlatDict
from torch import Tensor

from .registry import NECKS


@NECKS.register("cat")
class CatNeck:  # pylint: disable=too-few-public-methods
    """Concatenate sequence embeddings with discrete and continuous features."""

    def __init__(self, embed_dim: int, num_discrete: int, num_continuous: int):
        self.out_channels = embed_dim + num_discrete + num_continuous

    def __call__(
        self,
        cls_token: Tensor | None = None,
        all_tokens: Tensor | None = None,
        discrete: Tensor | None = None,
        continuous: Tensor | None = None,
    ) -> FlatDict:
        ret = FlatDict()
        features = tuple(x for x in (discrete, continuous) if x is not None)
        if cls_token is not None:
            ret.cls_token = torch.cat((cls_token, *features), -1) if features else cls_token
        if all_tokens is not None:
            token_features = (x[:, None].expand(-1, all_tokens.size(1), -1) if x.ndim == 2 else x for x in features)
            ret.all_tokens = torch.cat((all_tokens, *token_features), -1) if features else all_tokens
        return ret
