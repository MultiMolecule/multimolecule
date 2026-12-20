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


import torch
from torch import nn

from multimolecule.utils import count_parameters


def test_count_tied_parameters():
    model = nn.Module()
    model.first = nn.Parameter(torch.ones(2))
    model.second = model.first
    model.frozen = nn.Parameter(torch.ones(3), requires_grad=False)

    assert count_parameters(model) == 2
    assert count_parameters(model, unique=False) == 4
    assert count_parameters(model, trainable=False) == 5


def test_count_meta_parameters():
    model = nn.Linear(2, 3, device="meta")

    assert count_parameters(model) == 9
