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


import pytest
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from multimolecule.utils import calculate_flops, calculate_macs


def test_calculate_ops_lstm_tensor_input():
    model = nn.LSTM(
        input_size=3,
        hidden_size=5,
        num_layers=2,
        batch_first=True,
        bidirectional=True,
    )
    inputs = torch.randn(2, 4, 3)
    assert calculate_flops(model, inputs) == 20_160
    assert calculate_macs(model, inputs) == 7_360


def test_calculate_ops_lstm_subclass_with_packed_sequence():
    class PackedLstm(nn.LSTM):
        pass

    model = PackedLstm(input_size=3, hidden_size=5, batch_first=True)
    padded = torch.randn(3, 4, 3)
    lengths = torch.tensor([4, 2, 1])
    packed = pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
    assert calculate_flops(model, packed) == 3_430
    assert calculate_macs(model, packed) == 1_120


def test_calculate_ops_lstm_with_projection():
    model = nn.LSTM(input_size=4, hidden_size=6, proj_size=2, batch_first=True, bias=False)
    inputs = torch.randn(1, 3, 4)
    assert calculate_flops(model, inputs) == 1_404
    assert calculate_macs(model, inputs) == 468


def test_restore_training_modes():
    linear = nn.Linear(2, 2)

    class FailingModel(nn.Sequential):
        def train(self, mode=True):
            self.configured = mode
            return super().train(mode)

        def forward(self, inputs):
            super().forward(inputs)
            raise RuntimeError("forward failed")

    model = FailingModel(linear).train()
    linear.eval()

    def count_ops(module, inputs, output):
        assert not module.training
        return 0, 0

    with pytest.raises(RuntimeError, match="forward failed"):
        calculate_flops(model, torch.ones(1, 2), module_ops={nn.Linear: count_ops})

    assert model.training and model.configured
    assert not linear.training
    linear.train()
    linear(torch.ones(1, 2))


@pytest.mark.parametrize("batch_first", [True, False])
def test_cross_attention(batch_first):
    model = nn.MultiheadAttention(8, 2, kdim=4, vdim=6, batch_first=batch_first)
    query, key, value = torch.randn(3, 5, 8), torch.randn(3, 7, 4), torch.randn(3, 7, 6)
    if not batch_first:
        query, key, value = (x.transpose(0, 1) for x in (query, key, value))

    # Per example: 640 query/output, 560 key/value and 560 attention MACs.
    assert calculate_macs(model, query, key, value) == 3 * 1760
    assert calculate_flops(model, query=query, key=key, value=value) == 2 * 3 * 1760


def test_unbatched_attention():
    model = nn.MultiheadAttention(8, 2)
    x = torch.randn(5, 8)
    assert calculate_macs(model, x, x, x) == 1680


def test_self_attention():
    class SelfAttention(nn.MultiheadAttention):
        def forward(self, x, **kwargs):
            return super().forward(x, x, x, **kwargs)

    model = SelfAttention(8, 2)
    x = torch.randn(5, 1, 8)
    expected = calculate_macs(nn.MultiheadAttention(8, 2), x, x, x)
    assert calculate_macs(model, x) == expected
    assert calculate_macs(model, x=x, need_weights=False) == expected
