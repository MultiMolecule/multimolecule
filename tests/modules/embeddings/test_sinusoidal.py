# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule
# Copyright (C) 2020 The Facebook AI Research Team Authors
# Copyright (C) 2020 The HuggingFace Inc. team.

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


# For additional terms and clarifications, please refer to our License FAQ at:
# <https://multimolecule.danling.org/about/license-faq>.


import pytest
import torch

from multimolecule.modules.embeddings.sinusoidal import SinusoidalEmbedding


class TestSinusoidalEmbedding:
    """Unit tests for SinusoidalEmbedding class."""

    def test_forward_no_padding(self):
        embedding = SinusoidalEmbedding(128, 6)
        input_ids = torch.tensor([[1, 2, 3], [6, 7, 8]])
        output = embedding(input_ids)
        angles = torch.tensor([[1.0], [2.0], [3.0]]) * torch.tensor([1.0, 0.01, 0.0001])
        torch.testing.assert_close(output, torch.cat((angles.sin(), angles.cos()), dim=-1))
        assert torch.equal(output, embedding(input_ids))
        assert not output.requires_grad
        assert not embedding.state_dict()

    @pytest.mark.parametrize("bias", [0, 1])
    def test_forward_with_padding(self, bias):
        embedding = SinusoidalEmbedding(50, 32, padding_idx=0, bias=bias)
        input_ids = torch.tensor([[1, 0, 2, 0], [3, 4, 5, 0]])
        output = embedding(input_ids)
        assert output.shape == (2, 4, 32)
        expected = SinusoidalEmbedding(50, 32, bias=1 + bias)(torch.tensor([[3, 4, 5]]))
        torch.testing.assert_close(output[0, [0, 2]], expected[:2])
        torch.testing.assert_close(output[1, :3], expected)
        if bias == 0:
            assert torch.count_nonzero(output[input_ids == 0]) == 0

    def test_auto_extend(self):
        embedding = SinusoidalEmbedding(10, 16)
        input_ids = torch.arange(15).unsqueeze(0)
        prefix = embedding(input_ids[:, :5])
        output = embedding(input_ids)
        torch.testing.assert_close(output, SinusoidalEmbedding(20, 16)(input_ids))
        torch.testing.assert_close(output[:5], prefix)
        assert not embedding.state_dict()

    @pytest.mark.parametrize("bias", [0, 1, 2, 5])
    def test_position_bias(self, bias):
        embedding = SinusoidalEmbedding(50, 32, bias=bias)
        output = embedding(torch.tensor([[1, 2, 3]]))
        positions = torch.arange(bias, bias + 3, dtype=torch.float32)
        torch.testing.assert_close(output[:, 0], positions.sin())
        torch.testing.assert_close(output[:, 16], positions.cos())

    def test_update_weight(self):
        num_embeddings = 10
        embedding_dim = 16

        sinusoidal_emb = SinusoidalEmbedding(num_embeddings, embedding_dim)
        original_weight = sinusoidal_emb.weight.clone()

        new_num_embeddings = 20
        sinusoidal_emb.update_weight(new_num_embeddings)

        assert sinusoidal_emb.weight.shape[0] == new_num_embeddings

        assert torch.allclose(sinusoidal_emb.weight[:num_embeddings], original_weight)

    @pytest.mark.parametrize("dim", [7, 8])
    def test_get_embedding(self, dim):
        output = SinusoidalEmbedding.get_embedding(20, dim)
        assert output.shape == (20, dim)
        assert not output.requires_grad

    @pytest.mark.parametrize("padding_idx", [0, 3])
    def test_padding_preservation(self, padding_idx):
        short = SinusoidalEmbedding.get_embedding(20, 16, padding_idx)
        long = SinusoidalEmbedding.get_embedding(40, 16, padding_idx)
        assert torch.count_nonzero(short[padding_idx]) == 0
        torch.testing.assert_close(long[:20], short)

    def test_get_position_ids_no_padding(self):
        tensor = torch.ones(2, 5)
        position_ids = SinusoidalEmbedding.get_position_ids(tensor)
        expected = torch.tensor([0, 1, 2, 3, 4])
        assert torch.equal(position_ids, expected)

    def test_get_position_ids_with_padding(self):
        padding_idx = 0
        tensor_with_padding = torch.tensor([[1, 2, 3, 0, 0], [1, 2, 0, 0, 0]])
        position_ids_padded = SinusoidalEmbedding.get_position_ids(tensor_with_padding, padding_idx)

        expected_first = torch.tensor([1, 2, 3, 0, 0])
        expected_second = torch.tensor([1, 2, 0, 0, 0])

        assert torch.equal(position_ids_padded[0], expected_first)
        assert torch.equal(position_ids_padded[1], expected_second)

    def test_sinusoidal_pattern(self):
        output = SinusoidalEmbedding.get_embedding(100, 64)
        angles = 10 * torch.logspace(0, -4, 32)
        torch.testing.assert_close(output[10, :32], angles.sin(), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(output[10, 32:], angles.cos(), atol=1e-6, rtol=1e-5)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_precision(self, dtype):
        ids = torch.ones(1, 512, dtype=torch.long)
        expected = SinusoidalEmbedding(512, 8)(ids)
        actual = SinusoidalEmbedding(512, 8, dtype=dtype)(ids)
        torch.testing.assert_close(actual, expected.to(dtype))

    def test_materializes_after_meta_init(self):
        with torch.device("meta"):
            sinusoidal_emb = SinusoidalEmbedding(16, 8)
        sinusoidal_emb.to_empty(device="cpu")

        input_ids = torch.ones(1, 4, dtype=torch.long)
        embeddings = sinusoidal_emb(input_ids)
        torch.testing.assert_close(embeddings, SinusoidalEmbedding(16, 8)(input_ids))


def test_single_frequency():
    positions = torch.tensor([0.0, 1.0, 2.0])
    embedding = SinusoidalEmbedding(3, 2, bias=0)
    actual = embedding(torch.tensor([[1, 2, 3]]))
    torch.testing.assert_close(actual, torch.stack((positions.sin(), positions.cos()), dim=-1))
