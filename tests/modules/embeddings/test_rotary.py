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

import danling as dl
import pytest
import torch

from multimolecule.modules.embeddings.rotary import RotaryEmbedding


class TestRotaryEmbedding:

    @pytest.mark.parametrize("interleaved", [False, True])
    def test_training_after_inference(self, interleaved):
        rotary = RotaryEmbedding(8, interleaved=interleaved)
        x = torch.randn(2, 3, 5, 8, requires_grad=True)
        with torch.inference_mode():
            expected, _ = rotary(x, x)

        rotated, _ = rotary(x, x)
        torch.testing.assert_close(rotated, expected)
        rotated.square().sum().backward()
        torch.testing.assert_close(x.grad, 2 * x)

    @pytest.mark.parametrize("interleaved", [False, True])
    def test_nested_matches_dense(self, interleaved):
        embedding_dim, num_heads = 64, 4
        lengths = [7, 11, 5]
        rotary_emb = RotaryEmbedding(embedding_dim, interleaved=interleaved)
        q = dl.NestedTensor([torch.randn(num_heads, length, embedding_dim) for length in lengths])
        k = dl.NestedTensor([torch.randn(num_heads, length, embedding_dim) for length in lengths])

        q_rot, k_rot = rotary_emb(q, k)

        for index in range(len(lengths)):
            dense = RotaryEmbedding(embedding_dim, interleaved=interleaved)
            q_ref, k_ref = dense(q[index].unsqueeze(0), k[index].unsqueeze(0))
            torch.testing.assert_close(q_rot[index], q_ref[0], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(k_rot[index], k_ref[0], atol=1e-5, rtol=1e-5)

    def test_cached_queries(self):
        rotary = RotaryEmbedding(8)
        x = torch.randn(2, 3, 7, 8)
        prefix, _ = rotary(x[:, :, :5], x[:, :, :5])
        suffix, keys = rotary(x[:, :, 5:], x)
        torch.testing.assert_close(torch.cat([prefix, suffix], dim=2), keys)

    def test_rotate_half_function(self):
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        x_rotated = RotaryEmbedding.rotate_half(x)
        expected = torch.tensor([[-3.0, -4.0, 1.0, 2.0]])
        assert torch.allclose(x_rotated, expected)

    def test_interleaved_rotate_half_function(self):
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        x_rotated = RotaryEmbedding.rotate_half(x, interleaved=True)
        expected = torch.tensor([[-2.0, 1.0, -4.0, 3.0]])
        assert torch.allclose(x_rotated, expected)

    @pytest.mark.parametrize("base", [1000.0, 10000.0, 100000.0])
    def test_interleaved_rotation(self, base):
        embedding_dim = 8
        seq_length = 5
        rotary_emb = RotaryEmbedding(embedding_dim, base=base, interleaved=True)
        q = torch.randn(2, 3, seq_length, embedding_dim)
        k = torch.randn(2, 3, seq_length, embedding_dim)
        q_rot, k_rot = rotary_emb(q, k)

        inv_freq = 1.0 / (base ** (torch.arange(0, embedding_dim, 2).float() / embedding_dim))
        freqs = torch.outer(torch.arange(seq_length).float(), inv_freq)
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)

        q_expected = torch.view_as_real(torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2)) * freqs_cis)
        k_expected = torch.view_as_real(torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2)) * freqs_cis)

        assert torch.allclose(q_rot, q_expected.flatten(-2), atol=1e-6)
        assert torch.allclose(k_rot, k_expected.flatten(-2), atol=1e-6)

    def test_float16(self):
        embedding_dim = 8
        rotary_emb_fp32 = RotaryEmbedding(embedding_dim, dtype=torch.float32)
        rotary_emb_fp16 = RotaryEmbedding(embedding_dim, dtype=torch.float16)

        q = torch.randn(1, 1, 5, embedding_dim)
        k = torch.randn(1, 1, 5, embedding_dim)

        q_rot_fp16, k_rot_fp16 = rotary_emb_fp16(q.half(), k.half())
        assert q_rot_fp16.dtype == torch.float16
        assert k_rot_fp16.dtype == torch.float16

        q_rot_fp32, k_rot_fp32 = rotary_emb_fp32(q, k)

        assert torch.allclose(q_rot_fp16.float(), q_rot_fp32, atol=3e-3, rtol=1e-2)
        assert torch.allclose(k_rot_fp16.float(), k_rot_fp32, atol=3e-3, rtol=1e-2)

    def test_materializes_after_meta_init(self):
        embedding_dim = 8
        with torch.device("meta"):
            rotary_emb = RotaryEmbedding(embedding_dim)
        rotary_emb.to_empty(device="cpu")

        query = torch.randn(1, 1, 5, embedding_dim)
        expected = RotaryEmbedding(embedding_dim)(query, query)
        torch.testing.assert_close(rotary_emb(query, query), expected)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_preserves_input_dtype(self, dtype: torch.dtype):
        """A default (fp32-table) module fed low-precision inputs must return that input dtype.

        This is the production path: every consumer builds ``RotaryEmbedding(head_dim)``
        with the default fp32 ``dtype`` for table stability, then runs the model in
        bf16/fp16. Rotary must not leak fp32 into q/k, otherwise q/k mismatch v at the
        attention kernel.
        """
        embedding_dim = 8
        rotary_emb = RotaryEmbedding(embedding_dim, interleaved=True)

        q = torch.randn(1, 1, 5, embedding_dim, dtype=dtype)
        k = torch.randn(1, 1, 5, embedding_dim, dtype=dtype)
        q_rot, k_rot = rotary_emb(q, k)

        assert q_rot.dtype == dtype
        assert k_rot.dtype == dtype

    @pytest.mark.parametrize("scale", [1.0, 2.0, 0.5])
    def test_offset(self, scale):
        rotary = RotaryEmbedding(8, scale=scale)
        x = torch.randn(1, 2, 12, 8)
        full, _ = rotary(x, x)
        tail, _ = rotary(x[:, :, 5:], x[:, :, 5:], offset=5, seq_length=12)
        torch.testing.assert_close(tail, full[:, :, 5:])

    def test_scaled_positions(self):
        x = torch.randn(1, 2, 10, 8)
        scaled, _ = RotaryEmbedding(8, scale=2)(x, x)
        reference, _ = RotaryEmbedding(8)(x[:, :, ::2], x[:, :, ::2])
        torch.testing.assert_close(scaled[:, :, ::2], reference)

    def test_offset_requires_length(self):
        x = torch.randn(1, 2, 5, 8)
        with pytest.raises(ValueError):
            RotaryEmbedding(8)(x, x, offset=10)
