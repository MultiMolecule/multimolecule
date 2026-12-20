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
from danling import NestedTensor

from multimolecule.models import PreTrainedConfig
from multimolecule.modules.heads.token import TokenKMerHead, unfold_kmer_embeddings


class TestUnfoldKmerEmbeddings:
    @pytest.mark.parametrize(
        "nmers,expected",
        [(1, [[1, 3, 0], [1, 3, 5]]), (2, [[1, 2, 3, 0], [1, 2, 4, 5]])],
    )
    def test_padded_embeddings(self, nmers, expected):
        embeddings = torch.tensor([[1, 3, 9], [1, 3, 5]], dtype=torch.bfloat16).unsqueeze(-1)
        mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.float32)

        result = unfold_kmer_embeddings(embeddings, mask, nmers)

        torch.testing.assert_close(result.squeeze(-1), torch.tensor(expected, dtype=embeddings.dtype))


class TestTokenKMerHead:
    @pytest.mark.parametrize("nmers", [1, 2])
    def test_nested_batch(self, nmers):
        head = TokenKMerHead(PreTrainedConfig(hidden_size=4, nmers=nmers)).eval()
        ids = NestedTensor([torch.tensor([1, 6, 7, 2]), torch.tensor([1, 7, 2])])
        hidden = NestedTensor([torch.randn(4, 4), torch.randn(3, 4)])

        output = head({"last_hidden_state": hidden}, input_ids=ids).logits
        expected = head({"last_hidden_state": hidden.tensor}, input_ids=ids.tensor).logits

        for i, length in enumerate([nmers + 1, nmers]):
            torch.testing.assert_close(output[i], expected[i][:length])
