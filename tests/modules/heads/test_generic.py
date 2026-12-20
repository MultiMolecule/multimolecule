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
from torch.nn import functional as F

from multimolecule.models import PreTrainedConfig
from multimolecule.modules.heads import BasePredictionHead, PredictionHead
from multimolecule.modules.heads.config import HeadConfig


class TestBasePredictionHead:

    config = PreTrainedConfig(hidden_size=64, head=None)
    head = BasePredictionHead(config)

    def test_get_attention_mask_with_tensor(self):
        input_ids = torch.tensor([[1, 3, 4, 5, 2], [1, 3, 2, 0, 0]])
        attention_mask = self.head.get_attention_mask(input_ids)
        expected_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
        assert torch.equal(attention_mask, expected_mask)

    def test_get_attention_mask_with_nested_tensor(self):
        nested_input = NestedTensor([torch.tensor([1, 3, 4, 5, 2]), torch.tensor([1, 3, 2])])
        attention_mask = self.head.get_attention_mask(nested_input)
        assert torch.equal(attention_mask, nested_input.mask)

    def test_get_attention_mask_none_input_ids(self):
        with pytest.raises(ValueError, match="input_ids"):
            self.head.get_attention_mask(None)

    def test_get_attention_mask_no_pad_token_id(self):
        head = BasePredictionHead(PreTrainedConfig(hidden_size=64, head=None, pad_token_id=None))
        input_ids = torch.tensor([[1, 3, 4, 2, 0]])
        mask = head.get_attention_mask(input_ids)
        assert torch.equal(mask, torch.ones_like(input_ids, dtype=torch.int32))

    def test_remove_special_tokens_both_bos_eos(self):
        head = BasePredictionHead(PreTrainedConfig(hidden_size=64, head=None))

        batch_size, seq_length, hidden_size = 2, 5, 4
        input_ids = torch.tensor([[1, 3, 4, 5, 2], [1, 3, 2, 0, 0]])
        attention_mask = head.get_attention_mask(input_ids)
        output = torch.randn(batch_size, seq_length, hidden_size)

        new_output, new_attention_mask, _ = head.remove_special_tokens(output, attention_mask)
        assert torch.equal(new_output, NestedTensor.from_tensor_mask(output, attention_mask)[:, 1:-1, :].tensor)
        assert torch.equal(new_attention_mask, torch.tensor([[1, 1, 1], [1, 0, 0]]).int())

    def test_remove_special_tokens_only_bos(self):
        head = BasePredictionHead(PreTrainedConfig(hidden_size=64, head=None, eos_token_id=None))

        batch_size, seq_length, hidden_size = 2, 5, 4
        input_ids = torch.tensor([[1, 3, 4, 5, 2], [1, 3, 2, 0, 0]])
        attention_mask = head.get_attention_mask(input_ids)
        output = torch.randn(batch_size, seq_length, hidden_size)

        new_output, new_attention_mask, new_input_ids = head.remove_special_tokens(output, attention_mask, input_ids)

        assert torch.equal(new_output, NestedTensor.from_tensor_mask(output, attention_mask)[:, 1:, :].tensor)
        assert torch.equal(new_attention_mask, torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]).int())
        assert torch.equal(new_input_ids, torch.tensor([[3, 4, 5, 2], [3, 2, 0, 0]]))

    def test_remove_special_tokens_only_eos(self):
        head = BasePredictionHead(PreTrainedConfig(hidden_size=64, head=None, bos_token_id=None))

        batch_size, seq_length, hidden_size = 2, 5, 4
        input_ids = torch.tensor([[1, 3, 4, 5, 2], [1, 3, 2, 0, 0]])
        attention_mask = head.get_attention_mask(input_ids)
        output = torch.randn(batch_size, seq_length, hidden_size)

        new_output, new_attention_mask, new_input_ids = head.remove_special_tokens(output, attention_mask, input_ids)

        assert torch.equal(new_output, NestedTensor.from_tensor_mask(output, attention_mask)[:, :-1, :].tensor)
        assert torch.equal(new_attention_mask, torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]).int())
        assert torch.equal(new_input_ids, torch.tensor([[1, 3, 4, 5], [1, 3, 0, 0]]))

    def test_remove_special_tokens_none(self):
        head = BasePredictionHead(PreTrainedConfig(hidden_size=64, head=None, bos_token_id=None, eos_token_id=None))

        batch_size, seq_length, hidden_size = 2, 5, 4
        input_ids = torch.tensor([[1, 3, 4, 5, 2], [1, 3, 2, 0, 0]])
        attention_mask = head.get_attention_mask(input_ids)
        output = torch.randn(batch_size, seq_length, hidden_size)

        new_output, new_attention_mask, new_input_ids = head.remove_special_tokens(output, attention_mask, input_ids)

        assert torch.equal(new_output, NestedTensor.from_tensor_mask(output, attention_mask).tensor)
        assert torch.equal(new_attention_mask, attention_mask)
        assert torch.equal(new_input_ids, input_ids)

    def test_remove_special_tokens_skips_absent_specials(self):
        head = BasePredictionHead(PreTrainedConfig(hidden_size=64, head=None))

        batch_size, seq_length, hidden_size = 2, 5, 4
        input_ids = torch.tensor([[3, 4, 5, 6, 0], [3, 4, 5, 0, 0]])
        attention_mask = head.get_attention_mask(input_ids)
        output = torch.randn(batch_size, seq_length, hidden_size)

        new_output, new_attention_mask, new_input_ids = head.remove_special_tokens(output, attention_mask, input_ids)

        assert torch.equal(new_output, output * attention_mask.unsqueeze(-1))
        assert torch.equal(new_attention_mask, attention_mask)
        assert torch.equal(new_input_ids, input_ids)

    with_specials = [[1, 3, 4, 5, 2], [1, 3, 2, 0, 0]]
    without_specials = [[3, 4, 5, 6, 0], [3, 4, 5, 0, 0]]

    @pytest.mark.parametrize(
        "bos,eos,ids,start,lengths,expected_ids",
        [
            (1, 2, None, 1, (3, 1), None),
            (1, None, with_specials, 1, (4, 2), [[3, 4, 5, 2], [3, 2, 0, 0]]),
            (None, 2, with_specials, 0, (4, 2), [[1, 3, 4, 5], [1, 3, 0, 0]]),
            (None, None, with_specials, 0, (5, 3), with_specials),
            (1, 2, without_specials, 0, (4, 3), without_specials),
        ],
        ids=["mask-only", "bos", "eos", "disabled", "absent"],
    )
    def test_pair_special_tokens(self, bos, eos, ids, start, lengths, expected_ids):
        head = BasePredictionHead(PreTrainedConfig(hidden_size=4, bos_token_id=bos, eos_token_id=eos))
        input_ids = torch.tensor(ids or self.with_specials)
        mask = head.get_attention_mask(input_ids)
        pairs = torch.randn(2, 5, 5, 4)
        output, pair_mask, remaining = head.remove_special_tokens_2d(pairs, mask, input_ids if ids else None)

        width = len(expected_ids[0]) if expected_ids else 3
        expected = torch.zeros(2, width, width, 4)
        valid = torch.zeros(2, width, width, dtype=torch.bool)
        for i, length in enumerate(lengths):
            region = slice(start, start + length)
            expected[i, :length, :length] = pairs[i, region, region]
            valid[i, :length, :length] = True
        assert torch.equal(output, expected)
        assert torch.equal(pair_mask, valid)
        if expected_ids is None:
            assert remaining is None
        else:
            assert torch.equal(remaining, torch.tensor(expected_ids))

    def test_edge_cases_attention_mask(self):
        # Test with all padding
        all_pad_ids = torch.zeros(2, 3, dtype=torch.long)
        attention_mask = self.head.get_attention_mask(all_pad_ids)
        expected = torch.zeros(2, 3, dtype=torch.int)
        assert torch.equal(attention_mask, expected)

        # Test with no padding
        no_pad_ids = torch.ones(2, 3, dtype=torch.long)
        attention_mask = self.head.get_attention_mask(no_pad_ids)
        expected = torch.ones(2, 3, dtype=torch.int)
        assert torch.equal(attention_mask, expected)


class TestPredictionHead:

    def test_head_config_overrides(self):
        head = PredictionHead(PreTrainedConfig(hidden_size=4), HeadConfig(num_labels=5, hidden_size=8))
        assert head(torch.randn(2, 8), labels=None).logits.shape == (2, 5)

    @pytest.mark.parametrize(
        "labels",
        [
            None,
            torch.randint(0, 3, (2, 28)),
            NestedTensor([torch.randint(0, 3, (13,)), torch.randint(0, 3, (28,))], padding_value=-100),
        ],
    )
    def test_forward(self, labels):
        config = PreTrainedConfig(hidden_size=4)
        head = PredictionHead(config, HeadConfig(num_labels=3, dropout=0.1, act="gelu", problem_type="multiclass"))
        embeddings = torch.randn(2, 28, 4, requires_grad=True)
        output = head(embeddings, labels=labels)

        assert output.logits.shape == (2, 28, 3)
        if labels is None:
            assert output.loss is None
            return

        logits = torch.cat(list(output.logits))
        targets = torch.cat(list(labels))
        torch.testing.assert_close(output.loss, F.cross_entropy(logits, targets))
        output.loss.backward()
        assert torch.isfinite(embeddings.grad).all()

    @pytest.mark.parametrize("inferred", [False, True])
    def test_weighted_reload(self, inferred):
        config = PreTrainedConfig(hidden_size=4)
        weight = torch.tensor([1.0, 2.0, 3.0])
        head = PredictionHead(config, HeadConfig(num_labels=3, loss={"weight": weight})).double()
        embeddings = torch.randn(3, 4, dtype=torch.double)
        labels = torch.arange(3)
        output = head(embeddings, labels)
        expected = F.cross_entropy(output.logits, labels, weight=weight.double())
        torch.testing.assert_close(output.loss, expected)

        settings = HeadConfig(head.config) if inferred else HeadConfig(num_labels=3)
        settings.loss = {"weight": torch.ones(3)}
        restored = PredictionHead(config, settings).double()
        restored.load_state_dict(head.state_dict())
        torch.testing.assert_close(restored(embeddings, labels).loss, expected)

    @pytest.mark.parametrize("weight", [0.0, 0.25])
    def test_loss_weight(self, weight):
        config = PreTrainedConfig(hidden_size=4)
        head = PredictionHead(config, HeadConfig(num_labels=3, loss_weight=weight))
        embeddings = torch.randn(2, 5, 4, requires_grad=True)
        labels = torch.randint(0, 3, (2, 5))
        output = head(embeddings, labels=labels)
        assert head.config.problem_type == "multiclass"
        expected = F.cross_entropy(output.logits.transpose(1, 2), labels) * weight

        torch.testing.assert_close(output.loss, expected)
        grad = torch.autograd.grad(output.loss, embeddings, retain_graph=True)[0]
        torch.testing.assert_close(grad, torch.autograd.grad(expected, embeddings)[0])
