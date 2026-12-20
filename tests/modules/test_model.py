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
from transformers import BertConfig, BertForSequenceClassification, BertForTokenClassification

from multimolecule import (
    MonoModel,
    MtSpliceForSequencePrediction,
    PolyModel,
    RnaBertConfig,
    RnaBertForSequencePrediction,
)


class TestMonoModel:
    @pytest.mark.parametrize(
        ("config_cls", "model_cls", "problem_type", "criterion"),
        [
            (RnaBertConfig, RnaBertForSequencePrediction, "binary", F.binary_cross_entropy_with_logits),
            (BertConfig, BertForSequenceClassification, "binary", F.binary_cross_entropy_with_logits),
            (BertConfig, BertForSequenceClassification, None, F.mse_loss),
        ],
    )
    @pytest.mark.parametrize("use_pretrained", [False, True])
    def test_weighted_loss(self, tmp_path, config_cls, model_cls, problem_type, criterion, use_pretrained):
        config = config_cls(
            vocab_size=16, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16, num_labels=1
        )
        model_cls(config).save_pretrained(tmp_path)
        model = MonoModel(
            backbone={"sequence": {"name": str(tmp_path), "use_pretrained": use_pretrained}},
            heads={
                "activity": {"type": "sequence", "problem_type": problem_type, "num_labels": 1, "loss_weight": 0.25}
            },
        ).eval()

        labels = torch.tensor([0.0, 1.0])
        sequence = torch.tensor([[1, 6, 7, 2], [1, 7, 6, 2]])
        output = model(sequence=sequence, activity=labels)["activity"]

        expected = criterion(output.logits.squeeze(-1), labels)
        torch.testing.assert_close(output.loss, expected * 0.25)
        torch.testing.assert_close(output.to_tuple(), (output.loss, output.logits))
        result = model(sequence=sequence, activity=labels, return_dict=False)["activity"]
        torch.testing.assert_close(result, output.to_tuple())

    @pytest.mark.parametrize(
        "model_cls, options, scale",
        [
            (
                RnaBertForSequencePrediction,
                {
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "intermediate_size": 16,
                    "head": {"problem_type": "multiclass", "loss_weight": 0.25},
                },
                0.25,
            ),
            (
                MtSpliceForSequencePrediction,
                {"num_blocks": 1, "head": {"problem_type": "multiclass", "loss_weight": 0.5}},
                0.5,
            ),
        ],
    )
    def test_class_weights(self, tmp_path, model_cls, options, scale):
        config = model_cls.config_class(hidden_size=8, num_labels=2, **options)
        model_cls(config).save_pretrained(tmp_path)
        loss = {"weight": torch.tensor([1.0, 3.0]), "reduction": "sum"}
        model = MonoModel(
            backbone={"sequence": {"name": str(tmp_path)}},
            heads={"y": {"type": "sequence", "loss": loss}},
        ).eval()
        labels = torch.tensor([0, 1])
        ids = torch.tensor([[1, 2, 3, 2], [1, 3, 2, 2]])
        output = model(sequence=ids, y=labels)["y"]
        expected = scale * F.cross_entropy(output.logits, labels, **loss)
        torch.testing.assert_close(output.loss, expected)

    @pytest.mark.parametrize(
        "labels, criterion, options",
        [
            (torch.tensor([0, 1, -7]), F.cross_entropy, {"ignore_index": -7}),
            (torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]), F.binary_cross_entropy_with_logits, {}),
        ],
    )
    def test_inferred_class_weights(self, tmp_path, labels, criterion, options):
        config = BertConfig(
            vocab_size=16, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16
        )
        pretrained = BertForSequenceClassification(config).eval()
        pretrained.save_pretrained(tmp_path)
        loss = {"weight": torch.tensor([1.0, 3.0]), **options}
        model = MonoModel(
            backbone={"sequence": {"name": str(tmp_path)}},
            heads={"y": {"type": "sequence", "loss": loss}},
        ).eval()
        ids = torch.tensor([[1, 6, 7, 2], [1, 7, 6, 2], [1, 8, 9, 2]])
        output = model(sequence=ids, y=labels)["y"]
        expected = pretrained(ids).logits
        torch.testing.assert_close(output.logits, expected)
        torch.testing.assert_close(output.loss, criterion(expected, labels, **loss))
        result = model(sequence=ids, y=labels, return_dict=False)["y"]
        torch.testing.assert_close(result, output.to_tuple())

    @pytest.mark.parametrize("weighted", [False, True])
    def test_token_loss(self, tmp_path, weighted):
        config = BertConfig(
            vocab_size=16, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16
        )
        BertForTokenClassification(config).bfloat16().save_pretrained(tmp_path)
        options = {"weight": [1.0, 3.0]} if weighted else {}
        model = MonoModel(
            backbone={"sequence": {"name": str(tmp_path)}}, heads={"y": {"type": "token", "loss": options}}
        ).eval()
        ids = NestedTensor([torch.tensor([1, 6, 7, 2]), torch.tensor([1, 7, 2])])
        labels = NestedTensor([torch.tensor([0, 1, 1, 0]), torch.tensor([1, 0, 1])])
        output = model(sequence=ids, y=labels)["y"]
        weight = output.logits.new_tensor(options["weight"]) if weighted else None
        torch.testing.assert_close(output.loss, F.cross_entropy(output.logits[ids.mask], labels.concat, weight=weight))

    def test_checkpoint_round_trip(self, tmp_path):
        config = BertConfig(
            vocab_size=16,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            initializer_range=0.1,
        )
        config.save_pretrained(tmp_path)
        kwargs = {
            "backbone": {"sequence": {"name": str(tmp_path), "use_pretrained": False}},
            "heads": {"activity": {"type": "sequence"}},
        }
        model = MonoModel(**kwargs).eval()
        bare = BertForSequenceClassification(config).eval()
        bare.load_state_dict(model.state_dict())
        nested = torch.nn.Sequential(MonoModel(**kwargs)).eval()
        nested.load_state_dict(torch.nn.Sequential(model).state_dict())

        sequence = torch.tensor([[1, 6, 7, 2], [1, 7, 2, 0]])
        expected = bare(sequence, attention_mask=sequence.ne(0)).logits
        torch.testing.assert_close(nested[0](sequence=sequence)["activity"].logits, expected)


class TestPolyModel:
    @pytest.fixture
    def backbone(self, tmp_path):
        BertConfig(vocab_size=16, hidden_size=8, num_attention_heads=2).save_pretrained(tmp_path)
        return {"sequence": {"type": "onehot", "pretrained": str(tmp_path)}}

    def test_nested_contacts(self, backbone):
        model = PolyModel(
            backbone=backbone,
            heads={"contact": {"type": "contact.logits.linear", "num_labels": 1, "problem_type": "binary"}},
        ).eval()
        sequence = NestedTensor([torch.tensor([1, 6, 7, 8, 9, 2]), torch.tensor([1, 6, 7, 2])])
        labels = NestedTensor([torch.zeros(6, 6, 1), torch.zeros(4, 4, 1)])

        output = model(sequence, contact=labels)["contact"]

        assert [logits.shape for logits in output.logits.unbind()] == [(6, 6, 1), (4, 4, 1)]
        logits = torch.cat([item.flatten() for item in output.logits.unbind()])
        torch.testing.assert_close(output.loss, F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits)))

    def test_padded_batch(self, backbone):
        heads = {"activity": {"type": "sequence"}, "pairs": {"type": "contact.logits.linear"}}
        model = PolyModel(backbone=backbone, heads=heads).eval()
        ids = torch.tensor([[1, 6, 2, 9], [1, 6, 7, 2]])
        expected = model(ids[:1, :3])
        output = model(NestedTensor(ids.unbind()), attention_mask=ids.ne(9))

        for name in expected:
            torch.testing.assert_close(output[name].logits[0], expected[name].logits[0])

    def test_cat_neck(self, backbone):
        model = PolyModel(
            backbone=backbone,
            neck={"type": "cat", "num_discrete": 0, "num_continuous": 2},
            heads={"activity": {"type": "sequence", "num_labels": 1}, "site": {"type": "token", "num_labels": 2}},
        ).eval()
        continuous = torch.randn(2, 2, requires_grad=True)
        output = model(torch.tensor([[1, 6, 7], [1, 7, 6]]), continuous=continuous)

        assert output["activity"].logits.shape == (2, 1)
        assert output["site"].logits.shape == (2, 3, 2)
        for prediction in output.values():
            gradient = torch.autograd.grad(prediction.logits.sum(), continuous, retain_graph=True)[0]
            assert gradient.abs().sum() > 0

    def test_bert_neck(self, backbone):
        model = PolyModel(
            backbone=backbone,
            neck={"type": "bert", "num_layers": 1, "num_continuous": 2},
            heads={"site": {"type": "token", "num_labels": 2}},
        ).eval()
        sequence = NestedTensor([torch.tensor([1, 6, 7, 2]), torch.tensor([1, 7, 2])])
        features = torch.randn(2, 2, 8)
        expected = model(sequence[1][None], continuous=features[1:])["site"].logits[0]

        for batch in (sequence.tensor, sequence):
            output = model(batch, continuous=features)["site"]
            torch.testing.assert_close(output.logits[1][:3], expected)
