# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule

from __future__ import annotations

import pytest
import torch
from danling import NestedTensor
from transformers import BertConfig, BertModel

from multimolecule import RnaBertConfig
from multimolecule.modules.backbones import SequenceBackbone


class TestSequenceBackbone:
    def test_preserves_nested_tokens(self, tmp_path):
        BertConfig(vocab_size=16, hidden_size=8).save_pretrained(tmp_path)
        config = {"type": "onehot", "pretrained": tmp_path, "dropout": 0.1}
        model = SequenceBackbone(config).eval()
        inputs = NestedTensor([torch.tensor([1, 6, 7]), torch.tensor([1, 6])])

        output, _ = model(inputs)

        assert config["dropout"] == 0.1
        assert isinstance(output["last_hidden_state"], NestedTensor)
        assert [row.shape for row in output["last_hidden_state"].unbind()] == [(3, 8), (2, 8)]

    def test_native_sdpa_preserves_lengths(self, tmp_path):
        config = RnaBertConfig(hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
        config.save_pretrained(tmp_path)
        model = SequenceBackbone({"name": str(tmp_path), "use_pretrained": False, "attn_implementation": "sdpa"}).eval()
        inputs = NestedTensor([torch.tensor([1, 6, 7, 2]), torch.tensor([1, 6, 2])])

        output, _ = model(inputs)

        assert isinstance(output["last_hidden_state"], NestedTensor)
        for ids, hidden in zip(inputs.unbind(), output["last_hidden_state"].unbind()):
            single, _ = model(ids[None])
            torch.testing.assert_close(hidden, single["last_hidden_state"][0])

    @pytest.mark.parametrize("model_type,use_pretrained", [(None, True), ("Bert", False)])
    def test_bert_masks_padding(self, tmp_path, model_type, use_pretrained):
        config = BertConfig(
            vocab_size=16, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16
        )
        BertModel(config).save_pretrained(tmp_path)
        model = SequenceBackbone({"type": model_type, "name": str(tmp_path), "use_pretrained": use_pretrained}).eval()
        inputs = NestedTensor([torch.tensor([1, 6]), torch.tensor([1, 6, 7])])

        expected, _ = model(inputs[0][None])
        mask = inputs.nested_like(inputs.mask)
        for output, _ in (model(inputs), model(inputs.tensor), model(inputs, attention_mask=mask)):
            torch.testing.assert_close(output["last_hidden_state"][0, :2], expected["last_hidden_state"][0])
            torch.testing.assert_close(output["pooler_output"][0], expected["pooler_output"][0])
