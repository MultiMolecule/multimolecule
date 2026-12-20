# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule

import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification

from multimolecule import MODELS


class TestModelRegistry:
    @pytest.fixture
    def pretrained(self, tmp_path):
        config = BertConfig(
            vocab_size=16, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16
        )
        pretrained = BertForSequenceClassification(config).eval()
        pretrained.save_pretrained(tmp_path)
        return pretrained

    @pytest.mark.parametrize("checkpoint", [False, True])
    def test_preserves_pretrained_classifier(self, tmp_path, pretrained, checkpoint):
        sequence = {"name": str(tmp_path), "gradient_checkpoint": checkpoint}
        model = MODELS.build(backbone={"sequence": sequence}, heads={"activity": {"type": "sequence"}}).eval()
        ids = torch.tensor([[1, 6, 7, 2]])

        torch.testing.assert_close(model(sequence=ids)["activity"].logits, pretrained(ids).logits)
        pretrained.load_state_dict(model.state_dict())

    @pytest.mark.parametrize("options", [{"type": "Bert"}, {"dropout": 0.1}])
    def test_encoder_options(self, tmp_path, pretrained, options):
        sequence = {"name": str(tmp_path), **options}
        with pytest.raises(ValueError):
            MODELS.build(backbone={"sequence": sequence}, heads={"activity": {"type": "sequence"}})
