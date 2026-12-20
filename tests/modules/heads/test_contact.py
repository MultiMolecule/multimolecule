# MultiMolecule
# Copyright (C) 2024-Present MultiMolecule

import pytest
import torch
from torch.nn import functional as F

from multimolecule.models import PreTrainedConfig
from multimolecule.modules.heads import ContactAttentionHead, ContactPredictionHead, HeadConfig


@pytest.mark.parametrize("head_cls", [ContactPredictionHead, ContactAttentionHead])
@pytest.mark.parametrize("weight", [0.0, 0.25])
def test_loss_weight(head_cls, weight):
    config = PreTrainedConfig(hidden_size=4, num_hidden_layers=1, num_attention_heads=2)
    config.head = HeadConfig(problem_type="binary", loss_weight=weight)
    head = head_cls(config)
    outputs = {"last_hidden_state": torch.randn(1, 4, 4), "attentions": (torch.randn(1, 2, 4, 4),)}
    labels = torch.zeros(1, 2, 2)

    result = head(outputs, input_ids=torch.tensor([[1, 6, 7, 2]]), labels=labels)
    expected = F.binary_cross_entropy_with_logits(result.logits[0].squeeze(-1), labels[0])
    torch.testing.assert_close(result.loss, weight * expected)
