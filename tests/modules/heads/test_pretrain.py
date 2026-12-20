# MultiMolecule
# Copyright (C) 2024-Present MultiMolecule

import torch
from torch.nn import functional as F

from multimolecule.models import PreTrainedConfig
from multimolecule.modules.heads import MaskedLMHead, MaskedLMHeadConfig


def test_weighted_loss():
    config = PreTrainedConfig(hidden_size=4, vocab_size=8)
    head = MaskedLMHead(config, head_config=MaskedLMHeadConfig(loss_weight=0.25))
    labels = torch.tensor([[-100, 6, 7, -100]])
    output = head({"last_hidden_state": torch.randn(1, 4, 4)}, labels=labels)
    torch.testing.assert_close(output.loss, F.cross_entropy(output.logits[0], labels[0]) * 0.25)


def test_disabled_loss():
    config = PreTrainedConfig(hidden_size=4, vocab_size=8)
    head = MaskedLMHead(config, head_config=MaskedLMHeadConfig(loss_weight=0.0))
    hidden = torch.randn(1, 4, 4, requires_grad=True)
    output = head({"last_hidden_state": hidden}, labels=torch.full((1, 4), -100))
    output.loss.backward()

    assert output.loss.item() == 0
    torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))
