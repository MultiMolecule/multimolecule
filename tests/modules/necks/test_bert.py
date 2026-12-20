# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule

from __future__ import annotations

import torch

from multimolecule.modules.necks import BERTNeck


class TestBERTNeck:
    def test_single_token_preserves_rank(self):
        neck = BERTNeck(0, 0, embed_dim=8, attention_heads=2, num_layers=1, max_length=4).eval()
        tokens = torch.randn(2, 1, 8)

        output = neck(cls_token=tokens[:, 0], all_tokens=tokens)

        assert output.cls_token.shape == (2, 8)
        assert output.all_tokens.shape == (2, 1, 8)
        torch.testing.assert_close(output.cls_token, output.all_tokens[:, 0])

    def test_empty_sequence(self):
        neck = BERTNeck(0, 0, embed_dim=8, attention_heads=2, num_layers=1, max_length=4)
        tokens = torch.randn(2, 3, 8, requires_grad=True)
        mask = torch.tensor([[True, True, True], [False, False, False]])
        output = neck(all_tokens=tokens, attention_mask=mask).all_tokens
        output[0, 0, 0].backward()

        torch.testing.assert_close(tokens.grad[1], torch.zeros_like(tokens[1]))
