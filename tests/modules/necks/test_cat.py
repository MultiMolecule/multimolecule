# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule

from __future__ import annotations

import pytest
import torch

from multimolecule.modules.necks import CatNeck


class TestCatNeck:
    @pytest.mark.parametrize(("discrete", "continuous"), [(0, 0), (2, 0), (0, 3), (2, 3)])
    def test_appends_sequence_features(self, discrete, continuous):
        neck = CatNeck(embed_dim=8, num_discrete=discrete, num_continuous=continuous)
        tokens = torch.randn(2, 4, 8)
        features = torch.randn(2, discrete + continuous)

        output = neck(
            cls_token=tokens[:, 0],
            all_tokens=tokens,
            discrete=features[:, :discrete] if discrete else None,
            continuous=features[:, discrete:] if continuous else None,
        )

        assert output.cls_token.shape == (2, neck.out_channels)
        assert output.all_tokens.shape == (2, 4, neck.out_channels)
        torch.testing.assert_close(output.cls_token, torch.cat((tokens[:, 0], features), -1))
        for row in output.all_tokens.unbind(1):
            torch.testing.assert_close(row[:, 8:], features)
