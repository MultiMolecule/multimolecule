# MultiMolecule
# Copyright (C) 2024-Present MultiMolecule

import torch

from multimolecule.modules.functional import token_dropout


def test_token_dropout_precision():
    embeddings = torch.full((2, 3, 1), 2.25, dtype=torch.float16)
    tokens = torch.tensor([[1, 2, 3], [1, 4, 3]])
    output = token_dropout(embeddings, tokens, attention_mask=None, mask_token_id=4)

    expected = embeddings * 0.88
    expected[1] /= 1 - embeddings.new_tensor(1) / 3
    expected[1, 1] = 0
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
