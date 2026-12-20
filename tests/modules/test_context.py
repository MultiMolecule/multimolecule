# MultiMolecule
# Copyright (C) 2024-Present MultiMolecule

from functools import partial

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from multimolecule.modules.context import checkpoint_with_batch_norm


def test_checkpoint_autocast():
    model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
    run = partial(checkpoint, use_reentrant=False, context_fn=lambda: (torch.autocast("cpu"), torch.autocast("cpu")))
    output = checkpoint_with_batch_norm(run, model, torch.randn(8, 4))
    output.sum().backward()

    assert output.dtype == torch.bfloat16
    assert model[1].num_batches_tracked == 1
