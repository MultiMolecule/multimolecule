# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule

import sys
from contextlib import ExitStack

import pytest
import torch

from multimolecule import Config
from multimolecule.api.run import prepare_config


@pytest.mark.parametrize("tf32, reduced", [(True, False), (False, True)])
def test_precision_settings(tmp_path, monkeypatch, tf32, reduced):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path.parent))
    monkeypatch.setattr(sys, "argv", ["mmtrain", "--config", "config.yaml"])
    (tmp_path / "config.yaml").write_text("pretrained: model\ndata: .\n")
    matmul = torch.backends.cuda.matmul
    settings = [
        (torch.backends.cudnn, "allow_tf32", tf32),
        (matmul, "allow_tf32", tf32),
        (matmul, "allow_fp16_reduced_precision_reduction", reduced),
        (matmul, "allow_bf16_reduced_precision_reduction", reduced),
    ]
    with ExitStack() as stack:
        for backend, name, value in settings:
            stack.callback(setattr, backend, name, getattr(backend, name))
            setattr(backend, name, not value)

        prepare_config(Config(allow_tf32=tf32, reduced_precision_reduction=reduced))

        for backend, name, value in settings:
            assert getattr(backend, name) == value
