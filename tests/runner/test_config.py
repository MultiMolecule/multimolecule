# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule

from multimolecule import Config


def test_backbone_interpolation():
    config = Config(pretrained="model", data=".")
    config.network.backbone.sequence.name = "${pretrained}/backbone"
    config.boot()
    assert config.pretrained == "model"
    assert config.network.backbone.sequence.name == "model/backbone"


def test_local_checkpoint_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "weights.pt").touch()
    config = Config(pretrained="weights.pt", data=".")
    config.boot()
    assert config.name.startswith(f"{tmp_path.name}--weights-")


def test_checkpoint_alias(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.touch()
    alias = tmp_path / "best.pt"
    alias.symlink_to(checkpoint)
    config = Config(pretrained=str(alias), data=".")
    config.boot()
    assert config.name.startswith(f"{tmp_path.name}--best-")
