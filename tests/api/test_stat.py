# MultiMolecule
# Copyright (C) 2024-Present MultiMolecule

import pytest

from multimolecule.api.stat import get_result_stat


@pytest.fixture
def experiments(tmp_path):
    for name in ("started", "partial"):
        run = tmp_path / name
        run.mkdir()
        (run / "run.log").touch()
    (tmp_path / "started/checkpoint.pt").touch()
    (tmp_path / "partial/best.json").write_text("{}")
    (tmp_path / "complete").mkdir()
    (tmp_path / "complete/best.json").write_text('{"index": 1, "id": "complete"}')
    (tmp_path / "complete/trainer.yaml").write_text("pretrained: model\nseed: 1\n")
    return tmp_path


def test_remove_empty(experiments):
    (experiments / "running").mkdir()
    (experiments / "running/trainer.yaml").touch()
    results = get_result_stat(experiments)
    assert [result.id for result in results] == ["complete"]
    assert {path.name for path in experiments.iterdir()} == {"running", "complete"}


def test_keep_empty(experiments):
    results = get_result_stat(experiments, remove_empty=False)
    assert [result.id for result in results] == ["complete"]
    assert (experiments / "started/checkpoint.pt").exists()
    assert (experiments / "partial/best.json").exists()


@pytest.mark.parametrize("pretrained", ["tokenizer", "null"])
def test_backbone_name(experiments, pretrained):
    (experiments / "complete/trainer.yaml").write_text(
        f"pretrained: {pretrained}\nseed: 1\nnetwork:\n  backbone:\n    sequence:\n      name: org/model/\n"
    )
    (result,) = get_result_stat(experiments, remove_empty=False)
    assert result.pretrained == "model"
