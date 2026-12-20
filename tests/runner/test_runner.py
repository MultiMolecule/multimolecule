# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule

import json
from contextlib import closing
from pathlib import Path

import datasets
import pytest
import torch
from transformers import BertConfig, BertForTokenClassification

from multimolecule import Config, RnaBertConfig, RnaBertForSequencePrediction, RnaTokenizer, Runner


@pytest.fixture
def config(tmp_path):
    model = tmp_path / "model"
    RnaTokenizer().save_pretrained(model)
    model_config = RnaBertConfig(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        head={"bias": False, "transform": "nonlinear", "transform_act": "relu", "layer_norm_eps": 1e-3},
    )
    RnaBertForSequencePrediction(model_config).save_pretrained(model)
    return Config(
        pretrained=str(model),
        training=False,
        data={"root": str(tmp_path), "sequence_cols": ["sequence"]},
        dataloader={"batch_size": 2, "num_workers": 0},
        workspace={"root": str(tmp_path / "runs")},
        logging={"enabled": False},
        tensorboard={"enabled": False},
        device="cpu",
    )


class TestInference:
    @pytest.mark.parametrize("split", ["infer", "inference"])
    def test_unlabeled(self, config, tmp_path, split):
        (tmp_path / "samples.csv").write_text("sequence\nACG\nACGU\nACGUA\n")
        config.data[split] = "samples.csv"
        config.network.heads = {"activity": {"type": "sequence", "problem_type": "binary", "num_labels": 1}}

        with closing(Runner(config)) as runner:
            predictions = runner.infer()

        assert len(predictions) == 3
        assert all(isinstance(value, float) for value in predictions)

    def test_multiple_labels(self, config, tmp_path):
        (tmp_path / "samples.csv").write_text("sequence,a,b\nACG,1,10\nACGU,0,20\nACGUA,1,20\n")
        (tmp_path / "unlabeled.csv").write_text("sequence\nACG\n")
        (tmp_path / "partial.csv").write_text("sequence,b\nACG,20\nACGU,20\n")
        config.data.column_names_map = {"a": "activity", "b": "binding"}
        config.data.validation = "unlabeled.csv"
        config.data.test = "partial.csv"
        config.data.infer = "samples.csv"

        with closing(Runner(config)) as runner:
            result = runner.infer()
            partial = runner.infer("test")

        assert partial.activity.label == []
        assert partial.binding.label == [1, 1]
        assert result.activity.label == [1, 0, 1]
        assert result.binding.label == [0, 1, 1]
        assert len(result.activity.predict) == len(result.binding.predict) == 3

    @pytest.mark.parametrize("nested", [False, True])
    def test_checkpoint_predictions(self, config, tmp_path, nested):
        (tmp_path / "samples.csv").write_text("sequence,y\nACGU,0\nACGA,1\n")
        config.data.infer = "samples.csv"
        config.network.heads = {"y": {"problem_type": "binary"}}
        model = RnaBertForSequencePrediction.from_pretrained(config.pretrained)
        inputs = RnaTokenizer()(["ACGU", "ACGA"], return_tensors="pt")
        expected = model(**inputs).logits.squeeze(-1).tolist()
        if nested:
            config.network.backbone.sequence.name = config.pretrained
            config.pretrained = None

        with closing(Runner(config)) as runner:
            result = runner.infer()

        assert result.predict == pytest.approx(expected, abs=1e-6)

    @pytest.fixture
    def bert(self, config):
        model = BertForTokenClassification(
            BertConfig(
                vocab_size=28,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_labels=1,
            )
        ).eval()
        model.save_pretrained(config.pretrained)
        return model

    @pytest.mark.parametrize("head", ["token", "token.single"])
    def test_external_tokens(self, config, tmp_path, head, bert):
        sequences = ["ACG", "ACGU", "U"]
        labels = [[0, 1, 0], [1, 0, 0, 1], [1]]
        (tmp_path / "tokens.json").write_text(json.dumps({"sequence": sequences, "y": labels}))
        config.data.infer = "tokens.json"
        config.network.heads = {"y": {"type": head}}
        with closing(Runner(config)) as runner:
            result = runner.infer()

        assert result.label == labels
        for sequence, scores in zip(sequences, result.predict):
            expected = bert(**RnaTokenizer()(sequence, return_tensors="pt")).logits[0, 1:-1, 0]
            torch.testing.assert_close(torch.tensor(scores), expected)

    def test_multitask_tokens(self, config, tmp_path, bert):
        sequences = ["ACG", "ACGU", "U"]
        labels = {"sequence": sequences, "site": [[0, 1, 0], [1, 0, 0, 1], [1]], "activity": [0, 1, 0]}
        (tmp_path / "valid.json").write_text(json.dumps(labels))
        (tmp_path / "samples.json").write_text(json.dumps({"sequence": sequences}))
        config.data.validation = "valid.json"
        config.data.infer = "samples.json"

        with closing(Runner(config)) as runner:
            expected = runner.infer("validation").site.predict
            actual = runner.infer().site

        assert list(map(len, actual)) == list(map(len, sequences))
        assert actual == expected

    def test_tokenizer_source(self, config, tmp_path):
        (tmp_path / "samples.csv").write_text("sequence,y\nACGT,0\nACGA,1\n")
        config.data.infer = "samples.csv"
        config.network.backbone.sequence.name = config.pretrained
        config.pretrained = str(tmp_path / "tokenizer")
        tokenizer = RnaTokenizer(replace_T_with_U=False)
        tokenizer.save_pretrained(config.pretrained)

        with closing(Runner(config)) as runner:
            checkpoint = runner.state_dict()

        with closing(Runner.from_checkpoint(checkpoint)) as restored:
            assert restored.tokenizer("ACGT").input_ids == tokenizer("ACGT").input_ids

    @pytest.fixture
    def training(self, config, tmp_path):
        (tmp_path / "train.csv").write_text("sequence,y\nACG,10\nACGU,20\nACGUU,10\nACG,20\n")
        config.training = True
        config.data.train = "train.csv"
        return config

    def test_unlabeled_split(self, training, tmp_path):
        (tmp_path / "samples.csv").write_text("sequence\nACG\nACGU\nACGUA\n")
        training.data.infer = "samples.csv"
        training.data.preprocess = True

        with closing(Runner(training)) as runner:
            predictions = runner.infer()

        assert len(predictions) == 3

    def test_validation_loss(self, config, tmp_path):
        (tmp_path / "valid.csv").write_text("sequence,a,b\nACG,1.5,0.2\nACC,2.0,\nACU,0.1,0.9\n")
        config.data.validation = "valid.csv"
        config.data.nan_process = "ignore"
        config.network.heads = {"a": {"criterion": "rmse", "loss_weight": 0.25}, "b": {"loss_weight": 0.75}}

        with closing(Runner(config)) as runner:
            result = runner.evaluate().validation

        assert result.loss == pytest.approx(0.25 * result.a.rmse.item() + 0.75 * result.b.mse.item())

    @pytest.mark.parametrize("weights, smoothing", [([1.0, 2.0, 3.0], 0.0), ([0.0, 1.0, 0.0], 0.2)])
    def test_weighted_loss(self, config, tmp_path, weights, smoothing):
        (tmp_path / "valid.csv").write_text("sequence,y\n" + "ACG,0\nACU,2\nACC,1\n" * 2)
        config.data.validation = "valid.csv"
        head = {
            "num_labels": 3,
            "problem_type": "multiclass",
            "loss": {"weight": weights, "label_smoothing": smoothing},
        }
        model_config = RnaBertConfig.from_pretrained(config.pretrained, num_labels=3, head=head)
        RnaBertForSequencePrediction(model_config).save_pretrained(config.pretrained)
        # The saved class weights take precedence over new defaults.
        head["loss"] = {"weight": [1.0, 2.0, 9.0], "label_smoothing": smoothing}
        model = RnaBertForSequencePrediction.from_pretrained(config.pretrained, head=head)
        model.save_pretrained(config.pretrained)

        with closing(Runner(config)) as runner:
            loss = runner.evaluate().validation.loss

        inputs = RnaTokenizer()(["ACG", "ACC", "ACU"], return_tensors="pt")
        expected = model(**inputs, labels=torch.arange(3)).loss
        assert loss == pytest.approx(expected.item())

    def test_labeled_score(self, training, tmp_path):
        (tmp_path / "infer.csv").write_text("sequence\nACG\nACGU\n")
        training.data.infer = "infer.csv"
        training.data.test = "train.csv"

        with closing(Runner(training)) as runner:
            assert runner.score_split == "test"

    @pytest.mark.parametrize("split", ["validation", "infer"])
    def test_split_labels(self, training, tmp_path, split):
        (tmp_path / "samples.csv").write_text("sequence,y\nACG,20\nACGU,20\nACGUU,20\n")
        training.data[split] = "samples.csv"
        training.data.column_names_map = {"y": "activity"}
        training.network.heads = {"activity": {"problem_type": "binary"}}

        with closing(Runner(training)) as runner:
            result = runner.infer(split)

        assert result.label == [1, 1, 1]
        assert len(result.predict) == 3

    @pytest.mark.parametrize("ema", [False, True])
    def test_saved_predictions(self, training, tmp_path, ema):
        (tmp_path / "valid.csv").write_text("sequence,y\nACG,20\nACGU,20\n")
        training.data.validation = "valid.csv"
        training.epochs = 2
        training.ema.enabled = ema
        with closing(Runner(training)) as trainer:
            trainer.train()
            expected = trainer.infer("validation")
            checkpoint = Path(trainer.workspace.dir) / "checkpoints" / "latest.pth"

        config = Config.from_yaml(checkpoint.parent.parent / "trainer.yaml")
        config.training = False
        config.ema.enabled = False
        config.checkpoint = str(checkpoint)
        with closing(Runner(config)) as runner:
            result = runner.infer("validation")
            assert result.label == [1, 1]
            assert result.predict == pytest.approx(expected.predict)

    def test_split_aliases(self, config, monkeypatch):
        splits = {
            "train": datasets.Dataset.from_dict({"sequence": ["ACG", "AGU", "ACU"], "y": [0, 1, 0]}),
            "test": datasets.Dataset.from_dict({"sequence": ["AUG", "GCU"], "y": [1, 0]}),
        }
        monkeypatch.setattr("multimolecule.data.dataset.get_dataset_split_names", lambda root: list(splits))
        monkeypatch.setattr(datasets, "load_dataset", lambda root, split: splits[split])
        config.training = True
        config.data.root = "example/dataset"
        config.data.train = "test"
        config.data.validation = "train"

        with closing(Runner(config)) as runner:
            assert runner.train_splits == ["train"]
            assert runner.infer("validation").label == [0, 1, 0]

    @pytest.mark.parametrize("column", ["id", "other"])
    def test_train_shards(self, config, tmp_path, column):
        (tmp_path / "train-00000-of-00002.csv").write_text(f"sequence,y,{column}\nACG,10,1\nACGU,10,2\nAGC,5,\n")
        (tmp_path / "train-00001-of-00002.csv").write_text(f"sequence,y,{column}\nACU,20,a\nACGUU,20,b\n")
        (tmp_path / "validation.csv").write_text("sequence,y\nACG,20\nACGU,10\n")
        config.training = True
        config.data.nan_process = "drop"
        if column == "other":
            config.data.ignored_cols = [column]
            config.data.train = "train-00000-of-00002.csv"
            config.data.test = "train-00001-of-00002.csv"
            config.data.validation = "validation.csv"
            config.train_splits = ["train", "test"]

        with closing(Runner(config)) as runner:
            assert runner.infer("validation").label == [1, 0]
