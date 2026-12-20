# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule

# This file is part of MultiMolecule.

# MultiMolecule is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# MultiMolecule is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://multimolecule.danling.org/about/license-faq>.


import os
from functools import partial

import pyarrow as pa
import pytest
import torch
from danling import NestedTensor
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from multimolecule import Dataset, RnaTokenizer, Task, TaskLevel, TaskType, defaults
from multimolecule.tokenisers.rna.utils import get_alphabet


def test_dataset_options():
    names = {"seq": "custom"}
    tokenizer = RnaTokenizer(model_max_length=32)
    data = {"seq": ["ACGU", "ACGA"], "y": [0, 1]}
    short = Dataset(data, split="train", tokenizer=tokenizer, column_names_map=names, max_seq_length=5)
    full = Dataset(data, split="train", tokenizer=tokenizer)

    assert names == {"seq": "custom"}
    assert len(short[0]["custom"]) == 5
    assert len(full[0]["sequence"]) == 6


def test_unbounded_fast_tokenizer():
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"ACGU": 0})))
    dataset = Dataset({"sequence": ["ACGU"]}, split="train", tokenizer=tokenizer)

    assert dataset[0]["sequence"].tolist() == [0]


@pytest.mark.parametrize("preprocess", [True, False])
def test_pretokenized_features(preprocess):
    data = {
        "sequence": ["ACG", "UGU"],
        "input_ids": [[6, 7, 8], [9, 8, 9]],
        "attention_mask": [[1, 1, 1], [1, 1, 1]],
        "y": [4, 3],
    }
    dataset = Dataset(
        data, split="train", tokenizer=RnaTokenizer(), column_names_map={"input_ids": "aux"}, preprocess=preprocess
    )
    batch = dataset[:]

    assert dataset.feature_cols == ["sequence", "aux", "attention_mask"]
    assert dataset.label_cols == ["y"]
    assert batch["aux"].tolist() == data["input_ids"]
    assert batch["attention_mask"].tolist() == data["attention_mask"]
    assert batch["y"].tolist() == [1, 0]


@pytest.mark.parametrize("id_cols", [None, []])
def test_keep_identifiers(id_cols):
    dataset = Dataset(
        {"id": [0, 1], "sequence": ["ACGU", "UGCA"]},
        split="train",
        tokenizer=RnaTokenizer(),
        id_cols=id_cols,
        ignored_cols=[],
    )
    assert dataset.id_cols == (["id"] if id_cols is None else [])
    assert dataset[:]["id"].tolist() == [0, 1]


def test_column_conflict():
    dataset = Dataset({"sequence": ["ACG", "UGU"], "y": [0, 1]}, tokenizer=RnaTokenizer())
    with pytest.raises(ValueError):
        dataset.rename_columns({"y": "sequence"})


@pytest.mark.parametrize("preprocess", [True, False])
class TestLabels:
    def test_indices(self, preprocess):
        tokenizer = RnaTokenizer()
        data = {"sequence": ["ACGU", "UGCA", "AAGU"], "label": [4, 3, 4]}
        dataset = Dataset(data, tokenizer=tokenizer, indices=[2, 0], preprocess=preprocess)
        batch = dataset[:]
        assert batch["sequence"].tolist() == tokenizer(["AAGU", "ACGU"])["input_ids"]
        assert batch["label"].tolist() == [1, 1]

    def test_sequence_labels(self, tmp_path, preprocess):
        path = tmp_path / "train.csv"
        path.write_text("sequence,family\nACGU,RF00002\nAGC,RF00001\nUGCA,RF00003\n")
        dataset = Dataset(str(path), tokenizer=RnaTokenizer(), preprocess=preprocess)
        assert dataset.tasks["family"] == Task(TaskType.MultiClass, TaskLevel.Sequence, 3)
        assert dataset[:]["family"].tolist() == [1, 0, 2]

    def test_sparse_labels(self, preprocess):
        labels = [None] * 2048 + ["RF00002", "RF00001"]
        data = {"sequence": ["ACGU"] * len(labels), "family": labels}
        dataset = Dataset(data, tokenizer=RnaTokenizer(), preprocess=preprocess)
        assert dataset[-3:]["family"].tolist() == [-100, 1, 0]

    def test_large_strings(self, preprocess):
        data = pa.table(
            {"sequence": pa.array(["ACGU"], pa.large_string()), "label": pa.array(["KNNK"], pa.large_string())}
        )
        dataset = Dataset(data, split="train", tokenizer=RnaTokenizer(), preprocess=preprocess)
        assert dataset.tasks["label"] == Task(TaskType.Binary, TaskLevel.Token)
        assert dataset[0]["label"].tolist() == [0, 1, 1, 0]

    def test_token_labels(self, preprocess):
        data = {"sequence": ["ACGU", "UGCA"], "label": [list("KNNK"), list("KKKK")]}
        dataset = Dataset(data, tokenizer=RnaTokenizer(), preprocess=preprocess)
        assert dataset[:]["label"].squeeze(-1).tolist() == [[0, 1, 1, 0], [0, 0, 0, 0]]

    def test_renamed_columns(self, preprocess):
        task = Task(TaskType.MultiClass, TaskLevel.Sequence, 3)
        dataset = Dataset(
            pa.table({"id": [1, 2], "strand": ["ACGU", "UGCA"], "y": [4, 3]}),
            split="train",
            tokenizer=RnaTokenizer(),
            column_names_map={"id": "sample", "y": "target"},
            auto_rename_label_col=True,
            tasks={"target": task},
            discrete_map={"target": {4: 2, 3: 1}},
            preprocess=preprocess,
        )
        assert dataset.feature_cols == ["sequence"]
        assert set(dataset[:]) == {"sequence", "target"}
        dataset.rename_column("target", "activity")
        assert dataset.tasks["activity"] == task
        assert dataset.discrete_map["activity"] == {4: 2, 3: 1}
        assert dataset[:]["activity"].tolist() == [2, 1]

    @pytest.mark.parametrize(
        "task, labels",
        [
            (Task(TaskType.Regression, TaskLevel.Sequence), [10, 100, 1000]),
            (Task(TaskType.Binary, TaskLevel.Sequence), [1, 1]),
            (Task(TaskType.Binary, TaskLevel.Sequence), [True, True]),
            (Task(TaskType.MultiClass, TaskLevel.Sequence, 4), [1, 3, -100]),
        ],
    )
    def test_numeric_targets(self, task, labels, preprocess):
        dataset = Dataset(
            {"sequence": ["ACGU"] * len(labels), "label": labels},
            split="validation",
            tokenizer=RnaTokenizer(),
            tasks={"label": task},
            preprocess=preprocess,
        )
        assert dataset[:]["label"].tolist() == labels

    def test_ignore_index(self, preprocess):
        dataset = Dataset(
            {"sequence": ["ACGU"], "label": [[2, -100, 3, 2]]},
            split="train",
            tokenizer=RnaTokenizer(),
            preprocess=preprocess,
        )
        assert dataset[0]["label"].tolist() == [0, -100, 1, 0]

    @pytest.mark.parametrize("padding", ["left", "right"])
    @pytest.mark.parametrize("side, window", [("left", slice(1, 4)), ("right", slice(3))])
    def test_padded_truncation(self, preprocess, padding, side, window):
        tokenizer = RnaTokenizer(padding_side=padding, truncation_side=side)
        sequences = ["ACGU", "ACGUAC"]
        encoded = tokenizer(sequences, padding=True)
        labels = [1, 0, 1, 1]
        padded = labels + [-100, -100] if padding == "right" else [-100, -100] + labels
        contacts = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        dataset = Dataset(
            {
                "sequence": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "label": [padded, [0, 1, 0, 1, 0, 1]],
                "contact": [contacts.tolist(), torch.eye(6).tolist()],
            },
            sequence_cols=["sequence"],
            tokenizer=tokenizer,
            preprocess=preprocess,
            max_seq_length=5,
        )
        batch = dataset[:]
        assert batch["sequence"].tolist() == tokenizer(sequences, truncation=True, max_length=5)["input_ids"]
        assert batch["attention_mask"].tolist() == [[1] * 5] * 2
        assert batch["label"][0].tolist() == labels[window]
        torch.testing.assert_close(batch["contact"][0], contacts[window, window])

    @pytest.mark.parametrize("encoded", [False, True])
    @pytest.mark.parametrize("side, window", [("left", slice(2, None)), ("right", slice(5))])
    def test_truncate_kmers(self, preprocess, encoded, side, window):
        tokenizer = RnaTokenizer(nmers=3, truncation_side=side)
        sequence = "ACGUACG"
        labels = [1, 0, 0, 1, 1, 0, 1]
        data = tokenizer([sequence], padding="max_length", max_length=9) if encoded else {"input_ids": [sequence]}
        dataset = Dataset(
            {**data, "label": [labels]},
            sequence_cols=["input_ids"],
            tokenizer=tokenizer,
            preprocess=preprocess,
            max_seq_length=5,
        )
        sample = dataset[0]
        assert sample["sequence"].tolist() == tokenizer(sequence[window])["input_ids"]
        assert sample["label"].tolist() == labels[window]

    def test_truncate_unknown_base(self, preprocess):
        tokenizer = RnaTokenizer(
            get_alphabet("nucleobase", prepend_tokens=[]), unk_token="N", pad_token="N", truncation_side="left"
        )
        encoded = tokenizer(["ACGN"], padding="max_length", max_length=6)
        dataset = Dataset(
            {**encoded, "label": [[0, 1, 0, 1]]},
            sequence_cols=["input_ids"],
            tokenizer=tokenizer,
            max_seq_length=3,
            preprocess=preprocess,
        )
        sample = dataset[0]
        assert sample["sequence"].tolist() == tokenizer("CGN")["input_ids"]
        assert sample["label"].tolist() == [1, 0, 1]

    @pytest.mark.parametrize("encoded", [False, True])
    @pytest.mark.parametrize(
        "side, truncation, window",
        [("left", True, slice(1, None)), ("right", True, slice(3)), ("right", False, slice(None))],
    )
    def test_truncation(self, preprocess, encoded, side, truncation, window):
        tokenizer = RnaTokenizer(truncation_side=side)
        sequence = tokenizer("ACGU")["input_ids"] if encoded else "ACGU"
        labels = [0, 1, 1, 0]
        contacts = torch.zeros(4, 4, dtype=torch.long)
        contacts[0, 2] = contacts[2, 0] = 1
        dataset = Dataset(
            {"sequence": [sequence], "label": [labels], "contact": [contacts.tolist()]},
            split="train",
            sequence_cols=["sequence"],
            tokenizer=tokenizer,
            preprocess=preprocess,
            truncation=truncation,
            max_seq_length=5,
        )
        assert dataset.tasks["label"] == Task(TaskType.Binary, TaskLevel.Token)
        sample = dataset[0]
        assert sample["sequence"].tolist() == tokenizer("ACGU"[window])["input_ids"]
        assert sample["label"].tolist() == labels[window]
        torch.testing.assert_close(sample["contact"], contacts[window, window])


class TestRNADataset:

    root = os.path.join("data", "rna")

    @pytest.mark.parametrize("preprocess", [True, False])
    def test_5utr(self, preprocess: bool, monkeypatch):
        monkeypatch.setattr(defaults, "SEQUENCE_COL_NAME", "input_ids")
        file = os.path.join(self.root, "5utr.csv")
        dataset = Dataset(file, split="train", preprocess=preprocess, auto_rename_sequence_col=True)
        task = Task(type=TaskType.Regression, level=TaskLevel.Sequence)
        batch = dataset[:3]
        assert isinstance(batch["input_ids"], NestedTensor)
        assert batch["input_ids"].dtype == torch.long
        assert batch["label"].dtype == torch.float32
        assert batch["label"].tolist() == pytest.approx([-1.78122399, -0.2756428, -1.14822587])
        assert dataset.tasks["label"] == task
        assert not dataset.discrete_map

    @pytest.mark.parametrize("preprocess", [True, False])
    def test_ncrna(self, preprocess: bool):
        file = os.path.join(self.root, "ncrna.csv")
        dataset = Dataset(file, split="train", preprocess=preprocess, auto_rename_label_col=True)
        task = Task(type=TaskType.MultiClass, level=TaskLevel.Sequence, num_labels=13)
        batch = dataset[:3]
        assert [len(row) for row in batch["sequence"]] == [125, 120, 131]
        assert batch["labels"].dtype == torch.long
        assert batch["labels"].tolist() == [0, 0, 0]
        assert dataset.tasks["labels"] == task
        assert not dataset.discrete_map

    @pytest.mark.parametrize("preprocess", [True, False])
    def test_rnaswitches(self, preprocess: bool):
        file = os.path.join(self.root, "rnaswitches.csv")
        label_cols = ["ON", "OFF", "ON_OFF"]
        dataset = Dataset(file, split="train", preprocess=preprocess, label_cols=label_cols)
        task = Task(type=TaskType.Regression, level=TaskLevel.Sequence)
        batch = dataset[:3]
        assert [batch[name][0].item() for name in label_cols] == pytest.approx([1.0, 0.46203694, 0.98852867])
        for t in dataset.tasks.values():
            assert t == task
        assert not dataset.discrete_map

    @pytest.mark.parametrize("preprocess", [True, False])
    def test_modifications(self, preprocess: bool):
        file = os.path.join(self.root, "modifications.json")
        dataset = Dataset(file, split="train", preprocess=preprocess)
        task = Task(type=TaskType.MultiLabel, level=TaskLevel.Sequence, num_labels=12)
        labels = dataset[:3]["label"]
        assert labels.dtype == torch.long
        assert labels.shape == (3, 12)
        assert dataset.tasks["label"] == task
        assert not dataset.discrete_map

    @pytest.mark.parametrize("preprocess", [True, False])
    def test_degradation(self, preprocess: bool):
        file = os.path.join(self.root, "degradation.json")
        feature_cols = ["sequence"]
        label_cols = ["reactivity", "deg_Mg_pH10", "deg_Mg_50C", "deg_pH10", "deg_50C"]
        dataset = Dataset(
            file,
            split="train",
            preprocess=preprocess,
            feature_cols=feature_cols,
            label_cols=label_cols,
        )
        task = Task(type=TaskType.Regression, level=TaskLevel.Sequence, num_labels=68)
        batch = dataset[:3]
        for name in label_cols:
            assert batch[name].dtype == torch.float32
            assert batch[name].shape == (3, 68)
        for t in dataset.tasks.values():
            assert t == task
        assert not dataset.discrete_map

    @pytest.mark.parametrize("preprocess", [True, False])
    def test_spliceai(self, preprocess: bool):
        file = os.path.join(self.root, "spliceai.json")
        feature_cols = ["sequence"]
        label_cols = ["splice_ai"]
        dataset = Dataset(
            file,
            split="train",
            preprocess=preprocess,
            feature_cols=feature_cols,
            label_cols=label_cols,
        )
        task = Task(type=TaskType.Binary, level=TaskLevel.Token, num_labels=1)
        batch = dataset[:3]
        assert batch["splice_ai"].dtype == torch.long
        assert [len(row) - 2 for row in batch["sequence"]] == [len(row) for row in batch["splice_ai"]]
        for t in dataset.tasks.values():
            assert t == task
        assert not dataset.discrete_map


class TestSyntheticDataset:

    root = os.path.join("data", "synthetic")

    def test_null(self):
        file = os.path.join(self.root, "null.csv")
        dataset_factory = partial(Dataset, file, split="train")
        dataset = dataset_factory(nan_process="ignore")
        assert len(dataset) == 67
        with pytest.raises(ValueError):
            dataset_factory(nan_process="error")
        dataset = dataset_factory(nan_process="fill", fill_value=0)
        assert dataset[0]["label"] == 0
        dataset = dataset_factory(nan_process="fill", fill_value=1)
        assert dataset[0]["label"] == 1
        dataset = dataset_factory(nan_process="drop")
        assert len(dataset) == 61

    def test_rna_task_recognition_json(self):
        file = os.path.join(self.root, "rna.json")
        dataset = Dataset(file, split="train")
        assert dataset.tasks["sequence_binary"] == Task(type=TaskType.Binary, level=TaskLevel.Sequence, num_labels=1)
        assert dataset.tasks["sequence_multiclass"] == Task(
            type=TaskType.MultiClass, level=TaskLevel.Sequence, num_labels=7
        )
        assert dataset.tasks["sequence_multilabel"] == Task(
            type=TaskType.MultiLabel, level=TaskLevel.Sequence, num_labels=7
        )
        assert dataset.tasks["sequence_multireg"] == Task(
            type=TaskType.Regression, level=TaskLevel.Sequence, num_labels=7
        )
        assert dataset.tasks["sequence_regression"] == Task(
            type=TaskType.Regression, level=TaskLevel.Sequence, num_labels=1
        )
        assert dataset.tasks["nucleotide_binary"] == Task(type=TaskType.Binary, level=TaskLevel.Token, num_labels=1)
        assert dataset.tasks["nucleotide_multiclass"] == Task(
            type=TaskType.MultiClass, level=TaskLevel.Token, num_labels=5
        )
        assert dataset.tasks["nucleotide_multilabel"] == Task(
            type=TaskType.MultiLabel, level=TaskLevel.Token, num_labels=5
        )
        assert dataset.tasks["nucleotide_multireg"] == Task(
            type=TaskType.Regression, level=TaskLevel.Token, num_labels=5
        )
        assert dataset.tasks["nucleotide_regression"] == Task(
            type=TaskType.Regression, level=TaskLevel.Token, num_labels=1
        )
        assert dataset.tasks["contact_binary"] == Task(type=TaskType.Binary, level=TaskLevel.Contact, num_labels=1)
        assert dataset.tasks["contact_multiclass"] == Task(
            type=TaskType.MultiClass, level=TaskLevel.Contact, num_labels=3
        )
        assert dataset.tasks["contact_multilabel"] == Task(
            type=TaskType.MultiLabel, level=TaskLevel.Contact, num_labels=3
        )
        assert dataset.tasks["contact_multireg"] == Task(
            type=TaskType.Regression, level=TaskLevel.Contact, num_labels=3
        )
        assert dataset.tasks["contact_regression"] == Task(
            type=TaskType.Regression, level=TaskLevel.Contact, num_labels=1
        )


class TestHuggingFaceDataset:
    def test_structure_annotations(self, tmp_path):
        (tmp_path / "test.csv").write_text(
            "sequence,secondary_structure,structural_annotation,functional_annotation\n"
            "ACGUACG,(.....),BEHIMSX,NKKKKNN\n"
            "ACGU,....,EEEE,NNNN\n"
        )
        with pytest.warns(UserWarning):
            dataset = Dataset(str(tmp_path), split="test", preprocess=True, tokenizer=RnaTokenizer())
        batch = dataset[:]
        assert isinstance(batch["secondary_structure"], NestedTensor)
        assert dataset[0]["secondary_structure"].dtype == torch.bool
        assert [len(row) for row in batch["sequence"]] == [9, 6]
        assert [tuple(item.shape) for item in batch["secondary_structure"]] == [(7, 7), (4, 4)]
        assert batch["secondary_structure"][0][0, 6]
        assert dataset.tasks["secondary_structure"] == Task("binary", "contact", 1)
        assert dataset.discrete_map["structural_annotation"] == {"B": 0, "E": 1, "H": 2, "I": 3, "M": 4, "S": 5, "X": 6}
        assert dataset.discrete_map["functional_annotation"] == {"K": 0, "N": 1}
