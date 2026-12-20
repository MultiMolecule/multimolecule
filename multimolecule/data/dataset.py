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


from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from typing import Any, List, Tuple
from warnings import warn

import danling as dl
import datasets
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import torch
from chanfig import NestedDict
from danling import NestedTensor
from datasets import get_dataset_split_names
from datasets.table import Table
from numpy import random
from packaging.version import parse as parse_version
from pandas import DataFrame
from torch import Tensor
from torch.utils import data
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from multimolecule import defaults
from multimolecule.tasks import Task, TaskLevel, TaskType
from multimolecule.tokenisers.dna.utils import NUCLEOBASE_ALPHABET as DNA_MINIMAL_ALPHABET
from multimolecule.tokenisers.dna.utils import STANDARD_ALPHABET as DNA_COMPLETE_ALPHABET
from multimolecule.tokenisers.dot_bracket.utils import DOT_BRACKET_ALPHABET as DB_MINIMAL_ALPHABET
from multimolecule.tokenisers.dot_bracket.utils import STANDARD_ALPHABET as DB_COMPLETE_ALPHABET
from multimolecule.tokenisers.protein.utils import AMINO_ACID_ALPHABET as PROTEIN_MINIMAL_ALPHABET
from multimolecule.tokenisers.protein.utils import STANDARD_ALPHABET as PROTEIN_COMPLETE_ALPHABET
from multimolecule.tokenisers.rna.utils import NUCLEOBASE_ALPHABET as RNA_MINIMAL_ALPHABET
from multimolecule.tokenisers.rna.utils import STANDARD_ALPHABET as RNA_COMPLETE_ALPHABET
from multimolecule.utils import dot_bracket_to_contact_map

from .registry import DATASETS
from .utils import flatten_column, infer_discrete_map, infer_task, map_value, truncate_batch, truncate_value

alphabets = {
    "dna": {
        "complete": DNA_COMPLETE_ALPHABET,
        "minimal": DNA_MINIMAL_ALPHABET,
    },
    "rna": {
        "complete": RNA_COMPLETE_ALPHABET,
        "minimal": RNA_MINIMAL_ALPHABET,
    },
    "protein": {
        "complete": PROTEIN_COMPLETE_ALPHABET,
        "minimal": PROTEIN_MINIMAL_ALPHABET,
    },
    "na": {
        "complete": DNA_COMPLETE_ALPHABET + RNA_COMPLETE_ALPHABET,
        "minimal": DNA_MINIMAL_ALPHABET + RNA_MINIMAL_ALPHABET,
    },
}

datasets.disable_progress_bars()


def _discrete_feature(feature, task: Task | None):
    if isinstance(feature, (datasets.List, datasets.LargeList)):
        return replace(feature, feature=_discrete_feature(feature.feature, task))
    ids = datasets.Value("int64")
    if feature.dtype in ("string", "large_string") and (task is None or task.level != TaskLevel.Sequence):
        return datasets.List(ids)
    return ids


@DATASETS.register("auto", default=True)
class Dataset(datasets.Dataset):
    r"""
    A [`datasets.Dataset`][] that tokenizes sequences and infers a prediction task for each label column.

    Args:
        data: Local file, Hugging Face dataset ID, Arrow table, DataFrame, dictionary or list.
        split: Dataset split to load.
        feature_cols: Input columns. Inferred when omitted.
        label_cols: Target columns. Inferred when omitted.
        id_cols: Identifier columns. Inferred when omitted.
        sequence_cols: Columns containing strings or token IDs already formatted by the tokenizer.
        ignored_cols: Columns omitted from batches and automatic label detection. Defaults to the identifier columns.
        auto_rename_sequence_col: Rename the single sequence column to `multimolecule.defaults.SEQUENCE_COL_NAME`.
        auto_rename_label_col: Rename a single label column to `multimolecule.defaults.LABEL_COL_NAME`. Off by default.
        column_names_map: Rename matching source columns in each split. Explicit names take precedence.
        tasks: Tasks keyed by final label names. Inferred when omitted.
        discrete_map: Class IDs keyed by final column names. Reuse the training split's mappings on other splits.
        sequence_type: Sequence type used to select the default tokenizer.
        tokenizer: Tokenizer instance. Takes precedence over `pretrained`.
        pretrained: Tokenizer name or path. Defaults to the tokenizer for the inferred sequence type.
        truncation: Truncate sequences and their token or contact labels to fit `max_seq_length`. Defaults to `True`.
        max_seq_length: Token limit including special tokens. Defaults to the tokenizer's `model_max_length`.
        nan_process: How to handle missing or infinite values. One of `ignore` (default), `error`, `drop` or `fill`.
        fill_value: Replacement for missing values when `nan_process="fill"`. Defaults to 0.
        info: Hugging Face dataset metadata.
        indices: Row indices or an Arrow index table.
        fingerprint: Dataset fingerprint.
        preprocess: Tokenize and transform data at construction time. By default, transformations run on access.
        train: Whether this is a training split. Inferred from `split` when omitted.
    """

    _id_cols: List
    _feature_cols: List
    _label_cols: List

    _sequence_cols: List
    _encoded_cols: List
    _secondary_structure_cols: List
    _sequence_type: str

    _tasks: NestedDict[str, Task]
    _discrete_map: Mapping

    tokenizer: PreTrainedTokenizerBase
    truncation: bool = True
    max_seq_length: int
    seq_length_offset: int = 0

    preprocess: bool = False
    auto_rename_sequence_col: bool = True
    auto_rename_label_col: bool = False
    column_names_map: Mapping[str, str] | None = None
    ignored_cols: List[str] = []

    def __init__(
        self,
        data: Table | pa.Table | DataFrame | dict | list | str,
        split: datasets.NamedSplit | None = None,
        feature_cols: List | None = None,
        label_cols: List | None = None,
        id_cols: List | None = None,
        sequence_cols: List | None = None,
        ignored_cols: List | None = None,
        auto_rename_sequence_col: bool | None = None,
        auto_rename_label_col: bool | None = None,
        column_names_map: Mapping[str, str] | None = None,
        tasks: Mapping[str, Task] | None = None,
        discrete_map: Mapping[str, Mapping[str | int, int]] | None = None,
        sequence_type: str | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        pretrained: str | None = None,
        truncation: bool | None = None,
        max_seq_length: int | None = None,
        nan_process: str = "ignore",
        fill_value: str | int | float = 0,
        info: datasets.DatasetInfo | None = None,
        indices: Sequence | Table | None = None,
        fingerprint: str | None = None,
        preprocess: bool | None = None,
        train: bool | None = None,
    ):
        arrow_table, split = self.build_table(
            data, split, feature_cols, label_cols, nan_process=nan_process, fill_value=fill_value
        )
        if indices is not None and not isinstance(indices, (Table, pa.Table)):
            indices = pa.Table.from_arrays([pa.array(indices, type=pa.uint32())], names=["index"])
        super().__init__(
            arrow_table=arrow_table, split=split, info=info, indices_table=indices, fingerprint=fingerprint
        )
        self.post_init(
            feature_cols=feature_cols,
            label_cols=label_cols,
            id_cols=id_cols,
            sequence_cols=sequence_cols,
            ignored_cols=ignored_cols,
            tasks=tasks,
            discrete_map=discrete_map,
            auto_rename_sequence_col=auto_rename_sequence_col,
            auto_rename_label_col=auto_rename_label_col,
            column_names_map=column_names_map,
            sequence_type=sequence_type,
            tokenizer=tokenizer,
            pretrained=pretrained,
            truncation=truncation,
            max_seq_length=max_seq_length,
            preprocess=preprocess,
            train=train,
        )

    @classmethod
    def build_table(
        cls,
        data: Table | pa.Table | DataFrame | dict | list | str,
        split: datasets.NamedSplit | None = None,
        feature_cols: List | None = None,
        label_cols: List | None = None,
        nan_process: str | None = "ignore",
        fill_value: str | int | float = 0,
    ) -> Tuple[Table | pa.Table, datasets.NamedSplit | None]:
        splits = ()
        if isinstance(data, str):
            with suppress(FileNotFoundError):
                splits = get_dataset_split_names(data)
        if isinstance(data, str) and splits:
            data, split = cls._build_table_from_datasets(data, split, splits)
        else:
            data, split = cls._build_table_from_local_dataset(data, split)
        if feature_cols is not None and label_cols is not None:
            data = data.select(feature_cols + label_cols)
        data = cls.process_nan(data, nan_process=nan_process, fill_value=fill_value)
        return data, split

    @staticmethod
    def _build_table_from_datasets(
        data: str,
        split: datasets.NamedSplit | None = None,
        splits: Sequence[datasets.NamedSplit] | None = None,
    ) -> Tuple[datasets.table.Table, datasets.NamedSplit]:
        if not splits:
            splits = get_dataset_split_names(data)
        if split is None:
            if len(splits) != 1:  # type: ignore[arg-type]
                raise ValueError(f"Found multiple splits in the dataset: {splits}, but split is not specified.")
            split = splits[0]  # type: ignore[index]
        if split not in splits:  # type: ignore[operator]
            raise ValueError(f"Found the following splits in the dataset: {splits}, but {split} is not one of them.")
        return datasets.load_dataset(data, split=split).data, split

    @staticmethod
    def _build_table_from_local_dataset(
        data: Table | pa.Table | DataFrame | dict | list | str,
        split: datasets.NamedSplit | None = None,
    ) -> Tuple[Table | pa.Table, datasets.NamedSplit | None]:
        if isinstance(data, (Table, pa.Table)):
            return data, split
        if isinstance(data, str):
            data = dl.load_pandas(data)
        if isinstance(data, dict):
            return pa.Table.from_pydict(data), split
        if isinstance(data, list):
            return pa.Table.from_pylist(data), split
        if isinstance(data, DataFrame):
            data = data.loc[:, ~data.columns.str.contains("^Unnamed")]
            # If there are None values in the dataset, we replace them with nan and process them later at once.
            data = data.fillna(float("nan"))
            pd_version = parse_version(pd.__version__)
            if pd_version >= parse_version("2.1.0"):
                data = data.map(lambda x: [float("nan") if i is None else i for i in x] if isinstance(x, list) else x)
            else:
                data = data.applymap(
                    lambda x: [float("nan") if i is None else i for i in x] if isinstance(x, list) else x
                )
            return pa.Table.from_pandas(data, preserve_index=False), split
        raise ValueError(f"Unsupported data type: {type(data)}")

    def post_init(
        self,
        feature_cols: List | None = None,
        label_cols: List | None = None,
        id_cols: List | None = None,
        sequence_cols: List | None = None,
        ignored_cols: List | None = None,
        tasks: Mapping[str, Task] | None = None,
        discrete_map: Mapping[str, Mapping[str | int, int]] | None = None,
        auto_rename_sequence_col: bool | None = None,
        auto_rename_label_col: bool | None = None,
        column_names_map: Mapping[str, str] | None = None,
        sequence_type: str | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        pretrained: str | None = None,
        max_seq_length: int | None = None,
        truncation: bool | None = None,
        preprocess: bool | None = None,
        train: bool | None = None,
    ) -> None:
        r"""
        Identify columns, configure tokenization and tasks, and set up batch transforms.
        """

        # Process columns
        self.ignored_cols = ignored_cols or []
        self.identify_special_cols(
            feature_cols=feature_cols,
            label_cols=label_cols,
            id_cols=id_cols,
            sequence_cols=sequence_cols,
            sequence_type=sequence_type,
        )
        if ignored_cols is None:
            self.ignored_cols = self.id_cols
        if auto_rename_sequence_col is not None:
            self.auto_rename_sequence_col = auto_rename_sequence_col
        if auto_rename_label_col is not None:
            self.auto_rename_label_col = auto_rename_label_col
        names = {src: dst for src, dst in (column_names_map or {}).items() if src in self.column_names}
        if self.auto_rename_sequence_col:
            if len(self.sequence_cols) != 1:
                raise ValueError("auto_rename_sequence_col can only be used when there is exactly one sequence column.")
            names.setdefault(self.sequence_cols[0], defaults.SEQUENCE_COL_NAME)
        if self.auto_rename_label_col and len(self.label_cols) == 1:
            names.setdefault(self.label_cols[0], defaults.LABEL_COL_NAME)
        self.column_names_map = names
        if names:
            self.rename_columns(names)

        # Initialize tokenizer
        if tokenizer is None:
            if not pretrained:
                if not self.sequence_type:
                    raise ValueError("Either pretrained or sequence_type must be specified.")
                pretrained = "multimolecule/" + self.sequence_type.lower()
            tokenizer = AutoTokenizer.from_pretrained(pretrained)
        if max_seq_length is None:
            max_seq_length = tokenizer.model_max_length
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        if truncation is not None:
            self.truncation = truncation
        self.seq_length_offset = tokenizer.num_special_tokens_to_add(pair=False)
        self._kmer_overlap = 0 if getattr(tokenizer, "codon", False) else getattr(tokenizer, "nmers", 1) - 1
        self._fixed_levels = (TaskLevel.Contact,) if self._kmer_overlap else (TaskLevel.Contact, TaskLevel.Token)

        if tasks is not None:
            self.tasks = {name: tasks[name] for name in self.label_cols}
        else:
            self.infer_tasks()
        if discrete_map is not None:
            self._discrete_map = {name: discrete_map[name] for name in self.data_cols if name in discrete_map}
        if train is None:
            train = self.split is not None and self.split.lower() in defaults.TRAIN_SPLITS
        self.train = train

        # Preprocess
        if preprocess is not None:
            self.preprocess = preprocess
        if self.preprocess:
            # Infer class IDs before map materializes the selected rows.
            discrete_map = self.discrete_map
            self.update(self.map(self.tokenization))
            if self.secondary_structure_cols:
                self.update(self.map(self.convert_secondary_structure))
            if discrete_map:
                # A batch of missing labels cannot establish the type of the mapped class IDs.
                features = self.features
                for name in discrete_map:
                    features[name] = _discrete_feature(features[name], self.tasks.get(name))
                self.update(self.map(self.map_discrete, batched=True, features=features))
            fn_kwargs = {
                "columns": [name for name, task in self.tasks.items() if task.level in self._fixed_levels],
                "max_seq_length": self.max_seq_length - self.seq_length_offset,
            }
            if self.truncation and fn_kwargs["columns"] and 0 < self.max_seq_length < 2**32:
                self.update(self.map(self.truncate, fn_kwargs=fn_kwargs))
        self.set_transform(self.transform)

    def transform(self, batch: Mapping) -> Mapping:
        r"""
        Default [`transform`][datasets.Dataset.set_transform].

        See Also:
            [`collate`][multimolecule.Dataset.collate]
        """
        if not self.preprocess and self.truncation:
            for col in self.sequence_cols:
                if col not in batch or (isinstance(batch[col][0], str) and not self._kmer_overlap):
                    continue
                batch = {key: list(values) for key, values in batch.items()}
                for i, ids in enumerate(batch[col]):
                    if not isinstance(ids, str) and len(ids) <= self.max_seq_length:
                        continue
                    row = {key: values[i] for key, values in batch.items()}
                    for key, value in self._truncate_sequence(row, col).items():
                        batch[key][i] = value
        return {k: self.collate(k, v) for k, v in batch.items() if k not in self.ignored_cols}

    def collate(self, col: str, data: Any) -> Tensor | NestedTensor | None:
        r"""
        Tokenize sequence columns and collate values into dense or variable-length batches.
        """
        if col in self.sequence_cols:
            if isinstance(data[0], str):
                data = self.tokenize(data)
            return NestedTensor(data)
        if not self.preprocess:
            if col in self.secondary_structure_cols:
                data = [torch.tensor(dot_bracket_to_contact_map(d)) for d in data]
            elif col in self.discrete_map:
                data = map_value(data, self.discrete_map[col], self.tasks.get(col))
            if self.truncation and col in self.tasks and self.tasks[col].level in self._fixed_levels:
                data = truncate_batch(
                    data,
                    self.max_seq_length - self.seq_length_offset,
                    self.tasks[col].level,
                    self.tokenizer.truncation_side,
                )
        if col in self.tasks or col in self.discrete_map:
            ignore_value = float("nan") if col in self.tasks and self.tasks[col].type == TaskType.Regression else -100
            data = [
                (
                    [i if i is not None else ignore_value for i in d]
                    if isinstance(d, list)
                    else d if d is not None else ignore_value
                )
                for d in data
            ]
        if isinstance(data[0], str):
            return data
        try:
            return torch.tensor(data)
        except (TypeError, ValueError):
            return NestedTensor(data)

    def infer_tasks(self, sequence_col: str | None = None) -> NestedDict:
        for col in self.label_cols:
            if col in self.tasks:
                continue
            try:
                self.tasks[col] = self.infer_task(col, sequence_col)  # type: ignore[index]
            except ValueError:
                raise ValueError(f"Unable to infer task for column {col}.")
        return self.tasks

    def infer_task(self, label_col: str, sequence_col: str | None = None) -> Task:
        if sequence_col is None:
            if len(self.sequence_cols) != 1:
                raise ValueError("sequence_col must be specified if there are multiple sequence columns.")
            sequence_col = self.sequence_cols[0]
        if label_col in self.secondary_structure_cols:
            warn(f"Inferred a binary contact task for RNA secondary structure column {label_col!r}.", stacklevel=2)
            return Task(TaskType.Binary, level=TaskLevel.Contact, num_labels=1)
        sequence = self._data.column(sequence_col)
        column = self._data.column(label_col)
        masks = self._data.column(self._mask_col) if self._mask_col in self.column_names else None
        if column.null_count:
            valid = column.is_valid()
            sequence, column = sequence.filter(valid), column.filter(valid)
            if masks is not None:
                masks = masks.filter(valid)
            if not len(column):
                raise ValueError(f"No labels for column {label_col}.")

        if pa.types.is_string(sequence.type) or pa.types.is_large_string(sequence.type):
            return infer_task(sequence, column)
        # Compare each label's outer axis with the full encoded width before removing padding.
        if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
            widths = pc.utf8_length(column)
        elif pa.types.is_nested(column.type):
            widths = pc.list_value_length(column)
        else:
            return infer_task(sequence, column, seq_length_offset=self.seq_length_offset)
        lengths = []
        for i, (ids, width) in enumerate(zip(sequence, widths)):
            length = len(ids) - self.seq_length_offset
            width = width.as_py()
            if width not in (length, length + self._kmer_overlap):
                mask = masks[i].as_py() if masks is not None else None
                length -= self._padding(ids.values.to_numpy(zero_copy_only=False), mask)
            lengths.append(width if width == length + self._kmer_overlap else length)
        return infer_task(sequence, column, lengths=lengths)

    def infer_discrete_map(self, discrete_map: Mapping | None = None):
        self._discrete_map = discrete_map or NestedDict()
        ignored_cols = set(self.discrete_map.keys()) | set(self.sequence_cols) | set(self.secondary_structure_cols)
        ignored_cols.update(self._encoded_cols)
        ignored_cols.update((self._mask_col, "alternative_attention_mask"))
        ignored_cols.update(set(self.feature_cols).intersection(defaults.SEQUENCE_COL_NAMES))
        data_cols = [i for i in self.data_cols if i not in ignored_cols]
        for col in data_cols:
            discrete_map = infer_discrete_map(self._data.column(col), self.tasks.get(col))
            if discrete_map:
                self._discrete_map[col] = discrete_map  # type: ignore[index]
        return self._discrete_map

    def __getitems__(self, keys: int | slice | Iterable[int]) -> Any:
        return self.__getitem__(keys)

    @staticmethod
    def get_id_cols(column_names: Sequence[str], id_cols: List | None = None) -> List:
        return [col for col in column_names if col.lower() in defaults.ID_COL_NAMES] if id_cols is None else id_cols

    def identify_special_cols(
        self,
        feature_cols: List | None = None,
        label_cols: List | None = None,
        id_cols: List | None = None,
        sequence_cols: List | None = None,
        sequence_type: str | None = None,
    ) -> Sequence:
        all_cols = self.data.column_names
        self._id_cols = self.get_id_cols(all_cols, id_cols)
        self._sequence_cols = list(sequence_cols) if sequence_cols else []
        self._sequence_type = sequence_type  # type: ignore[assignment]

        string_cols = [
            k
            for k, v in self.features.items()
            if k not in self.id_cols
            and v.pa_type is not None
            and (pa.types.is_string(v.pa_type) or pa.types.is_large_string(v.pa_type))
        ]
        unique_chars = {
            k: {ch for s in flatten_column(self._data.column(k))[0] if s.is_valid for ch in s.as_py()}
            for k in string_cols
        }
        unique_chars_upper = {k: {ch.upper() for ch in v} for k, v in unique_chars.items()}

        # Auto-detect sequence columns only when the caller did not provide any. When `sequence_cols` is
        # explicit, trust it; otherwise sniff each string column's character set against known alphabets,
        # skipping anything declared as a label or that looks like a secondary structure.
        if not sequence_cols:
            explicit_label_cols = set(label_cols) if label_cols else set()
            for col, chars in unique_chars_upper.items():
                if col in explicit_label_cols or col in self.ignored_cols:
                    continue
                if col.lower() in defaults.SECONDARY_STRUCTURE_COL_NAMES:
                    continue
                col_chars = unique_chars[col]
                if col_chars.issubset(DB_COMPLETE_ALPHABET) and col_chars.issuperset(DB_MINIMAL_ALPHABET):
                    continue
                for alphabet_type, alphabet in alphabets.items():
                    complete, minimal = alphabet["complete"], alphabet["minimal"]
                    if chars.issubset(complete) and chars.issuperset(minimal):
                        self._sequence_cols.append(col)
                        if self._sequence_type is None and alphabet_type != "na":
                            self._sequence_type = alphabet_type
                        break

        if not self._sequence_cols:
            raise ValueError("No sequence column found in the dataset.")

        self._secondary_structure_cols = [
            k
            for k, v in unique_chars.items()
            if k.lower() in defaults.SECONDARY_STRUCTURE_COL_NAMES
            or (v.issubset(DB_COMPLETE_ALPHABET) and v.issuperset(DB_MINIMAL_ALPHABET))
        ]

        data_cols = [i for i in all_cols if i not in self.id_cols]
        self._mask_col = "attention_mask"
        if label_cols is None:
            if feature_cols is None:
                features = {*defaults.SEQUENCE_COL_NAMES, *self.sequence_cols, self._mask_col}
                feature_cols = [col for col in data_cols if col in features]
            label_cols = [i for i in data_cols if i not in feature_cols and i not in self.ignored_cols]
        self._label_cols = label_cols
        if feature_cols is None:
            feature_cols = [i for i in data_cols if i not in self.label_cols]
        self._feature_cols = feature_cols
        self._encoded_cols = [
            col for col in feature_cols if col in defaults.SEQUENCE_COL_NAMES and col not in self.sequence_cols
        ]
        missing_feature_cols = set(self.feature_cols).difference(data_cols)
        if missing_feature_cols:
            raise ValueError(f"{missing_feature_cols} are specified in feature_cols, but not found in dataset.")
        missing_label_cols = set(self.label_cols).difference(data_cols)
        if missing_label_cols:
            raise ValueError(f"{missing_label_cols} are specified in label_cols, but not found in dataset.")
        return string_cols

    def tokenize(self, string: str) -> Tensor:
        # Tokenizers with no model limit use a sentinel too large for explicit truncation.
        limit = self.truncation and self.max_seq_length != self.tokenizer.model_max_length
        return self.tokenizer(
            string,
            return_attention_mask=False,
            truncation=self.truncation,
            max_length=self.max_seq_length if limit else None,
        )["input_ids"]

    def _boundary_tokens(self, left: bool) -> tuple:
        if left:
            return self.tokenizer.bos_token_id, self.tokenizer.cls_token_id
        return self.tokenizer.eos_token_id, self.tokenizer.sep_token_id

    def _padding(self, ids: Sequence[int], mask: Sequence[int] | None = None) -> int:
        values, pad = (ids, self.tokenizer.pad_token_id) if mask is None else (mask, 0)
        left = self.tokenizer.padding_side == "left"
        padding = 0
        while padding < len(values) and values[padding if left else -1 - padding] == pad:
            padding += 1
        # Preserve the boundary token when it doubles as padding.
        return padding - int(mask is None and padding > 0 and pad in self._boundary_tokens(left))

    def _truncate_sequence(self, data: Mapping, col: str) -> dict:
        ids = data[col]
        if isinstance(ids, str):
            width = len(ids) - self._kmer_overlap
            excess = width + self.seq_length_offset - self.max_seq_length
            return self._truncate_labels(data, width, 0, excess) if excess > 0 else {}
        excess = len(ids) - self.max_seq_length
        if not self.truncation or excess <= 0:
            return {col: ids}

        # Remove excess padding from every padded axis before truncating content.
        padding = min(self._padding(ids, data.get(self._mask_col)), excess)
        start = padding if self.tokenizer.padding_side == "left" else 0
        stop = start + len(ids) - padding
        excess -= padding
        left = self.tokenizer.truncation_side == "left"
        boundary = int(ids[start if left else stop - 1] in self._boundary_tokens(left))
        cut = start + boundary if left else stop - excess - boundary

        result = {
            key: data[key][start:cut] + data[key][cut + excess : stop] for key in (col, self._mask_col) if key in data
        }
        if padding or self._kmer_overlap:
            result.update(self._truncate_labels(data, len(ids) - self.seq_length_offset, padding, excess))
        return result

    def _truncate_labels(self, data: Mapping, width: int, padding: int, excess: int) -> dict:
        result = {}
        for name, task in self.tasks.items():
            if task.level == TaskLevel.Sequence or name not in data:
                continue
            value = data[name]
            level = TaskLevel.Token if isinstance(value, str) else task.level
            overlap = self._kmer_overlap if task.level == TaskLevel.Token else 0
            if padding and len(value) == width + overlap:
                value = truncate_value(value, len(value) - padding, level, self.tokenizer.padding_side)
            # Removing one overlapping k-mer removes one position for both token and nucleotide labels.
            if overlap and excess:
                value = truncate_value(value, len(value) - excess, level, self.tokenizer.truncation_side)
            result[name] = value
        return result

    def tokenization(self, data: Mapping) -> Mapping:
        result = {}
        for col in self.sequence_cols:
            if isinstance(data[col], str):
                result[col] = self.tokenize(data[col])
                if self.truncation and self._kmer_overlap:
                    result.update(self._truncate_sequence(data, col))
            else:
                result.update(self._truncate_sequence(data, col))
        return result

    def convert_secondary_structure(self, data: Mapping) -> Mapping:
        return {col: dot_bracket_to_contact_map(data[col]) for col in self.secondary_structure_cols}

    def map_discrete(self, data: Mapping) -> Mapping:
        return {
            name: map_value(data[name], mapping, self.tasks.get(name)) for name, mapping in self.discrete_map.items()
        }

    def truncate(self, data: Mapping, columns: List[str], max_seq_length: int) -> Mapping:
        return {
            name: truncate_value(data[name], max_seq_length, self.tasks[name].level, self.tokenizer.truncation_side)
            for name in columns
        }

    def update(self, dataset: datasets.Dataset):
        r"""
        Replace the data, formatting columns, metadata and fingerprint in place.
        """
        # pylint: disable=W0212
        # Why datasets won't support in-place changes?
        # It's just impossible to extend.
        self._format_columns = dataset._format_columns
        self._data = dataset._data
        self._indices = dataset._indices
        self._info = dataset._info
        self._fingerprint = dataset._fingerprint

    def rename_columns(self, column_mapping: Mapping[str, str], new_fingerprint: str | None = None) -> datasets.Dataset:
        conflicts = set(column_mapping.values()) & set(self.column_names).difference(column_mapping)
        if conflicts:
            raise ValueError(f"New column names {conflicts} already in the dataset.")
        dataset = super().rename_columns(column_mapping, new_fingerprint=new_fingerprint)
        return self._update_column_names(dataset, column_mapping)

    def rename_column(
        self, original_column_name: str, new_column_name: str, new_fingerprint: str | None = None
    ) -> datasets.Dataset:
        dataset = super().rename_column(original_column_name, new_column_name, new_fingerprint=new_fingerprint)
        return self._update_column_names(dataset, {original_column_name: new_column_name})

    def _update_column_names(self, dataset: datasets.Dataset, column_mapping: Mapping[str, str]) -> datasets.Dataset:
        self.update(dataset)
        self._id_cols = [column_mapping.get(i, i) for i in self.id_cols]
        self._feature_cols = [column_mapping.get(i, i) for i in self.feature_cols]
        self._label_cols = [column_mapping.get(i, i) for i in self.label_cols]
        self._sequence_cols = [column_mapping.get(i, i) for i in self.sequence_cols]
        self._encoded_cols = [column_mapping.get(i, i) for i in self._encoded_cols]
        self._mask_col = column_mapping.get(self._mask_col, self._mask_col)
        self._secondary_structure_cols = [column_mapping.get(i, i) for i in self.secondary_structure_cols]
        self.ignored_cols = [column_mapping.get(i, i) for i in self.ignored_cols]
        if hasattr(self, "_tasks"):
            self.tasks = {column_mapping.get(k, k): v for k, v in self.tasks.items()}
        if hasattr(self, "_discrete_map"):
            self._discrete_map = {column_mapping.get(k, k): v for k, v in self.discrete_map.items()}
        return self

    @staticmethod
    def process_nan(
        data: Table | pa.Table, nan_process: str | None, fill_value: str | int | float = 0
    ) -> Table | pa.Table:
        if nan_process == "ignore":
            return data
        data = data.to_pandas()
        data = data.replace([float("inf"), -float("inf")], float("nan"))
        if data.isnull().values.any():
            if nan_process is None or nan_process == "error":
                raise ValueError("NaN / inf values have been found in the dataset.")
            warn("Handling NaN or inf can change column types and inferred tasks.", stacklevel=2)
            if nan_process == "drop":
                data = data.dropna()
            elif nan_process == "fill":
                data = data.fillna(fill_value)
            else:
                raise ValueError(f"Invalid nan_process: {nan_process}")
        return pa.Table.from_pandas(data, preserve_index=False)

    @property
    def id_cols(self) -> List:
        return self._id_cols

    @property
    def data_cols(self) -> List:
        return self.feature_cols + self.label_cols

    @property
    def feature_cols(self) -> List:
        return self._feature_cols

    @property
    def label_cols(self) -> List:
        return self._label_cols

    @property
    def sequence_cols(self) -> List:
        return self._sequence_cols

    @property
    def secondary_structure_cols(self) -> List:
        return self._secondary_structure_cols

    @property
    def sequence_type(self) -> str:
        return self._sequence_type

    @property
    def tasks(self) -> NestedDict:
        if not hasattr(self, "_tasks"):
            self._tasks = NestedDict()
            return self.infer_tasks()
        return self._tasks

    @tasks.setter
    def tasks(self, tasks: Mapping):
        self._tasks = NestedDict()
        for name, task in tasks.items():
            if not isinstance(task, Task):
                task = Task(**task)
            self._tasks[name] = task

    @property
    def discrete_map(self) -> Mapping:
        if not hasattr(self, "_discrete_map"):
            return self.infer_discrete_map()
        return self._discrete_map


@DATASETS.register("sample")
class SampleDataset(data.Dataset):

    dataset: Dataset
    ratio: float | int = 1
    indices: Sequence

    def __init__(self, dataset: Dataset, ratio: float | int = 1, seed: int = 0):
        if ratio <= 0:
            raise ValueError(f"Invalid ratio: {ratio}")
        self.dataset = dataset
        self.ratio = ratio
        self.seed = seed
        self._epoch = 0
        self._access_count = 0
        self.indices = self._sample_indices()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index: int):
        if isinstance(index, (Sequence, slice)):
            return self.__getitems__(index)
        elif not isinstance(index, int):
            raise ValueError(f"Invalid index type: {type(index)}")
        index = self.indices[index]
        self._access_count += 1
        if self._access_count >= len(self):
            self.epoch += 1
        return self.dataset[index]

    def __getitems__(self, indices: Sequence | slice):
        if isinstance(indices, int):
            return self.__getitem__(indices)
        if isinstance(indices, Sequence):
            indices = [self.indices[i] for i in indices]
        elif isinstance(indices, slice):
            indices = self.indices[indices]
        else:
            raise ValueError(f"Invalid index type: {type(indices)}")
        self._access_count += len(indices)
        if self._access_count >= len(self):
            self.epoch += 1
        if hasattr(self.dataset, "__getitems__"):
            return self.dataset.__getitems__(indices)
        return [self.dataset[i] for i in indices]

    def _sample_indices(self):
        g = random.default_rng(self.seed + self.epoch)
        integer = int(self.ratio)
        decimal = self.ratio - integer
        if decimal == 0:
            return [i for i in range(len(self.dataset)) for _ in range(integer)]
        if integer == 0:
            return sorted(g.choice(range(len(self.dataset)), size=int(len(self.dataset) * decimal), replace=False))
        indices = [i for i in range(len(self.dataset)) for _ in range(integer)]
        indices.extend(g.choice(range(len(self.dataset)), size=int(len(self.dataset) * decimal), replace=False))
        return sorted(indices)

    def __getattr__(self, name: str):
        if name == "dataset":
            raise AttributeError(
                f"'{self.__class__.__name__}' object has no attribute 'dataset'. "
                "If this instance is initialized, this is probably because of multiprocessing."
            )
        if hasattr(self.dataset, name):
            return getattr(self.dataset, name)
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def __repr__(self):
        return f"{self.__class__.__name__}(dataset={self.dataset}, ratio={self.ratio}, seed={self.seed})"

    @property
    def epoch(self):
        return self._epoch

    @epoch.setter
    def epoch(self, epoch):
        self.set_epoch(epoch)

    def set_epoch(self, epoch):
        self._epoch = epoch
        self.indices = self._sample_indices()
        self._access_count = 0
