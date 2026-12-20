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
from typing import Any, Tuple

import pyarrow as pa
import pyarrow.compute as pc
from pyarrow import Array, ChunkedArray, ListArray
from torch import Tensor

from multimolecule import defaults
from multimolecule.tasks import Task, TaskLevel, TaskType


def no_collate(batch: Any) -> Any:
    return batch


def infer_task(
    sequence: Array | ChunkedArray,
    column: Array | ChunkedArray | ListArray,
    *,
    seq_length_offset: int | None = 0,
    ignore_index: int | None = -100,
    lengths: Sequence[int] | None = None,
) -> Task:
    """Infer the task from full sequences and labels."""
    flattened, levels = flatten_column(column)
    dtype = flattened.type
    num_elem = len(sequence)
    if lengths is None:
        num_tokens, num_contacts = get_num_tokens(sequence, seq_length_offset)
    else:
        num_tokens, num_contacts = sum(lengths), sum(length**2 for length in lengths)

    if levels == 0 and len(sequence) == len(column):
        level = TaskLevel.Sequence
        num_labels = len(flattened) // num_elem
    elif levels > 0:
        if len(flattened) % num_contacts == 0:
            level = TaskLevel.Contact
            num_labels = len(flattened) // num_contacts
        elif len(flattened) % num_tokens == 0:
            level = TaskLevel.Token
            num_labels = len(flattened) // num_tokens
        elif len(flattened) % num_elem == 0:
            level = TaskLevel.Sequence
            num_labels = len(flattened) // num_elem
        else:
            raise ValueError("Unable to infer task: unsupported column structure")
    else:
        raise ValueError("Unable to infer task: unsupported column structure")

    if pa.types.is_floating(dtype):
        return Task(TaskType.Regression, level=level, num_labels=num_labels)
    if pa.types.is_integer(dtype):
        elems = pc.filter(flattened, pc.not_equal(flattened, ignore_index)) if ignore_index is not None else flattened
        unique = elems.unique()
        if len(unique) == 2:
            if len(flattened) in (num_elem, num_tokens, num_contacts):
                return Task(TaskType.Binary, level=level, num_labels=1)
            return Task(TaskType.MultiLabel, level=level, num_labels=num_labels)
        if len(unique) / len(column) > defaults.LABLE_TYPE_THRESHOLD:
            return Task(TaskType.Regression, level=level, num_labels=num_labels)
        return Task(TaskType.MultiClass, level=level, num_labels=len(unique))
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
        num_tokens_flattened, num_contacts_flattened = get_num_tokens(flattened)
        if num_tokens_flattened == num_tokens:
            level = TaskLevel.Token
        elif num_contacts_flattened == num_contacts:
            level = TaskLevel.Contact
        else:
            level = TaskLevel.Sequence
        num_labels = len(_unique_labels(flattened, level))
        if num_labels > 2:
            return Task(TaskType.MultiClass, level=level, num_labels=num_labels)
        return Task(TaskType.Binary, level=level)
    raise ValueError(f"Unable to infer task: unsupported dtype {dtype}")


def _unique_labels(column: Array, level: TaskLevel | None) -> set:
    if level != TaskLevel.Sequence and (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
        return {char for value in column if value.is_valid for char in value.as_py()}
    return set(column.unique().drop_null().to_pylist())


def infer_discrete_map(
    column: Array | ChunkedArray | ListArray, task: Task | None = None
) -> dict[str | int, int] | None:
    if pa.types.is_floating(column.type) or (task is not None and task.type == TaskType.Regression):
        return None
    flattened, _ = flatten_column(column)
    if pa.types.is_floating(flattened.type) or pa.types.is_boolean(flattened.type):
        return None
    unique = _unique_labels(flattened, task.level if task is not None else None)
    if task is not None and pa.types.is_integer(flattened.type):
        unique.discard(-100)
        num_classes = task.num_labels if task.type == TaskType.MultiClass else 2
        if all(0 <= label < num_classes for label in unique):
            return None
    ret = {j: i for i, j in enumerate(sorted(unique))}
    if list(ret.keys()) == list(ret.values()):
        return None
    return ret


def map_value(value: Any, mapping: Mapping[str | int, int] | None, task: Task | None = None) -> Any:
    if mapping is None:
        return value
    if value is None:
        return None
    if isinstance(value, list):
        return [map_value(i, mapping, task) for i in value]
    if isinstance(value, str) and task is not None and task.level == TaskLevel.Sequence:
        return mapping[value]
    if isinstance(value, Iterable):
        return [None if i is None else mapping[i] for i in value]
    if value == -100 and value not in mapping:
        return value
    return mapping[value]


def truncate_value(
    value: Any, max_seq_length: int, level: TaskLevel | None = None, truncation_side: str = "right"
) -> Any:
    window = slice(-max_seq_length, None) if truncation_side == "left" and max_seq_length else slice(max_seq_length)
    if level == TaskLevel.Token:
        return value[window]
    if level == TaskLevel.Contact:
        if isinstance(value, Tensor):
            return value[window, window]
        return [row[window] for row in value[window]]
    return value


def truncate_batch(
    value: Any, max_seq_length: int, level: TaskLevel | None = None, truncation_side: str = "right"
) -> Any:
    if isinstance(value, list):
        return [truncate_value(item, max_seq_length, level, truncation_side) for item in value]
    return truncate_value(value, max_seq_length, level, truncation_side)


def flatten_column(
    column: Array | ChunkedArray | ListArray, truncation: bool = False, max_seq_length: int | None = None
) -> Tuple[Array, int]:
    levels = 0
    if isinstance(column, ChunkedArray):
        column = column.combine_chunks()
    while (
        pa.types.is_list(column.type) or pa.types.is_large_list(column.type) or pa.types.is_fixed_size_list(column.type)
    ):
        if truncation and max_seq_length is not None and 0 < max_seq_length < 2**32:
            column = pc.list_slice(column, 0, max_seq_length)
        column = column.flatten()
        levels += 1
    return column, levels


def get_num_tokens(sequence: Array | ChunkedArray, seq_length_offset: int | None = 0) -> Tuple[int, int]:
    """Count tokens and contacts, excluding the specified number of special tokens per encoded sequence.

    >>> sequence = pa.array([[6, 7, 8, 9]])
    >>> get_num_tokens(sequence)
    (4, 16)
    >>> get_num_tokens(sequence, seq_length_offset=None)
    (4, 16)
    >>> get_num_tokens(sequence, seq_length_offset=2)
    (2, 4)
    """
    if pa.types.is_string(sequence.type) or pa.types.is_large_string(sequence.type):
        lengths = pc.utf8_length(sequence).to_pylist()
        return sum(lengths), sum(length**2 for length in lengths)
    return compute_sums(sequence, 0 if seq_length_offset is None else seq_length_offset)


def compute_sums(sequence, seq_length_offset):
    total_sum, total_squared_sum = 0, 0
    for i in sequence:
        length_adjusted = len(i) - seq_length_offset
        total_sum += length_adjusted
        total_squared_sum += length_adjusted**2
    return total_sum, total_squared_sum
