# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule
#
# This file is part of MultiMolecule.
#
# MultiMolecule is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.
#
# MultiMolecule is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# For additional terms and clarifications, please refer to our License FAQ at:
# <https://multimolecule.danling.org/about/license-faq>.

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Literal

from ..utils.rna.secondary_structure import notations
from ..utils.rna.secondary_structure.bprna import STRUCTURE_TYPE_KEYS
from .records import BpRnaRecord, InvalidStructureFile, RnaSecondaryStructureRecord

DBN = ("db", "dbn")
BPSEQ = ("bpseq",)
ST = ("st", "sta")
CT = ("ct",)


def read_dbn(path: str | Path) -> RnaSecondaryStructureRecord:
    r"""Parse a dot-bracket (.db/.dbn) file and return a single record."""

    path = Path(path)
    lines = _read_lines(path, drop_comments=True)
    if not lines:
        raise InvalidStructureFile(f"No dot-bracket records found in {path!s}")
    idx = 0
    line = lines[idx]
    id = None
    if line.startswith(">"):
        id = line[1:].strip() or None
        idx += 1
        if idx >= len(lines):
            raise InvalidStructureFile(f"Missing sequence line after defline in {path!s}")
        line = lines[idx]
    sequence = line
    idx += 1
    if idx >= len(lines):
        raise InvalidStructureFile(f"Missing dot-bracket line after sequence in {path!s}")
    dot_line = lines[idx]
    dot_bracket = dot_line
    if " " in dot_bracket or "\t" in dot_bracket:
        terms = dot_bracket.split()
        if len(terms) >= 1 and len(terms[0]) == len(sequence):
            dot_bracket = terms[0]
        else:
            raise InvalidStructureFile(f"Dot-bracket line contains unexpected whitespace in {path!s}: {dot_line}")
    if len(sequence) != len(dot_bracket):
        raise InvalidStructureFile(f"Sequence and dot-bracket lengths differ in {path!s}")
    return RnaSecondaryStructureRecord(sequence=sequence, dot_bracket=dot_bracket, id=id)


def write_dbn(record: RnaSecondaryStructureRecord, path: str | Path) -> Path:
    r"""Write a dot-bracket (.db/.dbn) file for a single record."""

    if not isinstance(record, RnaSecondaryStructureRecord):
        raise TypeError("record must be a RnaSecondaryStructureRecord")
    path = Path(path)
    with path.open("w") as fh:
        if record.id:
            fh.write(f">{record.id}\n")
        fh.write(f"{record.sequence}\n")
        fh.write(f"{record.dot_bracket}\n")
    return path


def read_bpseq(path: str | Path) -> RnaSecondaryStructureRecord:
    r"""Parse a BPSEQ file and return a record with dot-bracket notation."""

    path = Path(path)
    lines = _read_lines(path, drop_comments=True)
    if not lines:
        raise InvalidStructureFile(f"No BPSEQ records found in {path!s}")
    return _read_pair_table(lines, path.stem, "BPSEQ")


def write_bpseq(record: RnaSecondaryStructureRecord, path: str | Path) -> Path:
    r"""Write a BPSEQ file from a record with dot-bracket notation."""

    if not isinstance(record, RnaSecondaryStructureRecord):
        raise TypeError("record must be a RnaSecondaryStructureRecord")
    path = Path(path)
    partners = _pair_indices(record)
    with path.open("w") as fh:
        for idx, base in enumerate(record.sequence):
            fh.write(f"{idx + 1} {base} {partners[idx]}\n")
    return path


def read_ct(path: str | Path) -> RnaSecondaryStructureRecord:
    r"""Parse a Connect Table (.ct) file and return a record with dot-bracket notation."""

    path = Path(path)
    lines = _read_lines(path, drop_comments=False)
    if not lines:
        raise InvalidStructureFile(f"No CT records found in {path!s}")

    header = lines[0].split(None, 1)
    try:
        count = int(header[0])
    except (IndexError, ValueError) as exc:
        raise InvalidStructureFile(f"Invalid CT header in {path!s}: {lines[0]}") from exc
    if count < 0:
        raise InvalidStructureFile(f"Invalid CT length {count} in {path!s}")
    title = header[1].strip() if len(header) > 1 else ""
    record_id = _ct_header_id(title) or path.stem

    rows = len(lines) - 1
    if rows < count:
        raise InvalidStructureFile(f"CT header declares {count} positions but only {rows} rows found in {path!s}")
    return _read_pair_table(lines[1 : count + 1], record_id, "CT")


def _read_pair_table(lines: list[str], record_id: str, fmt: Literal["BPSEQ", "CT"]) -> RnaSecondaryStructureRecord:
    length = len(lines)
    sequence = [""] * length
    pair_by_index: Dict[int, int] = {}
    pair_column = 2 if fmt == "BPSEQ" else 4
    for lineno, line in enumerate(lines, 1 if fmt == "BPSEQ" else 2):
        parts = line.split()
        if fmt == "BPSEQ" and len(parts) != 3:
            raise InvalidStructureFile(f"Expected 3 columns in BPSEQ at line {lineno}: {line}")
        if fmt == "CT" and len(parts) < 5:
            raise InvalidStructureFile(f"Expected at least 5 columns in CT at line {lineno}: {line}")
        try:
            idx = int(parts[0]) - 1
            pair = int(parts[pair_column])
        except ValueError as exc:
            raise InvalidStructureFile(f"Invalid {fmt} data at line {lineno}: {line}") from exc
        if not 0 <= idx < length:
            raise InvalidStructureFile(f"Index {idx + 1} out of bounds at line {lineno}")
        if sequence[idx]:
            raise InvalidStructureFile(f"Position {idx + 1} duplicated at line {lineno}")
        sequence[idx] = parts[1]
        if pair == 0:
            continue
        if not 1 <= pair <= length:
            raise InvalidStructureFile(f"Invalid pair index {pair} at line {lineno}")
        if idx == pair - 1:
            raise InvalidStructureFile(f"Position {idx + 1} paired to itself (line {lineno})")
        pair_by_index[idx] = pair - 1

    for i, j in pair_by_index.items():
        if pair_by_index.get(j) != i:
            raise InvalidStructureFile(f"Inconsistent pairing: {i + 1} -> {j + 1} but reverse not found")

    pairs = [(i, j) for i, j in pair_by_index.items() if i < j]
    dot_bracket = notations.pairs_to_dot_bracket(pairs, length=length, unsafe=True)
    return RnaSecondaryStructureRecord(sequence="".join(sequence), dot_bracket=dot_bracket, id=record_id)


def write_ct(record: RnaSecondaryStructureRecord, path: str | Path) -> Path:
    r"""Write a Connect Table (.ct) file from a record with dot-bracket notation."""

    if not isinstance(record, RnaSecondaryStructureRecord):
        raise TypeError("record must be a RnaSecondaryStructureRecord")
    path = Path(path)
    partners = _pair_indices(record)
    id = record.id or path.stem
    length = len(record)
    with path.open("w") as fh:
        fh.write(f"{length} {id}\n")
        for idx, base in enumerate(record.sequence):
            next_idx = idx + 2 if idx + 1 < length else 0
            fh.write(f"{idx + 1} {base} {idx} {next_idx} {partners[idx]} {idx + 1}\n")
    return path


def _ct_header_id(title: str) -> str | None:
    r"""Extract a record id from a CT header title, stripping a leading energy descriptor.

    CT header titles vary by tool: ``ENERGY = -1.2  name`` (mfold/UNAFold), ``dG = -1.2 name``,
    or just ``name``. We drop a recognized energy term and keep the remainder as the id.
    """

    if not title:
        return None
    match = re.match(r"\s*(?:energy|dg|delta\s*g)\s*=\s*\S+\s*", title, flags=re.IGNORECASE)
    if match:
        title = title[match.end() :]
    title = title.strip()
    return title or None


def _read_st_record(path: Path) -> tuple[dict[str, str], RnaSecondaryStructureRecord, list[str]]:
    lines = _read_lines(path, drop_comments=False)
    if not lines:
        raise InvalidStructureFile(f"No .st records found in {path!s}")

    headers: Dict[str, str] = {}
    idx = 0
    while idx < len(lines) and lines[idx].startswith("#"):
        key, separator, value = lines[idx][1:].partition(":")
        if separator:
            headers[key.strip().lower().replace(" ", "")] = value.strip()
        idx += 1
    if idx + 1 >= len(lines):
        raise InvalidStructureFile(f"Incomplete .st record in {path!s}")

    sequence, dot_bracket = lines[idx : idx + 2]
    if len(sequence) != len(dot_bracket):
        raise InvalidStructureFile(f"Sequence and dot-bracket lengths differ in {path!s}")
    record_id = headers.get("id") or headers.get("name") or None
    record = RnaSecondaryStructureRecord(sequence, dot_bracket, id=record_id)
    return headers, record, lines[idx + 2 :]


def read_rna_secondary_structure_st(path: str | Path) -> RnaSecondaryStructureRecord:
    r"""Parse sequence and dot-bracket data from a bpRNA .st/.sta file."""

    _, record, _ = _read_st_record(Path(path))
    return record


def read_st(path: str | Path) -> BpRnaRecord:
    r"""Parse a .st/.sta file and return a single bpRNA record."""

    headers, record, lines = _read_st_record(Path(path))
    if len(lines) < 2:
        raise InvalidStructureFile(f"Incomplete .st record in {path!s}")
    sequence = record.sequence
    structure_array, knot_array = lines[:2]
    if len(sequence) != len(structure_array):
        raise InvalidStructureFile(f"Sequence and structure array lengths differ in {path!s}")
    if len(sequence) != len(knot_array):
        raise InvalidStructureFile(f"Sequence and knot array lengths differ in {path!s}")

    length_header = headers.get("length")
    if length_header:
        try:
            expected = int("".join(ch for ch in length_header if ch.isdigit()))
        except ValueError as exc:
            raise InvalidStructureFile(f"Invalid Length header in {path!s}") from exc
        if expected != len(sequence):
            raise InvalidStructureFile(f"Length header {expected} != sequence length {len(sequence)} in {path!s}")

    page_number = None
    page_header = headers.get("pagenumber")
    if page_header:
        try:
            page_number = int(page_header)
        except ValueError:
            page_number = None

    structure_types: Dict[str, List[str]] = {}
    for line in lines[2:]:
        if line.startswith("#"):
            lowered = line.lower()
            if lowered.startswith("#id:") or lowered.startswith("#name:"):
                raise InvalidStructureFile(f"Multiple .st records found in {path!s}")
            continue
        key = _st_line_key(line)
        structure_types.setdefault(key, []).append(_ensure_newline(line))

    return BpRnaRecord(
        sequence=sequence,
        dot_bracket=record.dot_bracket,
        id=record.id,
        page_number=page_number,
        structure_array=structure_array,
        knot_array=knot_array,
        structure_types=structure_types,
    )


def write_st(record: RnaSecondaryStructureRecord, path: str | Path) -> Path:
    r"""Write a .st/.sta file for a single bpRNA record."""

    if not isinstance(record, RnaSecondaryStructureRecord):
        raise TypeError("record must be a RnaSecondaryStructureRecord")
    if isinstance(record, BpRnaRecord):
        notations.dot_bracket_to_pairs(record.dot_bracket)
    else:
        record = BpRnaRecord.from_rna_secondary_structure_record(record)
    path = Path(path)
    lines = [
        f"#Name: {record.id or path.stem}\n",
        f"#Length: {len(record)}\n",
        f"#PageNumber: {_count_bracket_tiers(record.dot_bracket)}\n",
        f"{record.sequence}\n",
        f"{record.dot_bracket}\n",
        f"{record.structure_array}\n",
        f"{record.knot_array}\n",
    ]
    extra_keys = sorted(record.structure_types.keys() - STRUCTURE_TYPE_KEYS)
    for key in (*STRUCTURE_TYPE_KEYS, *extra_keys):
        lines.extend(_ensure_newline(item) for item in record.structure_types.get(key, []))
    path.write_text("".join(lines))
    return path


def _read_lines(path: str | Path, *, drop_comments: bool) -> List[str]:
    path = Path(path)
    lines: List[str] = []
    with path.open() as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            if drop_comments and stripped.startswith("#"):
                continue
            lines.append(stripped)
    return lines


def _pair_indices(record: RnaSecondaryStructureRecord) -> list[int]:
    """Return one-based CT/BPSEQ partner indices, with zero for unpaired bases."""

    partners = [0] * len(record)
    for i, j in notations.dot_bracket_to_pairs(record.dot_bracket).tolist():
        if j >= len(partners):
            raise InvalidStructureFile("Pair indices out of bounds")
        partners[i] = j + 1
        partners[j] = i + 1
    return partners


def _st_line_key(line: str) -> str:
    token = line.split()[0]
    if token.lower().startswith("segment"):
        return "SEGMENTS"
    if token.startswith("PKBP"):
        return "PKBP"
    if token.startswith("PK") and "." in token:
        return "PKBP"
    if token.startswith("PK"):
        return "PK"
    if token.startswith("NCBP"):
        return "NCBP"
    if token and token[0] in {"S", "H", "B", "I", "M", "X", "E"}:
        return token[0]
    return "UNKNOWN"


def _ensure_newline(line: str) -> str:
    return line if line.endswith("\n") else f"{line}\n"


def _count_bracket_tiers(dot_bracket: str) -> int:
    openers = notations._DOT_BRACKET_PAIR_TABLE
    closers = notations._REVERSE_DOT_BRACKET_PAIR_TABLE
    used = set()
    for char in dot_bracket:
        if char in openers:
            used.add(char)
        elif char in closers:
            used.add(closers[char])
    return max(1, len(used))
