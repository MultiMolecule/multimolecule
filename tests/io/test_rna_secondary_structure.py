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

import pytest

from multimolecule import io
from multimolecule.utils.rna.secondary_structure import dot_bracket_to_pairs


@pytest.mark.parametrize("fmt", ["dbn", "bpseq", "ct"])
@pytest.mark.parametrize(
    "sequence, dot_bracket",
    [
        ("ACGU", "(())"),  # nested
        ("ACGU", "...."),  # fully unpaired
        ("ACGU", "[(])"),  # crossing pairs with noncanonical bracket tiers
        ("GGGAAACCC", "(((...)))"),  # hairpin
    ],
)
def test_roundtrip(tmp_path, fmt, sequence, dot_bracket) -> None:
    record = io.RnaSecondaryStructureRecord(sequence=sequence, dot_bracket=dot_bracket, id="test")
    path = tmp_path / f"rna.{fmt}"
    io.save(record, path)
    out = io.load(path)
    assert out.sequence == sequence
    assert out.id == (path.stem if fmt == "bpseq" else record.id)
    if fmt == "dbn":
        assert out.dot_bracket == dot_bracket
    else:
        pairs = set(map(tuple, dot_bracket_to_pairs(dot_bracket)))
        assert set(map(tuple, dot_bracket_to_pairs(out.dot_bracket))) == pairs


class TestCT:
    def test_read_mfold(self, tmp_path) -> None:
        path = tmp_path / "mfold.ct"
        path.write_text(
            "  4  ENERGY = -1.2  myrna\n"
            "  1 A    0    2    0    1\n"
            "  2 C    1    3    4    2\n"
            "  3 G    2    4    0    3\n"
            "  4 U    3    0    2    4\n"
        )

        record = io.read_ct(path)

        assert record.sequence == "ACGU"
        assert dot_bracket_to_pairs(record.dot_bracket).tolist() == [[1, 3]]
        assert record.id == "myrna"

    def test_write_columns(self, tmp_path) -> None:
        record = io.RnaSecondaryStructureRecord("ACGU", "(..)", id="hp")
        path = tmp_path / "hp.ct"

        io.write_ct(record, path)

        expected = "4 hp\n1 A 0 2 4 1\n2 C 1 3 0 2\n3 G 2 4 0 3\n4 U 3 0 1 4\n"
        assert [line.split() for line in path.read_text().splitlines()] == [
            line.split() for line in expected.splitlines()
        ]

    def test_header_count(self, tmp_path) -> None:
        path = tmp_path / "bad.ct"
        path.write_text("3 title\n1 A 0 2 0 1\n2 C 1 0 0 2\n")

        with pytest.raises(io.InvalidStructureFile):
            io.read_ct(path)


@pytest.mark.parametrize("text", ["1 A 2\n2 U 0\n", "1 A 0\n1 U 0\n", "1 A 0\n9223372036854775808 U 0\n"])
def test_invalid_bpseq_pair_table(tmp_path, text) -> None:
    path = tmp_path / "invalid.bpseq"
    path.write_text(text)
    with pytest.raises(io.InvalidStructureFile):
        io.read_bpseq(path)


def test_write_out_of_bounds_pair(tmp_path) -> None:
    record = io.RnaSecondaryStructureRecord("ACGU", "(..)")
    record.sequence = "ACG"
    with pytest.raises(io.InvalidStructureFile):
        io.write_bpseq(record, tmp_path / "example.bpseq")


def test_dbn_energy_line(tmp_path) -> None:
    path = tmp_path / "energy.dbn"
    path.write_text(">id\nACGU\n(()) -3.4\n")
    record = io.read_dbn(path)
    assert record.sequence == "ACGU"
    assert record.dot_bracket == "(())"
    assert record.id == "id"


@pytest.fixture
def st_record() -> "io.BpRnaRecord":
    return io.BpRnaRecord(
        sequence="ACGU",
        dot_bracket="(())",
        id="rna1",
        page_number=1,
        structure_array="SSSS",
        knot_array="NNNN",
        structure_types={"S": ["S1 1..2 3..4"]},
    )


def test_st_roundtrip(tmp_path, st_record) -> None:
    path = tmp_path / "example.st"
    io.save(st_record, path)
    out = io.read_st(path)
    assert out.id == "rna1"
    assert out.sequence == "ACGU"
    assert out.dot_bracket == "(())"
    assert out.structure_array == "SSSS"
    assert out.knot_array == "NNNN"
    assert out.structure_types["S"][0].strip() == "S1 1..2 3..4"


@pytest.mark.parametrize("identifier, expected", [("first", "first"), ("", "last")])
def test_st_header_priority(tmp_path, identifier, expected) -> None:
    path = tmp_path / "example.st"
    path.write_text(f"#ID: {identifier}\n#Name: last\nACGU\n(())\nSSSS\nNNNN\n")
    assert io.RnaSecondaryStructureRecord.read_st(path).id == io.read_st(path).id == expected


def test_st_annotates_hairpin(tmp_path) -> None:
    path = tmp_path / "example.st"
    record = io.RnaSecondaryStructureRecord("GGGAAACCC", "(((...)))", id="hp")
    io.write_st(record, path)
    assert io.RnaSecondaryStructureRecord.read_st(path) == record
    out = io.read_st(path)
    assert out.structure_array == "SSSHHHSSS"
    assert out.knot_array == "NNNNNNNNN"
    assert out.page_number == 1


def test_st_bracket_tiers(tmp_path, st_record) -> None:
    st_record.dot_bracket = "[(])"
    path = io.write_st(st_record, tmp_path / "example.st")
    out = io.read_st(path)
    assert out.dot_bracket == st_record.dot_bracket
    assert out.page_number == 2


def test_invalid_structure_preserves_file(tmp_path, st_record) -> None:
    path = tmp_path / "example.st"
    path.write_text("original\n")
    st_record.dot_bracket = "((.)"
    with pytest.raises(ValueError):
        io.write_st(st_record, path)
    assert path.read_text() == "original\n"


def test_st_sequence_only(tmp_path) -> None:
    path = tmp_path / "partial.st"
    path.write_text("#Name: rna\nACGU\n(())\n")
    assert io.RnaSecondaryStructureRecord.read_st(path) == io.RnaSecondaryStructureRecord("ACGU", "(())", id="rna")
    with pytest.raises(io.InvalidStructureFile):
        io.read_st(path)


def test_st_comma_wrapped_length_header(tmp_path) -> None:
    path = tmp_path / "comma_length.st"
    path.write_text("#Name: rna1\n#Length: ,4,\n#PageNumber: 1\nACGU\n(())\nSSSS\nNNNN\n")
    out = io.read_st(path)
    assert out.id == "rna1"
    assert out.sequence == "ACGU"
    assert out.dot_bracket == "(())"
