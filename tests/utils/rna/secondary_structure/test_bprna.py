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


import numpy as np
import pytest

from multimolecule.utils.rna.secondary_structure import StemEdgeType, bprna, notations, topology
from multimolecule.utils.rna.secondary_structure.bprna import STRUCTURE_TYPE_KEYS
from tests.utils.rna.secondary_structure.bprna_cases import REFERENCE_CASES


def test_bprna_empty_structure() -> None:
    structure = topology.RnaSecondaryStructureTopology("", "")
    assert bprna.annotate_structure(structure) == ""
    assert bprna.annotate_function(structure) == ""
    assert bprna.annotate(structure) == ("", "")
    types = bprna.structure_types(structure)
    assert set(types.keys()) == set(STRUCTURE_TYPE_KEYS)
    assert all(value == [] for value in types.values())


def test_bprna_no_pairs_annotation() -> None:
    structure = topology.RnaSecondaryStructureTopology("ACGU", "....")
    structural_annotation, functional_annotation = bprna.annotate(structure)
    assert structural_annotation == "EEEE"
    assert functional_annotation == "NNNN"


def test_bprna_hairpin_annotation() -> None:
    structure = topology.RnaSecondaryStructureTopology("ACG", "(.)")
    assert bprna.annotate_structure(structure) == "SHS"
    assert bprna.annotate_function(structure) == "NNN"


def test_bprna_pseudoknot_annotation() -> None:
    structure = topology.RnaSecondaryStructureTopology("ACGU", "([)]")
    structural_annotation, functional_annotation = bprna.annotate(structure)
    assert structural_annotation == "ESHS"
    assert functional_annotation == "KNKN"


def test_bprna_pseudoknot_function_annotation() -> None:
    structure = topology.RnaSecondaryStructureTopology("ACGU", "([)]")
    assert bprna.annotate_function(structure) == "KNKN"


def test_bprna_structure_types_external_with_lowercase_sequence() -> None:
    sequence = "acguacguacguac"
    dot_bracket = "((..))..((..))"
    structure = topology.RnaSecondaryStructureTopology(sequence, dot_bracket)
    types = bprna.structure_types(structure)
    assert types["X"]
    assert any(line.startswith("X") for line in types["X"])


@pytest.mark.parametrize("case", REFERENCE_CASES, ids=[case["id"] for case in REFERENCE_CASES])
def test_bprna_reference_cases(case: dict) -> None:
    structure = topology.RnaSecondaryStructureTopology(case["sequence"], case["dot_bracket"])
    structural_annotation, functional_annotation = bprna.annotate(structure)
    assert structural_annotation == case["structural"], case["id"]
    assert functional_annotation == case["functional"], case["id"]


def test_bprna_structure_types_hairpin() -> None:
    structure = topology.RnaSecondaryStructureTopology("GCU", "(.)")
    types = bprna.structure_types(structure)

    assert set(types.keys()) == set(STRUCTURE_TYPE_KEYS)
    assert len(types["S"]) == 1
    assert len(types["H"]) == 1
    assert len(types["NCBP"]) == 0
    assert len(types["SEGMENTS"]) == 1
    assert "1..1" in types["S"][0]
    assert "3..3" in types["S"][0]
    assert "2..2" in types["H"][0]
    assert types["H"][0].endswith("\n")
    assert types["S"][0].endswith("\n")
    assert types["SEGMENTS"][0].startswith("segment1 1bp 1..1")


def test_inconsistent_structure_inputs() -> None:
    with pytest.raises(ValueError):
        bprna.BpRnaSecondaryStructureTopology("AC", dot_bracket="...")
    with pytest.raises(ValueError):
        bprna.BpRnaSecondaryStructureTopology("AC")

    structure = topology.RnaSecondaryStructureTopology("AC", "..")
    with pytest.raises(ValueError):
        bprna.BpRnaSecondaryStructureTopology("AG", topology=structure)


def test_empty_hairpin_span() -> None:
    structure = topology.RnaSecondaryStructureTopology("AU", "()")
    assert bprna.structure_types(structure)["H"] == ['H1 2..1 "" (1,2) A:U\n']


def test_loop_types() -> None:
    bulge = bprna.BpRnaSecondaryStructureTopology("AAAAA", dot_bracket="(.())")
    internal = bprna.BpRnaSecondaryStructureTopology("A" * 10, dot_bracket="((..(.).))")
    multi_pairs = [(0, 11), (2, 3), (5, 6), (8, 9)]
    multi_dbn = notations.pairs_to_dot_bracket(multi_pairs, length=12)
    multi = bprna.BpRnaSecondaryStructureTopology("A" * 12, dot_bracket=multi_dbn)

    assert bulge.structure_types["B"]
    assert internal.structure_types["I"]
    assert multi.structure_types["M"]


def test_bprna_ncbp_numbering_across_pseudoknot() -> None:
    structure = topology.RnaSecondaryStructureTopology("ACGU", "([)]")
    types = bprna.structure_types(structure)
    ncbp = types["NCBP"]
    assert len(ncbp) == 2
    numbers = [int(line.split()[0][4:]) for line in ncbp]
    assert numbers == [1, 2]


def test_segment_topology_graph_helpers() -> None:
    empty_topology = bprna.BpRnaSecondaryStructureTopology("AC", np.empty((0, 2), dtype=int))
    assert empty_topology.topology.nested_stem_segments.edges == []

    pairs_np = np.array([[0, 5], [1, 4], [6, 9], [7, 8]])
    segment_topology = bprna.BpRnaSecondaryStructureTopology("ACGUACGUAC", pairs_np)
    assert len(segment_topology) == 10
    assert segment_topology.topology.nested_stem_segments.edges
    assert all(isinstance(edge.type, StemEdgeType) for edge in segment_topology.topology.nested_stem_segments.edges)
