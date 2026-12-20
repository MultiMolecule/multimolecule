# MultiMolecule
# Copyright (C) 2024-Present MultiMolecule

import pytest

from multimolecule import DnaTokenizer, RnaTokenizer
from multimolecule.tokenisers.dna.utils import get_alphabet as dna_alphabet
from multimolecule.tokenisers.rna.utils import get_alphabet as rna_alphabet


@pytest.fixture
def dna():
    return DnaTokenizer(dna_alphabet("streamline", prepend_tokens=[]), unk_token="N", pad_token="N")


@pytest.fixture
def rna():
    return RnaTokenizer(rna_alphabet("streamline", prepend_tokens=[]), unk_token="N", pad_token="N")
