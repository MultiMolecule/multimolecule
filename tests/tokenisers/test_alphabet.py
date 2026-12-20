# MultiMolecule
# Copyright (C) 2024-Present MultiMolecule

import pytest

from multimolecule.tokenisers import Alphabet, DnaTokenizer, DotBracketTokenizer, RnaTokenizer


@pytest.mark.parametrize(
    "tokenizer_class, symbols", [(DnaTokenizer, "AC"), (RnaTokenizer, "AC"), (DotBracketTokenizer, "[]")]
)
def test_alphabet_width(tokenizer_class, symbols):
    alphabet = Alphabet(symbols, prepend_tokens=("<unk>",), append_tokens=("<eos>",))
    sequence = symbols + symbols[0]
    assert tokenizer_class(alphabet, codon=True)(sequence)["input_ids"] == [3, 9]
    assert tokenizer_class(alphabet, nmers=2)(sequence)["input_ids"] == [2, 3, 5]
    assert tokenizer_class(alphabet)(sequence)["input_ids"] == [1, 2, 1, 3]


@pytest.mark.parametrize("nmers", [-1, 0, 2])
def test_invalid_codon_width(nmers):
    with pytest.raises(ValueError):
        RnaTokenizer(codon=True, nmers=nmers)


def test_inherited_width():
    tokenizer = RnaTokenizer(Alphabet("AC", nmers=2))
    assert tokenizer.tokenize("ACA") == ["AC", "CA"]


def test_explicit_kmers():
    alphabet = Alphabet(["CA", "AC"], prepend_tokens=())
    assert RnaTokenizer(alphabet, nmers=2)("ACA")["input_ids"] == [1, 0]


def test_updated_width():
    alphabet = Alphabet("AC", prepend_tokens=())
    assert alphabet.vocabulary == ("A", "C")
    alphabet.nmers = 2
    assert alphabet.vocabulary == ("AA", "AC", "CA", "CC")
