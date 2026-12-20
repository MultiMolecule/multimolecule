# MultiMolecule
# Copyright (C) 2024-Present MultiMolecule

import numpy as np
import pytest

from multimolecule import AutoTokenizer, DnaTokenizer, ProteinTokenizer, RnaTokenizer
from multimolecule.tokenisers import Alphabet, Tokenizer


def test_codon_tokens(tmp_path):
    tokenizer = RnaTokenizer("iupac", codon=True)
    (vocab,) = tokenizer.save_vocabulary(str(tmp_path))
    tokenizer = RnaTokenizer(vocab_file=vocab, codon=True)
    ids = tokenizer("UNK???", add_special_tokens=False)["input_ids"]
    assert tokenizer.convert_ids_to_tokens(ids) == ["UNK", "<unk>"]


def test_kmer_separator(tmp_path):
    tokenizer = RnaTokenizer(Alphabet(["[SEP]", "A", "C"]), nmers=2)
    (vocab,) = tokenizer.save_vocabulary(str(tmp_path))
    restored = RnaTokenizer(vocab_file=vocab, nmers=2)
    for current in tokenizer, restored:
        assert current("AA", "CC")["input_ids"] == [1, 7, 6, 10, 2]


def test_duplicate_kmer():
    with pytest.raises(ValueError):
        RnaTokenizer(Alphabet("UNK", prepend_tokens=("UNK",), nmers=3))


def test_added_tokens():
    tokenizer = RnaTokenizer(additional_special_tokens=["<extra>"])
    assert tokenizer.id_to_token(np.int64(tokenizer.vocab["<extra>"])) == "<extra>"
    tokenizer.add_tokens(["XY"])
    (token_id,) = tokenizer("XY", add_special_tokens=False)["input_ids"]
    assert token_id != tokenizer.unk_token_id
    assert tokenizer.vocab == tokenizer.get_vocab()
    assert tokenizer.vocab["XY"] == token_id
    assert tokenizer.token_to_id("XY") == token_id
    assert tokenizer.id_to_token(token_id) == "XY"
    assert tokenizer.id_to_token(tokenizer.eos_token_id) == "<eos>"


@pytest.mark.parametrize("pair, expected", [(None, [1, 0]), ("C", [1, 2, 0])])
def test_without_separator(pair, expected):
    tokenizer = Tokenizer(["<eos>", "A", "C"], sep_token=None)
    encoded = tokenizer("A", pair, return_special_tokens_mask=True)
    assert encoded["input_ids"] == expected
    assert encoded["special_tokens_mask"] == [0] * (len(expected) - 1) + [1]


def test_pair_without_eos():
    tokenizer = Tokenizer(["A", "C", "<sep>"])
    encoded = tokenizer("A", "C", return_special_tokens_mask=True)
    assert encoded["input_ids"] == [0, 2, 1]
    assert encoded["special_tokens_mask"] == [0, 1, 0]


@pytest.mark.parametrize("tokenizer_class", [DnaTokenizer, ProteinTokenizer, RnaTokenizer])
def test_case_sensitive_roundtrip(tmp_path, tokenizer_class):
    tokenizer = tokenizer_class(do_upper_case=False)
    sequences = ["acg", "ACG"]
    expected = tokenizer(sequences)["input_ids"]
    assert expected[0] != expected[1]

    tokenizer.save_pretrained(tmp_path)
    restored = AutoTokenizer.from_pretrained(tmp_path)
    assert restored(sequences)["input_ids"] == expected
