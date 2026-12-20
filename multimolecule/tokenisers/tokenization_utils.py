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


# mypy: disable-error-code="arg-type"

from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from typing import List, Tuple

from transformers.tokenization_utils import PreTrainedTokenizer

from .alphabet import Alphabet, is_marked_token

VOCAB_FILES_NAMES = {"vocab_file": "vocab.txt"}


class Tokenizer(PreTrainedTokenizer):
    """
    Tokenize sequences using an explicit vocabulary. Supply `alphabet` or `vocab_file`.

    Args:
        alphabet: Ordered list of tokens or an `Alphabet` object.
        vocab_file: Vocabulary file with one token per line. Takes precedence over `alphabet`.
            Specify special tokens explicitly if a bare name such as `UNK` can also be a k-mer.
        bos_token: Start-of-sequence token.
        cls_token: Classification token.
        pad_token: Padding token.
        eos_token: End-of-sequence token.
        sep_token: Separator between sequences.
        unk_token: Token for unknown symbols.
        mask_token: Masked position token.
        null_token: Null placeholder.
        additional_special_tokens: Extra special tokens to add to the vocabulary.
        do_upper_case: Convert the sequence to uppercase before tokenization.

    Examples:
        >>> from multimolecule.tokenisers import Tokenizer
        >>> tokenizer = Tokenizer(["A", "C", "G", "T", "N"], unk_token="N")
        >>> tokenizer('ACGTN')["input_ids"]
        [0, 1, 2, 3, 4]
        >>> tokenizer('acgtn')["input_ids"]
        [0, 1, 2, 3, 4]
        >>> len(tokenizer)
        5
        >>> tokenizer = Tokenizer(["A", "C", "G", "T", "N"], unk_token="N", do_upper_case=False)
        >>> tokenizer('ACGTN')["input_ids"]
        [0, 1, 2, 3, 4]
        >>> tokenizer('acgtn')["input_ids"]
        [4, 4, 4, 4, 4]
        >>> tokenizer('ACgtN')["input_ids"]
        [0, 1, 4, 4, 4]
        >>> tokenizer = Tokenizer(["<pad>", "<cls>", "A", "C", "G", "T", "N", "<mask>", "<eos>"])
        >>> tokenizer('ACGTN')["input_ids"]
        [1, 2, 3, 4, 5, 6, 8]
        >>> tokenizer('AC<mask>GTN')["input_ids"]
        [1, 2, 3, 7, 4, 5, 6, 8]
        >>> tokenizer(['TATATAT', 'ATCGN'], padding=True)["input_ids"]
        [[1, 5, 2, 5, 2, 5, 2, 5, 8], [1, 2, 5, 3, 4, 6, 8, 0, 0]]
    """

    model_input_names = ["input_ids", "attention_mask"]
    vocab_files_names = VOCAB_FILES_NAMES
    do_upper_case: bool = True

    def __init__(
        self,
        alphabet: Alphabet | List[str] | None = None,
        bos_token: str | None = ...,  # type: ignore[assignment]
        cls_token: str | None = ...,  # type: ignore[assignment]
        pad_token: str | None = ...,  # type: ignore[assignment]
        eos_token: str | None = ...,  # type: ignore[assignment]
        sep_token: str | None = ...,  # type: ignore[assignment]
        unk_token: str | None = ...,  # type: ignore[assignment]
        mask_token: str | None = ...,  # type: ignore[assignment]
        null_token: str | None = ...,  # type: ignore[assignment]
        additional_special_tokens: List | Tuple | None = None,
        do_upper_case: bool = True,
        vocab_file: str | None = None,
        **kwargs,
    ):
        if alphabet is None and vocab_file is None:
            raise ValueError("You must specify either alphabet or vocab_file")

        if vocab_file is not None:
            alphabet = self.load_vocabulary(vocab_file)

        self._id_to_token: OrderedDict[int, str] = OrderedDict(enumerate(alphabet))
        self._token_to_id: OrderedDict[str, int] = OrderedDict({tok: ind for ind, tok in enumerate(alphabet)})
        if len(self._id_to_token) != len(self._token_to_id):
            raise ValueError("Vocabulary tokens must be unique.")

        # Generated k-mers can themselves spell UNK or MASK.
        if isinstance(alphabet, Alphabet) and alphabet.nmers > 1:
            markers = filter(is_marked_token, alphabet.tokens)
            alphabet = [*alphabet.prepend_tokens, *markers, *alphabet.append_tokens]

        if cls_token is ...:
            cls_token = self.identify_special_token(alphabet, "cls")
        if bos_token is ...:
            bos_token = cls_token
        if pad_token is ...:
            pad_token = self.identify_special_token(alphabet, "pad")
        if eos_token is ...:
            eos_token = self.identify_special_token(alphabet, "eos")
        if sep_token is ...:
            sep_token = self.identify_special_token(alphabet, "sep") or self.identify_special_token(alphabet, "eos")
        if unk_token is ...:
            unk_token = self.identify_special_token(alphabet, "unk")
        if mask_token is ...:
            mask_token = self.identify_special_token(alphabet, "mask")
        if null_token is ...:
            null_token = self.identify_special_token(alphabet, "null")
        if additional_special_tokens is None:
            additional_special_tokens = []
        if null_token in self._token_to_id and null_token not in additional_special_tokens:
            additional_special_tokens = list(additional_special_tokens)
            additional_special_tokens.append(null_token)

        super().__init__(
            bos_token=bos_token,
            cls_token=cls_token,
            pad_token=pad_token,
            eos_token=eos_token,
            sep_token=sep_token,
            unk_token=unk_token,
            mask_token=mask_token,
            do_upper_case=do_upper_case,
            additional_special_tokens=additional_special_tokens,
            **kwargs,
        )
        self.do_upper_case = do_upper_case

    def _tokenize(self, text: str, **kwargs):
        if self.do_upper_case:
            text = text.upper()
        return list(text)

    def _convert_token_to_id(self, token: str) -> int:
        id = self._token_to_id.get(token, self.unk_token_id)
        if id is None:
            raise ValueError(f"Token {token} is not in the vocabulary, and no UNK token is set!")
        return id

    def _convert_id_to_token(self, index: int) -> str:
        token = self._id_to_token.get(index, self.unk_token)
        if token is None:
            raise ValueError(f"ID {index} is not in the vocabulary, and no UNK token is set!")
        return token

    def token_to_id(self, token: str) -> int:
        return self.convert_tokens_to_ids(token)

    def id_to_token(self, index: int) -> str:
        return self.convert_ids_to_tokens(int(index))

    def build_inputs_with_special_tokens(
        self, token_ids_0: List[int], token_ids_1: List[int] | None = None
    ) -> List[int]:
        return self._format_inputs(token_ids_0, token_ids_1, mask=False)

    def _format_inputs(self, first: List[int], second: List[int] | None, *, mask: bool) -> List[int]:
        def special(token_id: int | None) -> List[int]:
            return [] if token_id is None else [1 if mask else token_id]

        output = special(self.bos_token_id)
        output.extend([0] * len(first) if mask else first)
        if second is not None:
            output.extend(special(self.sep_token_id))
            output.extend([0] * len(second) if mask else second)
        output.extend(special(self.eos_token_id))
        return output

    def get_special_tokens_mask(
        self, token_ids_0: List[int], token_ids_1: List[int] | None = None, already_has_special_tokens: bool = False
    ) -> List[int]:
        """
        Return 1 for special tokens and 0 for sequence tokens.

        Args:
            token_ids_0: Token IDs of the first sequence.
            token_ids_1: Optional token IDs of the second sequence.
            already_has_special_tokens: If true, `token_ids_0` is the complete formatted input.
                Otherwise the mask includes the special tokens added during formatting.
        """
        if already_has_special_tokens:
            if token_ids_1 is not None:
                raise ValueError(
                    "You should not supply a second sequence if the provided sequence of "
                    "ids is already formatted with special tokens for the model."
                )

            return [1 if token in self.all_special_ids else 0 for token in token_ids_0]
        return self._format_inputs(token_ids_0, token_ids_1, mask=True)

    @staticmethod
    def load_vocabulary(vocab_file: str | Path) -> List[str]:
        with open(vocab_file, encoding="utf-8") as reader:
            vocabulary = reader.read().splitlines()
        return vocabulary

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None):
        vocab_file = os.path.join(save_directory, (filename_prefix + "-" if filename_prefix else "") + "vocab.txt")
        with open(vocab_file, "w") as f:
            f.write("\n".join(self.all_tokens))
        return (vocab_file,)

    @staticmethod
    def identify_special_token(alphabet: Alphabet | List[str], token) -> str | None:
        tokens = [i for i in alphabet if token in i.lower()]
        if len(tokens) == 1:
            return tokens[0]
        if len(tokens) == 0:
            return None
        # A vocabulary file stores the generated k-mers alongside the special tokens.
        marked = [t for t in tokens if t.lower() in (f"<{token}>", f"[{token}]")]
        if len(marked) == 1:
            return marked[0]
        raise ValueError(f"Token {token} is ambiguous, could be {tokens}")

    def get_vocab(self) -> OrderedDict[str, int]:
        return self._token_to_id | self.added_tokens_encoder

    @property
    def vocab(self) -> OrderedDict[str, int]:
        return self.get_vocab()

    @property
    def all_tokens(self) -> List[str]:
        return list(self.get_vocab().keys())

    @property
    def vocab_size(self) -> int:
        return len(self.all_tokens)
