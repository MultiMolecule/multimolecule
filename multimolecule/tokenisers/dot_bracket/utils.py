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

from typing import List

from ..alphabet import Alphabet
from ..utils import SPECIAL_TOKENS_MAP


def get_alphabet(alphabet: Alphabet | List[str] | str | None = None, nmers: int = 1, **kwargs) -> Alphabet:
    if alphabet is None:
        alphabet = STANDARD_ALPHABET if nmers <= 1 else STREAMLINE_ALPHABET
    elif isinstance(alphabet, str):
        alphabet = ALPHABETS[alphabet]
    return Alphabet(alphabet, nmers=nmers, **kwargs)


def get_special_tokens_map():
    return SPECIAL_TOKENS_MAP


def get_tokenizer_config(add_special_tokens: bool = False):
    config = TOKENIZER_CONFIG.copy()
    if add_special_tokens:
        config["added_tokens_decoder"] = {str(i): token for i, token in enumerate(SPECIAL_TOKENS_MAP.values())}
    return config


STANDARD_ALPHABET = list(".()+,[]{}|<>-_:~$@^%*")

EXTENDED_ALPHABET = list(".()+,[]{}|<>")

STREAMLINE_ALPHABET = list(".()+")

DOT_BRACKET_ALPHABET = list(".()")

ALPHABETS = {
    "standard": STANDARD_ALPHABET,
    "extended": EXTENDED_ALPHABET,
    "streamline": STREAMLINE_ALPHABET,
    "dot_bracket": DOT_BRACKET_ALPHABET,
}

TOKENIZER_CONFIG = {
    "tokenizer_class": "DotBracketTokenizer",
    "clean_up_tokenization_spaces": True,
}
