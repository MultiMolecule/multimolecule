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

import argparse
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor

from multimolecule.models import Esm2Config as Config
from multimolecule.models import Esm2ForMaskedLM, Esm2ForPreTraining
from multimolecule.models.conversion_utils import ConvertConfig as ConvertConfig_
from multimolecule.models.conversion_utils import load_checkpoint, save_checkpoint
from multimolecule.tokenisers.protein.utils import convert_word_embeddings, get_alphabet, get_tokenizer_config

# fair-esm ESM-1b alphabet in release row order. Row 31 is the alignment filler <null_1>.
ORIGINAL_VOCAB_LIST: list[str] = [
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    *"LAGVSERTIDPKQNFYMHWCXBUZO.-",
    "<null_1>",
    "<mask>",
]

_LAYER_MODULES = {
    "self_attn.q_proj": "attention.self.query",
    "self_attn.k_proj": "attention.self.key",
    "self_attn.v_proj": "attention.self.value",
    "self_attn.out_proj": "attention.output.dense",
    "self_attn_layer_norm": "attention.layer_norm",
    "fc1": "intermediate.dense",
    "fc2": "output.dense",
    "final_layer_norm": "layer_norm",
}

_HEAD_KEYS = {
    "lm_head.dense.weight": "lm_head.transform.dense.weight",
    "lm_head.dense.bias": "lm_head.transform.dense.bias",
    "lm_head.layer_norm.weight": "lm_head.transform.layer_norm.weight",
    "lm_head.layer_norm.bias": "lm_head.transform.layer_norm.bias",
    "lm_head.weight": "lm_head.decoder.weight",
    "lm_head.bias": "lm_head.bias",
    "contact_head.regression.weight": "pair_head.decoder.weight",
    "contact_head.regression.bias": "pair_head.decoder.bias",
}


def convert_checkpoint(convert_config: ConvertConfig) -> None:
    print(f"Converting ESM-2 checkpoint at {convert_config.checkpoint_path}")
    vocab_list = list(get_alphabet().vocabulary)

    raw_config, state_dict = _load_state_dict(convert_config.checkpoint_path, convert_config.contact_checkpoint_path)
    config = _build_config(raw_config, vocab_list)
    state_dict = _convert_checkpoint(config, state_dict, vocab_list, ORIGINAL_VOCAB_LIST)

    Model = Esm2ForPreTraining if "pair_head.decoder.weight" in state_dict else Esm2ForMaskedLM
    config.architectures = [Model.__name__]
    with torch.device("meta"):
        model = Model(config)
    load_checkpoint(model, state_dict)
    save_checkpoint(convert_config, model, tokenizer_config=get_tokenizer_config())
    print(f"Checkpoint saved to {convert_config.output_path}")


def convert_esm2_encoder_state(
    original_state_dict: Mapping[str, Tensor],
    *,
    vocabulary: Sequence[str] | None = None,
    aliases: Mapping[str, str] | None = None,
) -> dict[str, Tensor]:
    r"""
    Convert the encoder of a fair-esm ESM-2 checkpoint for strict loading into a bare ``Esm2Model``.

    Args:
        original_state_dict: The released model tensor mapping or a fair-esm model's state dictionary.
        vocabulary: Destination token order. Defaults to the MultiMolecule protein vocabulary.
        aliases: Destination tokens that copy the row of another destination token.


    Returns:
        Unprefixed encoder tensors. The LM and contact heads are omitted.
    """
    vocab_list = list(get_alphabet().vocabulary if vocabulary is None else vocabulary)
    state_dict = _convert_checkpoint(None, original_state_dict, vocab_list, ORIGINAL_VOCAB_LIST)
    if aliases:
        indices = {token: index for index, token in enumerate(vocab_list)}
        embeddings = state_dict["embeddings.word_embeddings.weight"]
        for alias, token in aliases.items():
            embeddings[indices[alias]] = embeddings[indices[token]]
    return state_dict


def _build_config(raw_config: argparse.Namespace, vocab_list: list[str]) -> Config:
    config = Config(
        vocab_size=len(vocab_list),
        hidden_size=raw_config.encoder_embed_dim,
        num_hidden_layers=raw_config.encoder_layers,
        num_attention_heads=raw_config.encoder_attention_heads,
        intermediate_size=raw_config.encoder_ffn_embed_dim,
        max_position_embeddings=raw_config.max_positions + 2,  # MM includes the leading and trailing tokens.
        token_dropout=raw_config.token_dropout,
    )
    return config


def _load_state_dict(
    checkpoint_path: str, contact_checkpoint_path: str | None = None
) -> tuple[argparse.Namespace, dict[str, Tensor]]:
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    state_dict = checkpoint["model"]
    if contact_checkpoint_path:
        contact = torch.load(contact_checkpoint_path, map_location="cpu", weights_only=True)["model"]
        state_dict.update(contact)
    return checkpoint["cfg"]["model"], state_dict


def _convert_checkpoint(
    config: Config | None,
    original_state_dict: Mapping[str, Tensor],
    vocab_list: list[str],
    original_vocab_list: list[str],
) -> dict[str, Tensor]:
    r"""Convert the bare encoder when no target head configuration is supplied."""
    source: dict[str, Tensor] = {}
    state_dict: dict[str, Tensor] = {}
    for name, tensor in original_state_dict.items():
        key = name.removeprefix("encoder.").removeprefix("sentence_encoder.")
        if key in _HEAD_KEYS:
            if config is not None:
                state_dict[_HEAD_KEYS[key]] = tensor
            continue
        if key in source:
            raise ValueError(f"Duplicate ESM-2 parameter: {key}")
        source[key] = tensor

    prefix = "" if config is None else "model."
    old_vocab = ["<null>" if token == "<null_1>" else token for token in original_vocab_list]
    embeddings = [source.pop("embed_tokens.weight")]
    if config is not None:
        embeddings.extend([state_dict["lm_head.decoder.weight"], state_dict["lm_head.bias"]])
    converted = convert_word_embeddings(*embeddings, old_vocab=old_vocab, new_vocab=vocab_list)
    state_dict[f"{prefix}embeddings.word_embeddings.weight"] = converted[0]
    if config is not None:
        word_embed, decoder_weight, decoder_bias = converted
        state_dict["lm_head.decoder.weight"] = word_embed if config.tie_word_embeddings else decoder_weight
        state_dict["lm_head.decoder.bias"] = state_dict["lm_head.bias"] = decoder_bias

    for field in ("weight", "bias"):
        state_dict[f"{prefix}encoder.layer_norm.{field}"] = source.pop(f"emb_layer_norm_after.{field}")

    layers = {key.split(".", 2)[1] for key in source if key.startswith("layers.")}
    frequencies = source["layers.0.self_attn.rot_emb.inv_freq"]
    for index in range(len(layers)):
        base = f"layers.{index}."
        table = source.pop(base + "self_attn.rot_emb.inv_freq")
        if not torch.equal(frequencies, table):
            raise ValueError(f"ESM-2 rotary frequencies differ at layer {index}.")
        for old, new in _LAYER_MODULES.items():
            for field in ("weight", "bias"):
                state_dict[f"{prefix}encoder.layer.{index}.{new}.{field}"] = source.pop(f"{base}{old}.{field}")
    if source:
        raise KeyError(f"Unexpected ESM-2 parameter: {next(iter(source))}")
    state_dict[f"{prefix}rotary_embeddings.inv_freq"] = frequencies
    return state_dict


class ConvertConfig(ConvertConfig_):
    root: str = os.path.dirname(__file__)
    output_path: str = Config.model_type
    default_variant: str | None = "esm2-650m"
    contact_checkpoint_path: str | None = None

    def post(self):
        if self.output_path != Config.model_type:
            return super().post()
        checkpoint_path = Path(self.checkpoint_path).stem.lower()
        match = re.fullmatch(r"esm2_t\d+_(\d+[mb])_ur50d", checkpoint_path)
        if match is None:
            raise ValueError(f"Cannot infer ESM-2 variant size from {self.checkpoint_path}")
        self.output_path = f"{Config.model_type}-{match[1]}"
        super().post()


if __name__ == "__main__":
    config = ConvertConfig()
    config.parse()  # type: ignore[attr-defined]
    convert_checkpoint(config)
