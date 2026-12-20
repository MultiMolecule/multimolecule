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


import numpy as np
import pytest
import torch
from transformers.pipelines.base import PipelineException

from multimolecule import (
    RnaMsmConfig,
    RnaMsmForSecondaryStructurePrediction,
    RnaTokenizer,
    SpotRnaConfig,
    SpotRnaModel,
)
from multimolecule.pipelines.rna_secondary_structure import RnaSecondaryStructurePipeline


class _DummyModel(torch.nn.Module):
    base_model_prefix = "dummy"
    device = torch.device("cpu")

    def forward(self, **kwargs):
        scores = torch.tensor([[0, 0.7, 0, 0], [0.7, 0, 0.9, 0], [0, 0.9, 0, 0.7], [0, 0, 0.7, 0]])
        return {"contact_map": scores.unsqueeze(0)}


@pytest.fixture
def pipeline():
    return RnaSecondaryStructurePipeline(model=_DummyModel(), tokenizer=RnaTokenizer(), device="cpu")


@torch.no_grad()
def test_pairing_probabilities():
    tokenizer = RnaTokenizer()
    config = RnaMsmConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)
    model = RnaMsmForSecondaryStructurePrediction(config).eval()
    pipeline = RnaSecondaryStructurePipeline(model=model, tokenizer=tokenizer, device="cpu", output_contact_map=True)
    sequences = ["ACGU", "AC"]
    logits = model(**tokenizer(sequences, padding=True, return_tensors="pt")).logits

    single = pipeline(sequences[0])
    batch = pipeline(sequences, batch_size=2)
    assert [result["sequence"] for result in batch] == sequences
    np.testing.assert_allclose(single["contact_map"], batch[0]["contact_map"], atol=1e-6)
    for result, scores in zip(batch, logits):
        expected = scores.squeeze(-1).sigmoid().fill_diagonal_(0)
        np.testing.assert_allclose(result["contact_map"], expected.numpy(), atol=1e-6)


@pytest.mark.parametrize("return_attention_mask", [True, False])
def test_unknown_base(rna, return_attention_mask):
    config = SpotRnaConfig(module_configs=[{"num_conv_blocks": 1, "conv_channels": 4, "num_fc_blocks": 0}])
    model = SpotRnaModel(config).eval()
    pipeline = RnaSecondaryStructurePipeline(model=model, tokenizer=rna, device="cpu", output_contact_map=True)

    options = {"padding": "max_length", "max_length": 6, "return_attention_mask": return_attention_mask}
    output = pipeline("ACGN", tokenizer_kwargs=options)
    assert output["sequence"] == "ACGN"
    assert output["contact_map"].shape == (4, 4)


def test_postprocess_batch_respects_output_contact_map_override(pipeline):
    input_ids = pipeline.tokenizer(["AAA", "A"], padding=True, return_tensors="pt")["input_ids"]
    logits = torch.full((2, 3, 3), -10.0)
    logits[0, 0, 2] = 10.0
    logits[0, 2, 0] = 10.0
    model_outputs = {"input_ids": input_ids, "sequence": ["AAA", "A"], "logits": logits}

    results = pipeline.postprocess(model_outputs, output_contact_map=True)
    assert isinstance(results, list) and len(results) == 2

    assert results[0]["sequence"] == "AAA"
    assert results[0]["secondary_structure"] == "(.)"
    assert isinstance(results[0]["contact_map"], np.ndarray)
    assert results[0]["contact_map"].shape == (3, 3)

    assert results[1]["sequence"] == "A"
    assert results[1]["secondary_structure"] == "."
    assert isinstance(results[1]["contact_map"], np.ndarray)
    assert results[1]["contact_map"].shape == (1, 1)

    results_no_cm = pipeline.postprocess(model_outputs, output_contact_map=False)
    assert "contact_map" not in results_no_cm[0]
    assert "contact_map" not in results_no_cm[1]


def test_postprocess_single_returns_dict(pipeline):
    input_ids = pipeline.tokenizer("AAA", return_tensors="pt")["input_ids"]
    logits = torch.full((1, 3, 3), -10.0, dtype=torch.bfloat16)
    logits[0, 0, 2] = 10.0
    logits[0, 2, 0] = 10.0
    model_outputs = {"input_ids": input_ids, "sequence": "AAA", "logits": logits}

    original = logits.clone()
    result = pipeline.postprocess(model_outputs, output_contact_map=True)
    torch.testing.assert_close(logits, original)
    assert not result["contact_map"].diagonal().any()
    assert isinstance(result, dict)
    assert result["sequence"] == "AAA"
    assert result["secondary_structure"] == "(.)"
    assert isinstance(result["contact_map"], np.ndarray)
    assert result["contact_map"].shape == (3, 3)


@pytest.mark.parametrize(("matching", "structure"), [("greedy", ".()."), ("blossom", "()()")])
def test_matching(pipeline, matching, structure):
    result = pipeline("AAAA", matching=matching)
    assert result["secondary_structure"] == structure


def test_left_padding(pipeline):
    pipeline.tokenizer.padding_side = "left"
    result = pipeline("AAA", threshold=0.8, tokenizer_kwargs={"padding": "max_length", "max_length": 6})
    assert result["secondary_structure"] == "()."


def test_constructor_defaults():
    pipeline = RnaSecondaryStructurePipeline(
        model=_DummyModel(), tokenizer=RnaTokenizer(), device="cpu", threshold=0.95, output_contact_map=True
    )
    result = pipeline("AAAA")
    assert result["secondary_structure"] == "...."
    assert result["contact_map"].shape == (4, 4)
    assert pipeline("AAAA", threshold=0.8)["secondary_structure"] == ".()."


def test_invalid_matching(pipeline):
    with pytest.raises(PipelineException):
        pipeline("AAAA", matching="exact")
