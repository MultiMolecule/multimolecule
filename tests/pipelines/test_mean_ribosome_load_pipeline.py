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

import pytest
import torch
from transformers.pipelines import PIPELINE_REGISTRY

from multimolecule import (
    AutoModelForMeanRibosomeLoadPrediction,
    BassetConfig,
    FramepoolConfig,
    MmSpliceConfig,
    Optimus5PrimeConfig,
    OptMrlConfig,
    RnaTokenizer,
    UtrLmConfig,
)
from multimolecule.pipelines.mean_ribosome_load import MeanRibosomeLoadPipeline


class _DummyModel(torch.nn.Module):
    base_model_prefix = "dummy"
    output_channels = ["mean_ribosome_load"]

    device = torch.device("cpu")

    def forward(self, input_ids=None, attention_mask=None):
        return {"logits": torch.ones(input_ids.size(0), 1)}


class _LibraryModel(_DummyModel):
    def forward(self, input_ids=None, attention_mask=None, library_indicator=None):
        return {"logits": library_indicator.sum(dim=1, keepdim=True)}


class _VectorModel(_DummyModel):
    output_channels = ["score_a", "score_b"]


def _pipeline(tokenizer, model=None) -> MeanRibosomeLoadPipeline:
    return MeanRibosomeLoadPipeline(
        model=model or _DummyModel(), tokenizer=tokenizer, task="mean-ribosome-load", device="cpu"
    )


def test_scalar_score(rna):
    pipeline = _pipeline(rna)
    model_outputs = {
        **rna("ACG", return_tensors="pt", add_special_tokens=False),
        "sequence": "ACG",
        "logits": torch.tensor([[1.25]]),
    }

    result = pipeline.postprocess(model_outputs)

    assert result["sequence"] == "ACG"
    assert result["channel"] == "mean_ribosome_load"
    assert result["score"] == pytest.approx(1.25)


@pytest.mark.parametrize("options", [{}, {"add_special_tokens": False}])
@torch.no_grad()
def test_utrlm_score(options):
    tokenizer = RnaTokenizer()
    config = UtrLmConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=1, intermediate_size=32, mfe_head={})
    model = AutoModelForMeanRibosomeLoadPrediction.from_config(config).eval()
    sequence = "ACGUAC"
    expected = model(**tokenizer(sequence, return_tensors="pt", **options)).logits_mfe.item()

    result = _pipeline(tokenizer, model)(sequence, tokenizer_kwargs=options)
    assert result["score"] == pytest.approx(expected)


def test_vector_scores(rna):
    pipeline = _pipeline(rna, _VectorModel())
    model_outputs = {
        **rna("AC", return_tensors="pt", add_special_tokens=False),
        "sequence": "AC",
        "logits": torch.tensor([[1.0, 2.0]]),
    }

    result = pipeline.postprocess(model_outputs)

    assert result["sequence"] == "AC"
    assert result["channels"] == ["score_a", "score_b"]
    assert result["scores"] == {"score_a": pytest.approx(1.0), "score_b": pytest.approx(2.0)}


def test_extra_inputs(rna):
    pipeline = _pipeline(rna, _LibraryModel())
    result = pipeline({"sequence": "AC", "library_indicator": [1.0, 2.0], "unused": [100.0]})
    assert result["score"] == pytest.approx(3.0)


def test_missing_sequence(rna):
    pipeline = _pipeline(rna)

    with pytest.raises(ValueError, match="sequence"):
        pipeline({"library_indicator": [1.0]})


def test_mean_ribosome_load_pipeline_is_registered():
    assert PIPELINE_REGISTRY.check_task("mean-ribosome-load")[0] == "mean-ribosome-load"


def test_mean_ribosome_load_pipeline_default_is_transformers_compatible():
    task = PIPELINE_REGISTRY.check_task("mean-ribosome-load")[1]

    assert task["default"]["model"] == ("multimolecule/optimus5prime", "main")


@pytest.mark.parametrize("config", [Optimus5PrimeConfig(), OptMrlConfig(), FramepoolConfig()])
def test_auto_model_prediction(config, rna):
    model = AutoModelForMeanRibosomeLoadPrediction.from_config(config).eval()
    result = _pipeline(rna, model)("AC" * 25)
    assert result["channel"] == "mean_ribosome_load"
    assert torch.isfinite(torch.tensor(result["score"]))


@pytest.mark.parametrize("config", [BassetConfig(), MmSpliceConfig()])
def test_mean_ribosome_load_auto_class_rejects_non_mean_ribosome_load_models(config):
    with pytest.raises(ValueError):
        AutoModelForMeanRibosomeLoadPrediction.from_config(config)
