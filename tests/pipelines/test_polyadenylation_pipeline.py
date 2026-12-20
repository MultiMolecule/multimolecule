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
    Aparent2Config,
    AparentConfig,
    AutoModelForPolyadenylationPrediction,
    BassetConfig,
    MmSpliceConfig,
)
from multimolecule.pipelines.polyadenylation import PolyadenylationPipeline


class _CleavageModel(torch.nn.Module):
    base_model_prefix = "dummy"
    output_channels = ["cleavage_0", "cleavage_1", "no_cleavage"]

    device = torch.device("cpu")

    def forward(self, input_ids=None, attention_mask=None):
        return {"logits": torch.zeros(input_ids.size(0), 3)}

    def postprocess(self, outputs):
        return torch.softmax(outputs["logits"], dim=-1)


class _IsoformModel(_CleavageModel):
    output_channels = ["isoform_proportion"]

    def forward(self, input_ids=None, attention_mask=None):
        return {"logits": torch.zeros(input_ids.size(0), 1)}

    def postprocess(self, outputs):
        return torch.sigmoid(outputs["logits"])


def _pipeline(tokenizer, model=None) -> PolyadenylationPipeline:
    return PolyadenylationPipeline(
        model=model or _CleavageModel(), tokenizer=tokenizer, task="polyadenylation", device="cpu"
    )


def test_cleavage_distribution(dna):
    pipeline = _pipeline(dna)
    model_outputs = {
        **dna("ACG", return_tensors="pt", add_special_tokens=False),
        "sequence": "ACG",
        "logits": torch.tensor([[0.0, 1.0, 2.0]]),
    }

    result = pipeline.postprocess(model_outputs)

    assert result["sequence"] == "ACG"
    assert result["cleavage_distribution"] == [
        {"position": 0, "probability": pytest.approx(0.0900306)},
        {"position": 1, "probability": pytest.approx(0.2447285)},
        {"event": "no_cleavage", "probability": pytest.approx(0.665241)},
    ]


def test_isoform_score(dna):
    pipeline = _pipeline(dna, _IsoformModel())
    model_outputs = {
        **dna("ACG", return_tensors="pt", add_special_tokens=False),
        "sequence": "ACG",
        "logits": torch.tensor([[0.0]]),
    }

    result = pipeline.postprocess(model_outputs)

    assert result["sequence"] == "ACG"
    assert result["channel"] == "isoform_proportion"
    assert result["score"] == pytest.approx(0.5)


def test_missing_sequence(dna):
    pipeline = _pipeline(dna)

    with pytest.raises(ValueError, match="sequence"):
        pipeline({})


def test_polyadenylation_pipeline_is_registered():
    assert PIPELINE_REGISTRY.check_task("polyadenylation")[0] == "polyadenylation"


def test_polyadenylation_pipeline_default_is_transformers_compatible():
    task = PIPELINE_REGISTRY.check_task("polyadenylation")[1]

    assert task["default"]["model"] == ("multimolecule/aparent2", "main")


@pytest.mark.parametrize("config", [AparentConfig(), Aparent2Config()])
def test_auto_model_prediction(config, dna):
    model = AutoModelForPolyadenylationPrediction.from_config(config).eval()
    result = _pipeline(dna, model)("A" * config.sequence_length)
    if config.num_labels == 1:
        assert result["channel"] == "isoform_proportion"
        assert 0 <= result["score"] <= 1
    else:
        rows = result["cleavage_distribution"]
        assert len(rows) == config.sequence_length + 1
        assert rows[-1]["event"] == "no_cleavage"
        assert sum(row["probability"] for row in rows) == pytest.approx(1)


@pytest.mark.parametrize("config", [BassetConfig(), MmSpliceConfig()])
def test_polyadenylation_auto_class_rejects_non_polyadenylation_models(config):
    with pytest.raises(ValueError):
        AutoModelForPolyadenylationPrediction.from_config(config)
