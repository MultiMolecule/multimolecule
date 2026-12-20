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
    A2zChromatinConfig,
    AutoModelForMethylationPrediction,
    BassetConfig,
    DeepCpgDnaConfig,
    MmSpliceConfig,
)
from multimolecule.pipelines.methylation import MethylationPipeline


class _DummyModel(torch.nn.Module):
    base_model_prefix = "dummy"
    output_channels = ["cell_a", "cell_b"]

    device = torch.device("cpu")

    def forward(self, input_ids=None, attention_mask=None):
        return {"logits": torch.zeros(input_ids.size(0), 2)}

    def postprocess(self, outputs):
        return torch.sigmoid(outputs["logits"])


def _pipeline(tokenizer, model=None) -> MethylationPipeline:
    return MethylationPipeline(model=model or _DummyModel(), tokenizer=tokenizer, task="methylation", device="cpu")


def test_sequence_level_scores(dna):
    pipeline = _pipeline(dna)
    model_outputs = {
        **dna("ACG", return_tensors="pt", add_special_tokens=False),
        "sequence": "ACG",
        "logits": torch.tensor([[0.0, 2.0]]),
    }

    result = pipeline.postprocess(model_outputs)

    assert result["sequence"] == "ACG"
    assert result["channels"] == ["cell_a", "cell_b"]
    assert result["scores"] == {"cell_a": pytest.approx(0.5), "cell_b": pytest.approx(0.880797)}


def test_missing_sequence(dna):
    pipeline = _pipeline(dna)

    with pytest.raises(ValueError, match="sequence"):
        pipeline({})


def test_methylation_pipeline_is_registered():
    assert PIPELINE_REGISTRY.check_task("methylation")[0] == "methylation"


def test_methylation_pipeline_default_is_transformers_compatible():
    task = PIPELINE_REGISTRY.check_task("methylation")[1]

    assert task["default"]["model"] == ("multimolecule/deepcpgdna-smallwood2014-serum", "main")


@pytest.mark.parametrize("config", [DeepCpgDnaConfig(), A2zChromatinConfig()])
def test_auto_model_prediction(config, dna):
    model = AutoModelForMethylationPrediction.from_config(config).eval()
    result = _pipeline(dna, model)("A" * config.sequence_length)
    assert len(result["channels"]) == config.num_labels
    scores = [result["score"]] if config.num_labels == 1 else result["scores"].values()
    assert all(0 <= score <= 1 for score in scores)


@pytest.mark.parametrize("config", [BassetConfig(), MmSpliceConfig()])
def test_methylation_auto_class_rejects_non_methylation_models(config):
    with pytest.raises(ValueError):
        AutoModelForMethylationPrediction.from_config(config)
