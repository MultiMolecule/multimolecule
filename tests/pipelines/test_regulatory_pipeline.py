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

from types import SimpleNamespace

import pytest
import torch
from transformers import pipeline
from transformers.pipelines import PIPELINE_REGISTRY

from multimolecule import (
    AutoModelForRegulatoryActivityPrediction,
    AutoModelForRegulatoryProfilePrediction,
    AutoModelForRegulatoryTrackPrediction,
    AutoModelForRegulatoryVariantEffectPrediction,
    BasenjiBlockConfig,
    BasenjiConfig,
    BassetConfig,
    BorzoiConfig,
    BpNetConfig,
    ChromBpNetConfig,
    ChromBpNetForProfilePrediction,
    DnaTokenizer,
)
from multimolecule.pipelines.regulatory import (
    RegulatoryActivityPipeline,
    RegulatoryProfilePipeline,
    RegulatoryTrackPipeline,
    RegulatoryVariantEffectPipeline,
)


class _DummyModel(torch.nn.Module):
    device = torch.device("cpu")

    def __init__(self, id2label=None):
        super().__init__()
        self.config = SimpleNamespace(id2label=id2label)

    def forward(self, input_ids=None, attention_mask=None):
        return {"logits": torch.ones(input_ids.size(0), 1)}


class _FeatureModel(_DummyModel):
    def forward(self, input_ids=None, attention_mask=None, features=None):
        return {"logits": features.sum(dim=-1, keepdim=True)}


class _TokenModel(_DummyModel):
    def forward(self, input_ids, attention_mask=None):
        return {"logits": input_ids.float().unsqueeze(-1)}


class _PostprocessModel(_DummyModel):
    output_channels = ["processed_a", "processed_b"]

    def postprocess(self, outputs):
        return outputs["logits"] + 1


class _ProfileModel(_DummyModel):
    def __init__(self):
        super().__init__({0: "plus", 1: "minus"})

    def postprocess(self, outputs):
        return outputs["profile_logits"] + outputs["count_logits"].unsqueeze(1)


def test_activity_scores(dna):
    pipeline = RegulatoryActivityPipeline(model=_DummyModel({0: "cell_a", 1: "cell_b"}), tokenizer=dna)
    model_outputs = {
        **dna("ACG", return_tensors="pt", add_special_tokens=False),
        "sequence": "ACG",
        "logits": torch.tensor([[1.0, 2.0]]),
    }

    result = pipeline.postprocess(model_outputs)

    assert result["sequence"] == "ACG"
    assert result["channels"] == ["cell_a", "cell_b"]
    assert result["scores"] == {"cell_a": pytest.approx(1.0), "cell_b": pytest.approx(2.0)}


def test_processed_activity_scores(dna):
    model = _PostprocessModel()
    pipeline = RegulatoryActivityPipeline(model=model, tokenizer=dna)
    model_outputs = {
        **dna("ACG", return_tensors="pt", add_special_tokens=False),
        "sequence": "ACG",
        "logits": torch.tensor([[1.0, 2.0]]),
    }

    result = pipeline.postprocess(model_outputs)

    assert result["channels"] == ["processed_a", "processed_b"]
    assert result["scores"] == {"processed_a": pytest.approx(2.0), "processed_b": pytest.approx(3.0)}


@pytest.mark.parametrize("model, expected", [(_FeatureModel, 3.0), (_DummyModel, 1.0)])
def test_activity_features(dna, model, expected):
    predict = RegulatoryActivityPipeline(model=model(), tokenizer=dna)
    assert predict("AC", features=[1.0, 2.0])["score"] == pytest.approx(expected)


def test_unknown_kmers():
    predict = RegulatoryActivityPipeline(model=_DummyModel(), tokenizer=DnaTokenizer(nmers=3))
    assert predict("ACGTRACGT")["sequence"] == "ACGTRACGT"


def test_binned_scores(dna):
    model = _DummyModel()
    model.config = BorzoiConfig(
        sequence_length=128, target_length=2, num_labels=2, id2label={0: "track_a", 1: "track_b"}
    )
    pipeline = RegulatoryTrackPipeline(model=model, tokenizer=dna)
    sequence = "ACGT" * 32
    model_outputs = {
        **dna(sequence, return_tensors="pt", add_special_tokens=False),
        "sequence": sequence,
        "logits": torch.tensor([[[0.1, 0.2], [0.3, 0.4]]]),
    }

    result = pipeline.postprocess(model_outputs)

    assert result["sequence"] == sequence
    assert result["bin_index_base"] == 0
    assert result["bin_size"] == result["bin_stride"] == 32
    assert result["channels"] == ["track_a", "track_b"]
    assert result["tracks"] == [
        {"bin": 0, "track_a": pytest.approx(0.1), "track_b": pytest.approx(0.2)},
        {"bin": 1, "track_a": pytest.approx(0.3), "track_b": pytest.approx(0.4)},
    ]


def test_single_bin_channels(dna):
    pipeline = RegulatoryTrackPipeline(model=_DummyModel({0: "track_a", 1: "track_b"}), tokenizer=dna)
    model_outputs = {
        **dna("A", return_tensors="pt", add_special_tokens=False),
        "sequence": "A",
        "logits": torch.tensor([[[0.1, 0.2]]]),
    }

    result = pipeline.postprocess(model_outputs)

    assert result["tracks"] == [{"bin": 0, "track_a": pytest.approx(0.1), "track_b": pytest.approx(0.2)}]


def test_profile_scores(dna):
    pipeline = RegulatoryProfilePipeline(model=_ProfileModel(), tokenizer=dna)
    model_outputs = {
        **dna("AC", return_tensors="pt", add_special_tokens=False),
        "sequence": "AC",
        "profile_logits": torch.tensor([[[0.1, 0.2], [0.3, 0.4]]]),
        "count_logits": torch.tensor([[1.0, 2.0]]),
    }

    result = pipeline.postprocess(model_outputs)

    assert result["sequence"] == "AC"
    assert result["position_index_base"] == 0
    assert result["channels"] == ["plus", "minus"]
    assert result["profile"] == [
        {"position": 0, "nucleotide": "A", "plus": pytest.approx(1.1), "minus": pytest.approx(2.2)},
        {"position": 1, "nucleotide": "C", "plus": pytest.approx(1.3), "minus": pytest.approx(2.4)},
    ]


def test_scalar_delta(dna):
    pipeline = RegulatoryVariantEffectPipeline(model=_DummyModel(), tokenizer=dna)
    model_outputs = {
        "reference_sequence": "ACG",
        "alternative_sequence": "ATG",
        "reference_outputs": {"logits": torch.tensor([[1.0]])},
        "alternative_outputs": {"logits": torch.tensor([[1.75]])},
    }

    result = pipeline.postprocess(model_outputs)

    assert result["reference_sequence"] == "ACG"
    assert result["alternative_sequence"] == "ATG"
    assert result["channels"] == ["score"]
    assert result["reference_score"] == pytest.approx(1.0)
    assert result["alternative_score"] == pytest.approx(1.75)
    assert result["delta_score"] == pytest.approx(0.75)
    assert result["variant_effects"] == [
        {
            "channel": "score",
            "delta_score": pytest.approx(0.75),
            "direction": "gain",
            "reference_score": pytest.approx(1.0),
            "alternative_score": pytest.approx(1.75),
        }
    ]


def test_ranked_channel_deltas(dna):
    model = _DummyModel({0: "K562", 1: "HepG2"})
    pipeline = RegulatoryVariantEffectPipeline(model=model, tokenizer=dna)
    model_outputs = {
        "reference_sequence": "ACG",
        "alternative_sequence": "ATG",
        "reference_outputs": {"logits": torch.tensor([[1.0, 4.0]])},
        "alternative_outputs": {"logits": torch.tensor([[3.5, 3.0]])},
    }

    result = pipeline.postprocess(model_outputs, top_k=1)

    assert result["delta_scores"] == {"K562": pytest.approx(2.5), "HepG2": pytest.approx(-1.0)}
    assert result["variant_effects"] == [
        {
            "channel": "K562",
            "delta_score": pytest.approx(2.5),
            "direction": "gain",
            "reference_score": pytest.approx(1.0),
            "alternative_score": pytest.approx(3.5),
        }
    ]


def test_binned_deltas(dna):
    model = _DummyModel({0: "track"})
    model.config.pool_factor = 128
    pipeline = RegulatoryVariantEffectPipeline(model=model, tokenizer=dna)
    model_outputs = {
        "reference_sequence": "A" * 256,
        "alternative_sequence": "C" * 256,
        "reference_outputs": {"logits": torch.tensor([[[1.0], [4.0]]])},
        "alternative_outputs": {"logits": torch.tensor([[[3.0], [1.0]]])},
    }

    result = pipeline.postprocess(model_outputs, top_k=1)

    assert result["bin_index_base"] == 0
    assert result["delta_scores"] == [
        {"bin": 0, "track": pytest.approx(2.0)},
        {"bin": 1, "track": pytest.approx(-3.0)},
    ]
    assert result["variant_effects"] == [
        {
            "bin": 1,
            "channel": "track",
            "delta_score": pytest.approx(-3.0),
            "direction": "loss",
            "reference_score": pytest.approx(4.0),
            "alternative_score": pytest.approx(1.0),
        }
    ]


@pytest.mark.parametrize("codon, length", [(False, 4), (True, 6)])
def test_variant_window(codon, length):
    tokenizer = DnaTokenizer(nmers=3, codon=codon)
    predict = RegulatoryVariantEffectPipeline(model=_DummyModel(), tokenizer=tokenizer)
    reference, alternative = "ACGTACGTA", "ACGAACGTA"
    result = predict(reference, alternative, tokenizer_kwargs={"truncation": True, "max_length": 2})

    assert result["reference_sequence"] == reference[:length]
    assert result["alternative_sequence"] == alternative[:length]


@pytest.mark.parametrize("side, codon", [("right", False), ("left", True)])
def test_batched_variants(side, codon):
    tokenizer = DnaTokenizer(nmers=3, codon=codon, padding_side=side)
    predict = RegulatoryVariantEffectPipeline(model=_TokenModel(), tokenizer=tokenizer)
    pairs = [
        {"reference": "AAACCC", "alternative": "AAATCC"},
        {"reference": "ACGTACGTA", "alternative": "ACGAACGTA"},
    ]
    results = predict(pairs, batch_size=2, tokenizer_kwargs={"truncation": True, "max_length": 20})

    assert results == [predict(pair) for pair in pairs]
    expected = [0, 3] if codon else [0, 1, 2, 3]
    assert [row["position"] for row in results[0]["delta_scores"]] == expected
    assert sorted(row["position"] for row in results[0]["variant_effects"]) == expected


def test_invalid_alternative(dna):
    pipeline = RegulatoryVariantEffectPipeline(model=_DummyModel(), tokenizer=dna)

    with pytest.raises(ValueError, match="alternative"):
        pipeline("ACG")
    with pytest.raises(ValueError, match="same length"):
        pipeline("ACG", alternative="AC")


@pytest.mark.parametrize(
    "task, model",
    [
        ("regulatory-activity", "basset"),
        ("regulatory-track", "enformer"),
        ("regulatory-profile", "bpnet"),
        ("regulatory-variant-effect", "deepsea"),
    ],
)
def test_default_models(task, model):
    name, details, _ = PIPELINE_REGISTRY.check_task(task)
    assert name == task
    assert details["default"]["model"] == (f"multimolecule/{model}", "main")


def test_regulatory_auto_predictions(dna):
    basset_config = BassetConfig(
        sequence_length=16,
        num_conv_layers=1,
        conv_channels=[2],
        conv_kernel_sizes=[3],
        conv_pool_sizes=[1],
        fc_sizes=[4],
        num_labels=2,
    )
    basenji_config = BasenjiConfig(
        sequence_length=8,
        stem_channels=2,
        stem_pool_size=1,
        conv_tower_channels=[2],
        blocks=BasenjiBlockConfig(num_blocks=1, bottleneck_size=1),
        crop_bins=0,
        head_hidden_size=2,
        num_labels=2,
    )
    bpnet_config = BpNetConfig(hidden_size=2, num_dilated_layers=1, num_tasks=1, num_strands=1)

    activity = AutoModelForRegulatoryActivityPrediction.from_config(basset_config).eval()
    variant = AutoModelForRegulatoryVariantEffectPrediction.from_config(basset_config).eval()
    track = AutoModelForRegulatoryTrackPrediction.from_config(basenji_config).eval()
    profile = AutoModelForRegulatoryProfilePrediction.from_config(bpnet_config).eval()

    sequence = "ACGT" * 4
    predict = pipeline("regulatory-activity", model=activity, tokenizer=dna, device=-1)
    assert len(predict(sequence)["scores"]) == 2
    predict = pipeline("regulatory-variant-effect", model=variant, tokenizer=dna, device=-1)
    assert list(predict(sequence, sequence)["delta_scores"].values()) == [0.0, 0.0]
    predict = pipeline("regulatory-track", model=track, tokenizer=dna, device=-1)
    assert len(predict(sequence[:8])["channels"]) == 2
    predict = pipeline("regulatory-profile", model=profile, tokenizer=dna, device=-1)
    assert len(predict(sequence)["profile"]) == len(sequence)


class TestCenteredProfiles:
    @pytest.fixture
    def model(self):
        config = ChromBpNetConfig(
            sequence_length=12,
            profile_length=4,
            hidden_size=2,
            bias_hidden_size=2,
            stem_kernel_size=3,
            num_dilated_layers=1,
            bias_num_dilated_layers=1,
            profile_kernel_size=3,
        )
        return ChromBpNetForProfilePrediction(config).eval()

    def test_profile_positions(self, model, dna):
        predict = pipeline("regulatory-profile", model=model, tokenizer=dna, device=-1)
        sequence = "AAAACNTCGGGG"
        result = predict(sequence)
        assert [(row["position"], row["nucleotide"]) for row in result["profile"]] == list(enumerate("CNTC", 4))

    def test_truncated_profile(self, model, dna):
        dna.truncation_side = "left"
        predict = RegulatoryVariantEffectPipeline(model=model, tokenizer=dna, device=-1)
        reference, alternative = "AAAACCCCGGGG", "AAAATTTTGGGG"
        result = predict("AC" + reference, "AC" + alternative, tokenizer_kwargs={"truncation": True, "max_length": 12})

        assert result == predict(reference, alternative)

    def test_variant_positions(self, model, dna):
        predict = pipeline("regulatory-variant-effect", model=model, tokenizer=dna, device=-1)
        reference, alternative = "AAAACCCCGGGG", "AAAATTTTGGGG"
        pairs = [
            {"reference": reference, "alternative": alternative},
            {"reference": alternative, "alternative": reference},
        ]
        results = predict(pairs, batch_size=2)

        assert len(results) == len(pairs)
        for pair, result in zip(pairs, results):
            for side in ("reference", "alternative"):
                assert [(row["position"], row["nucleotide"]) for row in result[f"{side}_scores"]] == list(
                    enumerate(pair[side][4:8], 4)
                )
            assert [row["position"] for row in result["delta_scores"]] == [4, 5, 6, 7]
            assert sorted(effect["position"] for effect in result["variant_effects"]) == [4, 5, 6, 7]
            for effect in result["variant_effects"]:
                for side in ("reference", "alternative"):
                    assert effect[f"{side}_nucleotide"] == pair[side][effect["position"]]
