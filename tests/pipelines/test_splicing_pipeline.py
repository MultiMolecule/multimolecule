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
from transformers import pipeline
from transformers.pipelines import PIPELINE_REGISTRY

from multimolecule import (
    AutoModelForSpliceSitePrediction,
    AutoModelForSpliceVariantEffectPrediction,
    DnaTokenizer,
    MaxEntScanConfig,
    MaxEntScanModel,
    MmSpliceConfig,
    MtSpliceConfig,
    OpenSpliceAiConfig,
    OpenSpliceAiForTokenPrediction,
    OpenSpliceAiStageConfig,
    PangolinConfig,
    PangolinStageConfig,
    SpTransformerConfig,
    SpTransformerFeatureEncoderConfig,
)
from multimolecule.pipelines.splicing import SpliceSitePipeline, SpliceVariantEffectPipeline


@pytest.fixture
def pangolin():
    stage = PangolinStageConfig(num_blocks=1, kernel_size=3, dilation=1)
    return PangolinConfig(context=4, num_tissues=1, tissue_names=["heart"], num_ensemble=1, stages=[stage])


@pytest.fixture
def sptransformer_config():
    return SpTransformerConfig(
        context=2,
        hidden_size=8,
        encoders=[SpTransformerFeatureEncoderConfig(hidden_size=4)],
        attention_hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_local_attention_heads=1,
        intermediate_size=32,
        bucket_size=4,
        max_seq_len=8,
        num_tissues=2,
        tissue_names=["brain", "heart"],
    )


@pytest.fixture
def openspliceai():
    stage = OpenSpliceAiStageConfig(num_blocks=1, kernel_size=3, dilation=1)
    return OpenSpliceAiForTokenPrediction(OpenSpliceAiConfig(hidden_size=4, context=4, stages=[stage])).eval()


@pytest.fixture
def variant(dna):
    return SpliceVariantEffectPipeline(model=MaxEntScanModel(MaxEntScanConfig()), tokenizer=dna)


@pytest.mark.parametrize(
    "nmers, codon, sequence, step", [(1, False, "ACG", 1), (3, False, "ACGCA", 1), (3, True, "AAACCCGGG", 3)]
)
def test_splice_probabilities(nmers, codon, sequence, step):
    dna = DnaTokenizer(nmers=nmers, codon=codon)
    pipeline = SpliceSitePipeline(
        model=MaxEntScanModel(MaxEntScanConfig()), tokenizer=dna, threshold=0.99, output_scores=False
    )
    model_outputs = {
        **dna(sequence, return_tensors="pt", add_special_tokens=False),
        "sequence": sequence,
        "logits": torch.tensor([[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]]),
    }

    default = pipeline.postprocess(model_outputs)
    assert default["splice_sites"] == []
    assert "scores" not in default
    result = pipeline.postprocess(model_outputs, threshold=0.8, output_scores=True)

    assert result["sequence"] == sequence
    assert result["channels"] == ["no_splice", "acceptor", "donor"]
    assert [(site["position"], site["nucleotide"], site["type"]) for site in result["splice_sites"]] == [
        (step, "C", "acceptor"),
        (2 * step, "G", "donor"),
    ]
    assert [site["score"] for site in result["splice_sites"]] == pytest.approx([0.9867033, 0.9867033])
    assert len(result["scores"]) == 3


def test_pangolin_tissue_channels(dna, pangolin):
    model = AutoModelForSpliceSitePrediction.from_config(pangolin)
    pipeline = SpliceSitePipeline(model=model, tokenizer=dna)
    model_outputs = {
        **dna("AC", return_tensors="pt", add_special_tokens=False),
        "sequence": "AC",
        "probabilities": torch.tensor([[[0.1, 0.9, 0.4], [0.7, 0.3, 0.2]]]),
    }

    result = pipeline.postprocess(model_outputs, threshold=0.5)

    assert result["channels"] == ["heart_no_splice", "heart_splice_site", "heart_usage"]
    assert result["splice_sites"] == [
        {"position": 0, "nucleotide": "A", "type": "heart_splice_site", "score": pytest.approx(0.9)}
    ]


def test_scalar_delta(variant):
    model_outputs = {
        "reference_sequence": "ACG",
        "alternative_sequence": "ATG",
        "reference_outputs": {"logits": torch.tensor([[1.0]])},
        "alternative_outputs": {"logits": torch.tensor([[1.75]])},
    }

    result = variant.postprocess(model_outputs)

    assert result["reference_sequence"] == "ACG"
    assert result["alternative_sequence"] == "ATG"
    assert result["channels"] == ["score"]
    assert result["reference_score"] == pytest.approx(1.0)
    assert result["alternative_score"] == pytest.approx(1.75)
    assert result["delta_score"] == pytest.approx(0.75)


def test_native_delta(variant):
    model_outputs = {
        "reference_sequence": "AAAA",
        "alternative_sequence": "AAAT",
        "logits": torch.tensor([[0.25]]),
    }

    result = variant.postprocess(model_outputs)

    assert result["channels"] == ["score"]
    assert result["delta_score"] == pytest.approx(0.25)
    assert "reference_score" not in result


def test_ranked_position_deltas(dna, openspliceai):
    variant = SpliceVariantEffectPipeline(model=openspliceai, tokenizer=dna)
    model_outputs = {
        "reference_sequence": "ACG",
        "alternative_sequence": "ATG",
        "reference_outputs": {"logits": torch.tensor([[[5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 5.0]]])},
        "alternative_outputs": {"logits": torch.tensor([[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 5.0, 0.0]]])},
    }

    result = variant.postprocess(model_outputs, top_k=1)

    assert result["position_index_base"] == 0
    assert result["variant_effects"] == [
        {
            "position": 1,
            "reference_nucleotide": "C",
            "alternative_nucleotide": "T",
            "channel": "acceptor",
            "delta_score": pytest.approx(0.9800549),
            "direction": "gain",
            "reference_score": pytest.approx(0.00664835),
            "alternative_score": pytest.approx(0.9867033),
        }
    ]


@pytest.mark.parametrize("side,window", [("left", slice(-4, None)), ("right", slice(4))])
def test_variant_truncation(dna, openspliceai, side, window):
    dna.truncation_side = side
    predict = SpliceVariantEffectPipeline(model=openspliceai, tokenizer=dna, device=-1)
    reference, alternative = "AAAACGTA", "ATAACGTC"
    result = predict(reference, alternative, tokenizer_kwargs={"truncation": True, "max_length": 4})

    assert result == predict(reference[window], alternative[window])


def test_invalid_alternative(variant):
    with pytest.raises(ValueError, match="alternative"):
        variant("ACG")
    with pytest.raises(ValueError, match="same length"):
        variant("ACG", alternative="AC")


@pytest.mark.parametrize(
    "task, model",
    [
        ("splice-site", "openspliceai-mane.400"),
        ("splice-variant-effect", "mmsplice"),
    ],
)
def test_default_models(task, model):
    name, details, _ = PIPELINE_REGISTRY.check_task(task)
    assert name == task
    assert details["default"]["model"] == (f"multimolecule/{model}", "main")


@pytest.mark.parametrize("config", ["pangolin", "sptransformer_config"])
def test_splicing_auto_predictions(request, config, dna):
    config = request.getfixturevalue(config)
    site = AutoModelForSpliceSitePrediction.from_config(config).eval()
    variant = AutoModelForSpliceVariantEffectPrediction.from_config(config).eval()
    sequence = "ACGT"
    predict = pipeline("splice-site", model=site, tokenizer=dna, device=-1)
    result = predict(sequence)
    assert len(result["scores"]) == len(sequence)
    predict = pipeline("splice-variant-effect", model=variant, tokenizer=dna, device=-1)
    effects = predict(sequence, sequence)
    assert effects["channels"] == result["channels"]
    assert len(effects["delta_scores"]) == len(sequence)
    assert effects["variant_effects"]
    assert all(effect["delta_score"] == 0 for effect in effects["variant_effects"])


def test_splicing_channels(openspliceai, sptransformer_config):
    scores, channels = openspliceai.postprocess(torch.tensor([[[5.0, 0.0, 0.0]]]))

    assert channels == ["no_splice", "acceptor", "donor"]
    assert scores.sum(dim=-1).item() == pytest.approx(1.0)

    sptransformer = AutoModelForSpliceSitePrediction.from_config(sptransformer_config)
    scores, channels = sptransformer.postprocess(torch.tensor([[[5.0, 0.0, 0.0, 0.25, 0.5]]]))

    assert channels == ["no_splice", "acceptor", "donor", "brain", "heart"]
    assert scores[..., :3].sum(dim=-1).item() == pytest.approx(1.0)
    assert scores[..., 3:].tolist() == [[[0.25, 0.5]]]


def test_parameter_free_maxentscan(dna):
    model = MaxEntScanModel(MaxEntScanConfig())

    predictor = pipeline("splice-site", model=model, tokenizer=dna, device=-1)
    result = predictor("CAGGTAAGT")

    assert result["sequence"] == "CAGGTAAGT"
    assert result["channels"] == ["score"]
    assert isinstance(result["score"], float)


class TestSpliceBatches:
    @pytest.fixture(params=["left", "right"])
    def tokenizer(self, request, rna):
        rna.padding_side = request.param
        return rna

    def test_unmasked_n(self, openspliceai, tokenizer):
        openspliceai.config.output_contexts = True
        predict = pipeline("splice-site", model=openspliceai, tokenizer=tokenizer, device=-1)
        sequence = "ANCG"
        result = predict([sequence, "ACGUAU", "ACGUGG"], batch_size=3)[0]

        assert result["sequence"] == sequence
        assert "".join(row["nucleotide"] for row in result["scores"]) == sequence
        scores = torch.tensor([[row[c] for c in result["channels"]] for row in result["scores"]])
        expected = openspliceai(**tokenizer(sequence, return_tensors="pt")).logits.softmax(-1)[0]
        torch.testing.assert_close(scores, expected)

    def test_without_attention_mask(self, openspliceai, tokenizer):
        predict = pipeline("splice-site", model=openspliceai, tokenizer=tokenizer, device=-1)
        result = predict(["NACN", "ACGUAU"], batch_size=2, tokenizer_kwargs={"return_attention_mask": False})[0]

        assert result["sequence"] == "NACN"
        assert "".join(row["nucleotide"] for row in result["scores"]) == "NACN"

    def test_identical_variants(self, openspliceai, tokenizer):
        predict = pipeline("splice-variant-effect", model=openspliceai, tokenizer=tokenizer, device=-1)
        pairs = [{"reference": s, "alternative": s} for s in ("AC", "ACGU")]
        result = predict(pairs, batch_size=2, tokenizer_kwargs={"return_attention_mask": False})[0]

        assert all(row[c] == 0 for row in result["delta_scores"] for c in result["channels"])

    def test_variant_scores(self, openspliceai, tokenizer):
        predict = pipeline("splice-variant-effect", model=openspliceai, tokenizer=tokenizer, device=-1)
        pairs = [{"reference": "ACG", "alternative": "AUG"}, {"reference": "GGCU", "alternative": "GGCA"}]
        results = predict(pairs, batch_size=2)

        assert len(results) == len(pairs)
        for pair, result in zip(pairs, results):
            expected = predict(pair)
            assert result["alternative_sequence"] == pair["alternative"]
            for channel in result["channels"]:
                assert [row[channel] for row in result["delta_scores"]] == pytest.approx(
                    [row[channel] for row in expected["delta_scores"]], abs=1e-6
                )

    @pytest.mark.parametrize("config", [MmSpliceConfig(), MtSpliceConfig(hidden_size=4, num_blocks=1)])
    @pytest.mark.parametrize("return_attention_mask", [True, False])
    def test_paired_batches(self, tokenizer, config, return_attention_mask):
        model = AutoModelForSpliceVariantEffectPrediction.from_config(config).eval()
        predict = SpliceVariantEffectPipeline(model=model, tokenizer=tokenizer, device="cpu")
        pairs = [{"reference": "ACGU" * n, "alternative": "UGCA" * n} for n in (80, 150)]
        expected = predict(pairs[0])["delta_score"]
        results = predict(pairs, batch_size=2, tokenizer_kwargs={"return_attention_mask": return_attention_mask})

        torch.testing.assert_close(torch.tensor(results[0]["delta_score"]), torch.tensor(expected))
