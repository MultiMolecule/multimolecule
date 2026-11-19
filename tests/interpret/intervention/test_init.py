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

from contextlib import nullcontext

import pytest
import torch
from torch import nn
from transformers import DynamicCache, QuantizedCache

from multimolecule import RnaFmConfig, RnaFmModel
from multimolecule.interpret.intervention import compare


class Prediction(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Identity()
        self.unused = nn.Identity()

    def forward(self, *, values, offset=0):
        return {"logits": self.features(values).sum(dim=-1) + offset}


class TestCompare:
    @pytest.fixture
    def model(self):
        return Prediction()

    @pytest.fixture
    def inputs(self):
        return {"values": torch.tensor([[1.0, 2.0], [2.0, -1.0]])}

    def test_compares_named_inputs(self, model, inputs):
        result = compare(
            model,
            inputs,
            replacements={model.features: torch.zeros_like},
            model_kwargs={"offset": 2},
        )

        torch.testing.assert_close(result.original, torch.tensor([5.0, 3.0]))
        torch.testing.assert_close(result.intervened, torch.tensor([2.0, 2.0]))
        torch.testing.assert_close(result.delta, torch.tensor([-3.0, -1.0]))

    @pytest.mark.parametrize("quantized", [False, True], ids=["dynamic", "fp8"])
    def test_preserves_decoder_prefix(self, quantized):
        config = RnaFmConfig(
            hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, is_decoder=True
        )
        model = RnaFmModel(config).eval()
        tokens = torch.tensor([[1, 5, 6]])

        def prefix():
            cache = QuantizedCache(backend="fp8", config=config) if quantized else DynamicCache(config=config)
            model(tokens[:, :-1], past_key_values=cache, use_cache=True)
            return cache

        cache = prefix()
        result = compare(
            model,
            tokens[:, -1:],
            model_kwargs={"past_key_values": cache, "use_cache": True},
            replacements={model.get_input_embeddings(): lambda activation: activation},
            output="last_hidden_state",
        )

        expected = model(tokens[:, -1:], past_key_values=prefix(), use_cache=True).last_hidden_state
        torch.testing.assert_close(result.original, expected)
        torch.testing.assert_close(result.intervened, expected)
        assert cache.get_seq_length() == 2

    @pytest.mark.parametrize("fails", [False, True], ids=["success", "transform-error"])
    def test_restores_model(self, model, inputs, fails):
        def replace(values):
            if fails:
                raise RuntimeError("failed transform")
            return torch.zeros_like(values)

        expected = pytest.raises(RuntimeError, match="failed transform") if fails else nullcontext()
        with expected:
            compare(model, inputs, replacements={"features": replace})

        torch.testing.assert_close(model(**inputs)["logits"], torch.tensor([3.0, 1.0]))

    def test_requires_replacement(self, model, inputs):
        with pytest.raises(TypeError, match="replacement"):
            compare(model, inputs, replacements={"features": lambda _: None})

    def test_reports_unreached_layer(self, model, inputs):
        with pytest.raises(RuntimeError, match="unused"):
            compare(model, inputs, replacements={"unused": torch.zeros_like})

    def test_rejects_duplicate_layers(self, model, inputs):
        with pytest.raises(ValueError, match="same submodule"):
            compare(model, inputs, replacements={"features": torch.zeros_like, model.features: torch.zeros_like})
