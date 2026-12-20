# MultiMolecule
# Copyright (C) 2024-Present MultiMolecule

import pytest
import torch
from danling import NestedTensor
from torch import nn

from multimolecule import DnaBert2Model, DnaBertSModel
from multimolecule.modules import attention_forward


@pytest.mark.parametrize(
    "score_mod,expected",
    [
        (lambda score, batch, head, q, k: -score, (-torch.eye(2)).softmax(-1)),
        (lambda score, batch, head, q, k: k.float(), torch.arange(2, dtype=torch.bfloat16).softmax(-1).expand(2, 2)),
        (lambda s, batch, head, q, k: torch.where(q > k, s, -torch.inf), torch.tensor([[0.0, 0.0], [1.0, 0.0]])),
    ],
    ids=["negate", "key_bias", "strict_causal"],
)
def test_dense_score_modifier(score_mod, expected):
    states = torch.eye(2, dtype=expected.dtype)[None, None]
    context, _ = attention_forward(
        nn.Identity(),
        states,
        states,
        states,
        None,
        attn_implementation="eager",
        scaling=1.0,
        score_mod=score_mod,
    )
    torch.testing.assert_close(context, expected[None, :, None])


@pytest.mark.parametrize(
    "mask", [torch.tensor([[False, False], [True, False]]), torch.tensor([[-torch.inf, -torch.inf], [0.0, -torch.inf]])]
)
def test_fully_masked_query(mask):
    states = torch.eye(2)[None, None]
    output, _ = attention_forward(nn.Identity(), states, states, states, mask[None, None], attn_implementation="eager")
    torch.testing.assert_close(output[0, :, 0], torch.tensor([[0.0, 0.0], [1.0, 0.0]]))


def test_causal_cache_positions():
    keys = torch.zeros(1, 1, 5, 1)
    values = torch.arange(5.0).view_as(keys)
    context, _ = attention_forward(
        nn.Identity(),
        keys[:, :, :2],
        keys,
        values,
        None,
        attn_implementation="eager",
        is_causal=True,
        cache_position=torch.arange(2),
    )
    torch.testing.assert_close(context.flatten(), torch.tensor([0.0, 0.5]))


class TestNestedAttention:
    @pytest.fixture
    def states(self):
        return NestedTensor([torch.ones(2, n, 8) for n in (3, 4)])

    @pytest.mark.parametrize("model_cls", [DnaBert2Model, DnaBertSModel])
    @torch.no_grad()
    def test_alibi_weights(self, model_cls):
        config = model_cls.config_class(
            hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32
        )
        model = model_cls(config).eval()
        ids = NestedTensor([torch.tensor([1, 6, 2]), torch.tensor([1, 7, 8, 2])])

        weights = model(ids, output_attentions=True).attentions
        expected = model(ids[0][None], output_attentions=True).attentions
        torch.testing.assert_close(weights[0][0][:, :3, :3], expected[0][0])

    def test_dropout(self, states):
        context, _ = attention_forward(
            nn.Identity().train(),
            states,
            states,
            states,
            None,
            attn_implementation="eager",
            alibi_slopes=torch.ones(2),
            dropout=1.0,
        )
        for output in context:
            torch.testing.assert_close(output, torch.zeros_like(output))

    def test_mask(self, states):
        value = NestedTensor([torch.randn_like(item) for item in states])
        mask = torch.tensor([[1, 0, 1, 0], [1, 0, 0, 1]])
        context, _ = attention_forward(
            nn.Identity(),
            states,
            states,
            value,
            mask,
            is_causal=True,
            attn_implementation="eager",
            alibi_slopes=torch.ones(2),
        )
        for output, row in zip(context, value):
            torch.testing.assert_close(output[:-1], row[:, 0].expand_as(output[:-1]))

    @pytest.mark.parametrize(
        "options",
        [
            {"attn_implementation": "sdpa"},
            {"alibi_slopes": torch.ones(2)},
            {"score_mod": lambda score, batch, head, q, k: score + torch.eye(5)[q, k]},
            {"score_mod": lambda score, batch, head, q, k: torch.where(q > k, score, -torch.inf)},
        ],
        ids=["sdpa", "alibi", "indexed_bias", "strict_causal"],
    )
    def test_cached_queries(self, options):
        keys = NestedTensor([torch.randn(2, n, 8) for n in (4, 5)])
        queries = NestedTensor([keys[0][:, 2:], keys[1]])
        options = {"attn_implementation": "eager", "is_causal": True, **options}
        full, _ = attention_forward(nn.Identity(), keys, keys, keys, None, **options)
        cached, _ = attention_forward(nn.Identity(), queries, keys, keys, None, **options)
        for output, reference in zip(cached, full):
            torch.testing.assert_close(output, reference[-len(output) :])

    @pytest.mark.parametrize("masked", [False, True])
    def test_score_modifier(self, masked):
        keys = NestedTensor([torch.randn(2, n, 8) for n in (4, 5)])
        queries = NestedTensor([keys[0][:, 2:], keys[1]])
        mask = torch.tensor([[0, 1, 1, 1, 0], [0, 1, 1, 1, 1]]) if masked else None
        context, _ = attention_forward(
            nn.Identity(),
            queries,
            keys,
            keys,
            mask,
            attn_implementation="eager",
            score_mod=lambda score, batch, head, q, k: score * 0,
        )
        for output, values in zip(context, keys):
            allowed = values[:, 1:] if masked else values
            torch.testing.assert_close(output, allowed.mean(dim=1).expand_as(output))
