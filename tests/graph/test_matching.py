# MultiMolecule
# Copyright (C) 2024-Present MultiMolecule

import itertools
from random import Random

import pytest
import torch

from multimolecule.graph import maximum_weight_matching


@pytest.fixture(params=["tree", "odd_cycles", "general"])
def weighted_graph(request):
    if request.param == "tree":
        return [(7, 2, 3), (2, 9, 4), (2, 4, 8), (4, 1, 6), (7, 5, 2)]
    if request.param == "odd_cycles":
        edges = [
            (1, 2, 8),
            (1, 3, 8),
            (2, 3, 10),
            (2, 4, 12),
            (3, 5, 12),
            (4, 5, 14),
            (4, 6, 12),
            (5, 7, 12),
            (6, 7, 14),
            (7, 8, 12),
        ]
        return [(a, b, weight / 2) for a, b, weight in edges]
    random = Random(793)
    return [
        (a, b, 100.0 + random.randrange(-10, 11))
        for a, b in itertools.combinations(range(12), 2)
        if random.random() < 0.45
    ]


class TestMaximumWeightMatching:
    @pytest.mark.parametrize("max_cardinality", [False, True])
    def test_objective_matches_networkx(self, device, weighted_graph, max_cardinality):
        nx = pytest.importorskip("networkx")
        graph = nx.Graph()
        graph.add_weighted_edges_from(weighted_graph)
        expected_matching = nx.max_weight_matching(graph, maxcardinality=max_cardinality)
        expected = sum(graph[a][b]["weight"] for a, b in expected_matching)
        edges = torch.tensor([(a, b) for a, b, _ in weighted_graph], dtype=torch.int32, device=device)
        weights = torch.tensor([weight for _, _, weight in weighted_graph], device=device)

        pairs = maximum_weight_matching(edges, weights, max_cardinality=max_cardinality)

        selected = pairs.tolist()
        assert pairs.dtype == edges.dtype and pairs.device == edges.device
        assert pairs.unique().numel() == pairs.numel()
        assert all(a < b for a, b in selected)
        assert selected == sorted(selected)
        if max_cardinality:
            assert len(selected) == len(expected_matching)
        assert sum(graph[a][b]["weight"] for a, b in selected) == pytest.approx(expected)

    def test_max_cardinality_with_negative_weights(self, device):
        edges = torch.tensor([(0, 1), (1, 2), (2, 3)], device=device)
        weights = torch.tensor([-1.0, 10.0, -2.0], device=device)

        assert maximum_weight_matching(edges, weights).tolist() == [[1, 2]]
        assert maximum_weight_matching(edges, weights, max_cardinality=True).tolist() == [[0, 1], [2, 3]]

    @pytest.mark.parametrize("max_cardinality", [False, True])
    def test_large_integer_weights(self, device, max_cardinality):
        base = -(2**62) if max_cardinality else 2**62
        edges = torch.tensor([(0, 1), (0, 2), (3, 4), (3, 5), (4, 6), (5, 6)], device=device)
        weights = torch.tensor([base, base + 1, base, base, base + 1, base], device=device)

        pairs = maximum_weight_matching(edges, weights, max_cardinality=max_cardinality)

        assert pairs.tolist() == [[0, 2], [3, 5], [4, 6]]

    def test_single_heavier_edge(self, device):
        base = 2**55
        edges = torch.tensor([(0, 1), (0, 2), (1, 3)], device=device)
        weights = torch.tensor([2 * base + 1, base, base], device=device)

        assert maximum_weight_matching(edges, weights).tolist() == [[0, 1]]

    def test_disconnected_graph_with_sparse_node_ids(self, device):
        edges = torch.tensor([(10**9, 10**9 + 1), (0, 1), (8, 9), (0, 2), (1, 3)], device=device)
        weights = torch.tensor([0.4, 0.9, 0.6, 0.8, 0.8], device=device)

        pairs = maximum_weight_matching(edges, weights)

        assert pairs.tolist() == [[0, 2], [1, 3], [8, 9], [10**9, 10**9 + 1]]

    def test_duplicate_edges_and_ignored_weights(self, device):
        edges = torch.tensor([(0, 1), (1, 0), (1, 2), (5, 5), (6, 7), (8, 9), (10, 11), (12, 13)], device=device)
        weights = torch.tensor([1.0, 3.0, 2.0, 100, torch.nan, torch.inf, -1, 0], device=device)

        pairs = maximum_weight_matching(edges, weights)

        assert pairs.tolist() == [[0, 1]]

    def test_extreme_floating_weights(self, device):
        edges = torch.tensor([(0, 1), (0, 2), (1, 3)], device=device)
        weights = torch.tensor([1e308, 8e307, 8e307], dtype=torch.float64, device=device)

        pairs = maximum_weight_matching(edges, weights)

        assert pairs.tolist() == [[0, 2], [1, 3]]

    @pytest.mark.parametrize("cycle", [False, True], ids=["path", "cycle"])
    def test_equal_weights(self, device, cycle):
        size = 2048
        edges = [(i, i + 1) for i in range(size - 1)]
        if cycle:
            edges.append((0, size - 1))
        weights = torch.ones(len(edges), dtype=torch.float64, device=device)

        pairs = maximum_weight_matching(torch.tensor(edges, device=device), weights)

        assert pairs.shape == (size // 2, 2)
        assert pairs.unique().numel() == size
        assert set(map(tuple, pairs.tolist())) <= set(edges)

    def test_empty_matching(self, device):
        edges = torch.empty((0, 2), dtype=torch.int32, device=device)

        pairs = maximum_weight_matching(edges, torch.empty(0, device=device))

        assert pairs.shape == (0, 2)
        assert pairs.dtype == edges.dtype and pairs.device == edges.device
