# MultiMolecule
# Copyright (C) 2024-Present MultiMolecule

import pytest
import torch
from scipy.optimize import linear_sum_assignment as scipy_assignment

from multimolecule.graph import linear_sum_assignment


@pytest.fixture(params=[(3, 5), (5, 3), (4, 4), (64, 70)], ids=["wide", "tall", "square", "medium"])
def costs(request, device):
    rows, columns = request.param
    generator = torch.Generator().manual_seed(1937)
    storage = torch.randn((2, 2, rows, 2 * columns), generator=generator, dtype=torch.float64)
    if rows == columns:
        storage = storage[0, 0]
    return storage.to(device)[..., ::2].requires_grad_()


class TestLinearSumAssignment:
    @pytest.mark.parametrize("maximize", [False, True])
    def test_batched_objective_matches_scipy(self, costs, maximize):
        before = costs.detach().clone()

        row_indices, col_indices = linear_sum_assignment(costs, maximize=maximize)

        rows, columns = costs.shape[-2:]
        size = min(rows, columns)
        expected_shape = (*costs.shape[:-2], size)
        assert row_indices.shape == col_indices.shape == expected_shape
        assert row_indices.dtype == col_indices.dtype == torch.long
        assert row_indices.device == col_indices.device == costs.device
        for matrix, row, column in zip(
            before.reshape(-1, rows, columns),
            row_indices.reshape(-1, size),
            col_indices.reshape(-1, size),
        ):
            assert torch.equal(row, row.sort().values)
            assert row.unique().numel() == column.unique().numel() == size
            assert ((0 <= row) & (row < rows)).all()
            assert ((0 <= column) & (column < columns)).all()
            expected_row, expected_column = scipy_assignment(matrix.cpu().numpy(), maximize=maximize)
            expected = matrix[expected_row, expected_column].sum().item()
            assert matrix[row, column].sum().item() == pytest.approx(expected, abs=1e-12)
        assert torch.equal(costs, before)
        assert costs.grad is None and not row_indices.requires_grad and not col_indices.requires_grad

    @pytest.mark.parametrize("maximize", [False, True])
    def test_forbidden_edges_still_allow_complete_assignment(self, device, maximize):
        costs = torch.full((8, 10), torch.inf, dtype=torch.float64, device=device)
        costs[0, :8] = torch.arange(8, device=device)
        for row in range(1, 8):
            costs[row, row - 1] = -row
        if maximize:
            costs = -costs

        rows, cols = linear_sum_assignment(costs, maximize=maximize)

        assert rows.shape == cols.shape == (8,)
        assert rows.unique().numel() == cols.unique().numel() == 8
        assert costs[rows, cols].sum().item() == (21 if maximize else -21)

    def test_wide_dynamic_range_with_forbidden_edges(self, device):
        costs = torch.tensor([[0.0, torch.inf, torch.inf], [-1e16, 1.0, 0.0]], dtype=torch.float64, device=device)

        rows, cols = linear_sum_assignment(costs)

        assert rows.tolist() == [0, 1]
        assert cols.tolist() == [0, 2]
        assert costs[rows, cols].sum().item() == 0.0

    @pytest.mark.parametrize("maximize", [False, True])
    def test_infeasible_batch_raises(self, device, maximize):
        infeasible = torch.tensor(
            [[0, torch.inf, torch.inf], [0, torch.inf, torch.inf], [torch.inf, 0, 0]], device=device
        )
        costs = torch.stack((torch.zeros_like(infeasible), infeasible))
        with pytest.raises(ValueError):
            linear_sum_assignment(-costs if maximize else costs, maximize=maximize)

    def test_integer_inputs(self, device):
        costs = torch.tensor([[4, 1, 3], [2, 0, 5], [3, 2, 2]], dtype=torch.int64, device=device)

        rows, cols = linear_sum_assignment(costs)

        assert rows.tolist() == [0, 1, 2]
        assert cols.tolist() == [1, 0, 2]
        assert costs[rows, cols].sum().item() == 5

    @pytest.mark.parametrize("maximize", [False, True])
    @pytest.mark.parametrize("transpose", [False, True])
    def test_large_integer_offsets(self, device, maximize, transpose):
        base = 2**55
        costs = torch.tensor([[base + 1, base, base + 2], [base, base + 1, base + 2]], device=device)
        if transpose:
            costs = costs.T
        if maximize:
            costs = -costs

        rows, cols = linear_sum_assignment(costs, maximize=maximize)

        assert costs[rows, cols].sum().item() == (-2 * base if maximize else 2 * base)

    @pytest.mark.parametrize("maximize", [False, True])
    def test_integer_extremes(self, device, maximize):
        limits = torch.iinfo(torch.int64)
        costs = torch.tensor([[limits.min, 0, limits.max], [0, 0, 0]], device=device)

        rows, cols = linear_sum_assignment(costs, maximize=maximize)

        assert costs[rows, cols].tolist() == [limits.max if maximize else limits.min, 0]

    def test_ties_return_valid_optimum(self, device):
        costs = torch.full((3, 5), -3.0, device=device)

        rows, cols = linear_sum_assignment(costs)

        assert rows.shape == cols.shape == (3,)
        assert rows.unique().numel() == cols.unique().numel() == 3
        assert costs[rows, cols].sum().item() == -9

    @pytest.mark.parametrize("shape", [(2, 0, 3), (0, 3, 4)])
    def test_empty_dimensions(self, device, shape):
        rows, cols = linear_sum_assignment(torch.empty(shape, device=device))

        expected_shape = (*shape[:-2], min(shape[-2:]))
        assert rows.shape == cols.shape == expected_shape
        assert rows.dtype == cols.dtype == torch.long
        assert rows.device == cols.device == device

    @pytest.mark.parametrize("maximize,value", [(False, torch.nan), (False, -torch.inf), (True, torch.inf)])
    def test_invalid_cost_values_raise(self, maximize, value):
        with pytest.raises(ValueError):
            linear_sum_assignment(torch.tensor([[0.0, value], [1.0, 2.0]]), maximize=maximize)

    def test_fullgraph_compile(self, device):
        def matched_loss(x: torch.Tensor) -> torch.Tensor:
            rows, cols = linear_sum_assignment(x)
            return x[rows, cols].sum()

        compiled = torch.compile(matched_loss, backend="aot_eager", fullgraph=True)
        x = torch.tensor([[3.0, 1.0], [2.0, 4.0]], device=device, requires_grad=True)
        loss = compiled(x)
        loss.backward()
        assert loss.item() == pytest.approx(3.0)
        assert x.grad is not None
        assert x.grad.tolist() == [[0.0, 1.0], [1.0, 0.0]]
