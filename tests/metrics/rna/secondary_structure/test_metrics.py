# MultiMolecule
# Copyright (C) 2024-Present  MultiMolecule
#
# This file is part of MultiMolecule.
#
# MultiMolecule is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.
#
# MultiMolecule is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# For additional terms and clarifications, please refer to our License FAQ at:
# <https://multimolecule.danling.org/about/license-faq>.

from __future__ import annotations

import pytest
import torch
from danling import NestedTensor

from multimolecule.metrics.rna.secondary_structure import (
    RnaSecondaryStructureContext,
    RnaSecondaryStructureMetrics,
    binary_f1,
)
from multimolecule.utils.rna.secondary_structure import pairs_to_contact_map


def _contact_map(pairs: list[tuple[int, int]], length: int) -> torch.Tensor:
    pair_tensor = torch.tensor(pairs, dtype=torch.long)
    return pairs_to_contact_map(pair_tensor, length=length)


@pytest.mark.parametrize(
    "sequence,pred_pairs,target_pairs,precision,recall,f1,exact,error",
    [
        pytest.param("AUAU", [(0, 3), (1, 2)], [(0, 3), (1, 2)], 1, 1, 1, 1, 0, id="perfect"),
        pytest.param("AUAU", [(0, 3)], [(0, 3), (1, 2)], 1, 0.5, 2 / 3, 0, 0.5, id="missing-pair"),
        pytest.param("AUAUAU", [(0, 5), (1, 4)], [(0, 5)], 0.5, 1, 2 / 3, 0, 0.5, id="extra-pair"),
        pytest.param("AUAUAU", [(0, 5)], [(1, 4)], 0, 0, 0, 0, 1, id="disjoint-pairs"),
        pytest.param("AUAU", [], [(0, 3)], 0, 0, 0, 0, 1, id="empty-prediction"),
        pytest.param("AUAU", [], [], *([float("nan")] * 5), id="empty-both"),
    ],
)
def test_pair_scores(sequence, pred_pairs, target_pairs, precision, recall, f1, exact, error) -> None:
    meter = RnaSecondaryStructureMetrics()
    length = len(sequence)
    meter.update(_contact_map(pred_pairs, length), _contact_map(target_pairs, length), sequences=sequence)
    for prefix in ("binary", "paired_nucleotides"):
        assert meter[f"{prefix}_precision"].avg == pytest.approx(precision, nan_ok=True)
        assert meter[f"{prefix}_recall"].avg == pytest.approx(recall, nan_ok=True)
        assert meter[f"{prefix}_f1"].avg == pytest.approx(f1, nan_ok=True)
    assert meter["pair_exact_match"].avg == pytest.approx(exact, nan_ok=True)
    assert meter["pair_error_rate"].avg == pytest.approx(error, nan_ok=True)


@pytest.mark.parametrize("score", ["precision", "recall", "f1"])
def test_structure_average(score) -> None:
    stem = _contact_map([(0, 5), (1, 4)], length=6)
    empty = torch.zeros_like(stem)
    meter = RnaSecondaryStructureMetrics()
    meter.update([stem, stem, empty], [stem, empty, empty], sequences=["AAAUUU"] * 3)
    for name in ("binary", "stem", "stem_pairs", "hairpin_loops", "hairpin_segments"):
        assert meter[f"{name}_{score}"].avg == 0.5


def test_metrics_require_sequences() -> None:
    contact = _contact_map([(0, 3)], length=4)
    metrics = RnaSecondaryStructureMetrics()
    with pytest.raises(ValueError):
        metrics.update(contact, contact)


def test_invalid_batch_preserves_metrics() -> None:
    target = _contact_map([(0, 3)], length=4)
    meter = RnaSecondaryStructureMetrics()
    meter.update(torch.zeros_like(target), target, sequences="AUAU")
    with pytest.raises(ValueError):
        meter.update([target, target], [target, target], sequences=["AUAU", "A"])
    assert meter["binary_f1"].avg == 0.0
    assert meter["pair_exact_match"].avg == 0.0


@pytest.mark.parametrize(
    "triangular", [None, "prediction", "target"], ids=["probabilities", "lower-pred", "lower-target"]
)
def test_contact_map_formats(triangular: str | None) -> None:
    base = _contact_map([(0, 5)], length=6)
    pred = base.tril() if triangular == "prediction" else base * 0.95
    target = base.tril() if triangular == "target" else base * 0.9
    context = RnaSecondaryStructureContext(pred, target, "AAAAAA")
    meter = RnaSecondaryStructureMetrics()
    meter.update(pred, target, sequences="AAAAAA")
    assert binary_f1(context).item() == 1.0
    for name in ("binary_f1", "binary_auroc", "binary_auprc", "pair_exact_match"):
        assert meter[name].avg == 1.0


def test_double_precision_ranking() -> None:
    target = _contact_map([(0, 3)], length=4)
    scores = target.double() * 0.8000000001
    scores[1, 2] = scores[2, 1] = 0.8
    meter = RnaSecondaryStructureMetrics()
    meter.update(scores, target, sequences="AAAA")
    assert meter["binary_auroc"].avg == 1
    assert meter["binary_auprc"].avg == 1


def test_prediction_threshold() -> None:
    contact = _contact_map([(0, 3)], length=4)
    metrics = RnaSecondaryStructureMetrics()
    metrics.update(contact * 0.8, contact * 0.9, sequences="AAAA", threshold=0.95)

    assert metrics["binary_precision"].avg == pytest.approx(0.0)
    assert metrics["binary_recall"].avg == pytest.approx(0.0)
    assert metrics["binary_f1"].avg == pytest.approx(0.0)


@pytest.mark.parametrize("channel", [False, True])
def test_dense_batch_average(channel: bool) -> None:
    targets = torch.stack([_contact_map([(0, 3)], 4), _contact_map([(0, 3), (1, 2)], 4)])
    if channel:
        targets = targets.unsqueeze(-1)
    preds = targets.clone()
    preds[1] = 0
    meter = RnaSecondaryStructureMetrics()
    meter.update(preds, targets, sequences=["AUAU", "AUAU"])
    assert meter["binary_f1"].avg == 0.5
    assert meter["pair_exact_match"].avg == 0.5


@pytest.mark.parametrize("nested", [False, True])
def test_ragged_batch_average(nested: bool) -> None:
    short = _contact_map([(0, 3)], 4)
    long = _contact_map([(0, 5), (1, 4)], 6)
    targets = [_contact_map([], 1), short, long]
    preds = [target.unsqueeze(-1) for target in targets]
    preds[-1] = torch.zeros_like(preds[-1])
    if nested:
        preds, targets = NestedTensor(preds), NestedTensor(targets)
    else:
        preds[-1] = preds[-1].tolist()
    meter = RnaSecondaryStructureMetrics()
    meter.update(preds, targets, sequences=["A", "AUAU", "AUAUAU"])
    assert meter["binary_f1"].avg == 0.5
    assert meter["pair_exact_match"].avg == 0.5


@pytest.mark.parametrize(
    "preds,sequences",
    [
        (torch.zeros(4), "ACGU"),
        (torch.zeros(4, 4), ["ACGU", "UGCA"]),
        (torch.zeros(2, 4, 4), ["ACGU", "UGCA"]),
    ],
)
def test_invalid_batch_inputs(preds, sequences) -> None:
    meter = RnaSecondaryStructureMetrics()
    with pytest.raises(ValueError):
        meter.update(preds, torch.zeros(4, 4), sequences=sequences)


def test_logit_scores() -> None:
    target = _contact_map([(0, 3)], length=4)
    pred = torch.where(target, -1.0, -10.0)
    meter = RnaSecondaryStructureMetrics(threshold=0.1)
    with pytest.warns(UserWarning):
        meter.update(pred, target, sequences="AAAA")
    for name in ("binary_precision", "binary_recall", "binary_auroc", "binary_auprc"):
        assert meter[name].avg == 1.0


def test_logit_precision() -> None:
    target = _contact_map([(0, 7), (1, 6)], length=8)
    logits = torch.where(target, -0.0001, -10.0).bfloat16()
    meter = RnaSecondaryStructureMetrics(threshold=0.5)
    with pytest.warns(UserWarning):
        meter.update(logits, target, sequences="ACGUACGU")
    assert meter["pair_exact_match"].avg == 1
