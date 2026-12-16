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
#
from __future__ import annotations

import math
from collections import deque
from numbers import Integral

import torch
from torch import Tensor

_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


@torch._dynamo.disable
def maximum_weight_matching(
    edge_index: Tensor,
    edge_weight: Tensor,
    num_nodes: int | None = None,
    *,
    max_cardinality: bool = False,
) -> Tensor:
    """Select disjoint edges of maximum total weight in an undirected graph.

    Args:
        edge_index: Nonnegative integer endpoint IDs of shape ``(E, 2)``.
        edge_weight: Real numeric weight tensor of shape ``(E,)`` on the same
            device as ``edge_index``. Self-loops and non-finite weights are
            ignored. With ``max_cardinality=False``, non-positive weights are
            also ignored. Repeated undirected edges keep their maximum weight.
        num_nodes: Exclusive upper bound on endpoint IDs of non-loop edges.
        max_cardinality: Maximize matching cardinality first, then total weight
            among maximum-cardinality matchings.

    Returns:
        Canonical matched edges of shape ``(M, 2)`` with ``u < v`` sorted
        lexicographically, preserving ``edge_index.dtype`` and ``device``.

    Matching runs on CPU. Integer weights are exact. Floating-point weights
    use double precision and are subject to rounding.
    """
    if not isinstance(edge_index, Tensor) or not isinstance(edge_weight, Tensor):
        raise TypeError("edge_index and edge_weight must be torch tensors.")
    if edge_index.ndim != 2 or edge_index.shape[1] != 2:
        raise ValueError(f"edge_index must have shape (E, 2), but got {edge_index.shape}.")
    if edge_weight.ndim != 1 or edge_weight.shape[0] != edge_index.shape[0]:
        raise ValueError("edge_weight must be a 1D tensor aligned with edge_index.")
    if edge_index.dtype not in _INTEGER_DTYPES:
        raise TypeError("edge_index must contain integer endpoints.")
    if edge_weight.dtype not in _INTEGER_DTYPES and not edge_weight.is_floating_point():
        raise TypeError("edge_weight must contain real numeric values.")
    if edge_weight.device != edge_index.device:
        raise ValueError("edge_index and edge_weight must be on the same device.")
    if not isinstance(max_cardinality, bool):
        raise TypeError("max_cardinality must be a bool.")
    if num_nodes is not None:
        if isinstance(num_nodes, bool) or not isinstance(num_nodes, Integral):
            raise TypeError("num_nodes must be an integer.")
        if num_nodes < 0:
            raise ValueError(f"num_nodes must be non-negative, but got {num_nodes}.")
    if (edge_index < 0).any():
        raise ValueError("edge_index must contain non-negative endpoints.")

    non_loop = edge_index[:, 0] != edge_index[:, 1]
    if (
        num_nodes is not None
        and num_nodes <= torch.iinfo(edge_index.dtype).max
        and (edge_index[non_loop] >= num_nodes).any()
    ):
        raise ValueError(f"edge is out of bounds for num_nodes={num_nodes}.")

    keep = non_loop & torch.isfinite(edge_weight)
    if not max_cardinality:
        keep = keep & (edge_weight > 0)
    edges = edge_index[keep]
    if edges.shape[0] == 0:
        return edge_index.new_empty((0, 2))
    weights = edge_weight[keep].detach()

    unique_edges: dict[tuple[int, int], float] = {}
    for (a, b), weight in zip(edges.cpu().tolist(), weights.cpu().tolist()):
        pair = (a, b) if a < b else (b, a)
        previous = unique_edges.get(pair)
        if previous is None or weight > previous:
            unique_edges[pair] = weight

    adjacency: dict[int, list[int]] = {}
    for u, v in unique_edges:
        adjacency.setdefault(u, []).append(v)
        adjacency.setdefault(v, []).append(u)

    if all(len(neighbors) <= 1 for neighbors in adjacency.values()):
        matched = sorted(unique_edges)
        return torch.tensor(matched, dtype=edge_index.dtype, device=edge_index.device)

    visited: set[int] = set()
    matched_pairs: list[tuple[int, int]] = []
    for start in sorted(adjacency):
        if start in visited:
            continue
        component: list[int] = []
        visited.add(start)
        bfs = deque([start])
        while bfs:
            node = bfs.popleft()
            component.append(node)
            for neighbor in adjacency[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    bfs.append(neighbor)
        component.sort()
        if len(component) == 2:
            matched_pairs.append((component[0], component[1]))
            continue
        local_index = {node: idx for idx, node in enumerate(component)}
        comp_edges: list[tuple[int, int]] = []
        comp_weights: list[float] = []
        for u in component:
            uid = local_index[u]
            for v in sorted(adjacency[u]):
                if u < v:
                    comp_edges.append((uid, local_index[v]))
                    comp_weights.append(unique_edges[(u, v)])
        if len(component) == 3:
            best_idx = max(range(len(comp_weights)), key=comp_weights.__getitem__)
            lu, lv = comp_edges[best_idx]
            matched_pairs.append((component[lu], component[lv]))
            continue
        max_abs = max(map(abs, comp_weights))
        if max_abs > 1e300:
            _, exp = math.frexp(max_abs)
            comp_weights = [math.ldexp(w, -exp) for w in comp_weights]
        if len(comp_edges) == len(component) - 1:
            mate = _solve_tree(len(component), comp_edges, comp_weights, max_cardinality)
        else:
            mate = _BlossomSolver(len(component), comp_edges, comp_weights, max_cardinality).solve()
        for uid, vid in enumerate(mate):
            if vid > uid:
                matched_pairs.append((component[uid], component[vid]))

    if not matched_pairs:
        return edge_index.new_empty((0, 2))
    matched_pairs.sort()
    return torch.tensor(matched_pairs, dtype=edge_index.dtype, device=edge_index.device)


def _solve_tree(
    num_nodes: int,
    edges: list[tuple[int, int]],
    weights: list[float],
    max_cardinality: bool,
) -> list[int]:
    """Solve maximum-weight matching on a tree in O(V) time via local matching gains."""
    adj: list[list[tuple[int, float]]] = [[] for _ in range(num_nodes)]
    for (u, v), weight in zip(edges, weights):
        adj[u].append((v, weight))
        adj[v].append((u, weight))

    parent = [-1] * num_nodes
    parent_weight: list[float] = [0] * num_nodes
    order = [0]
    for u in order:
        p = parent[u]
        for v, weight in adj[u]:
            if v != p:
                parent[v] = u
                parent_weight[v] = weight
                order.append(v)

    choice = [-1] * num_nodes
    if not max_cardinality:
        gain: list[float] = [0] * num_nodes
        for idx in range(num_nodes - 1, 0, -1):
            v = order[idx]
            p = parent[v]
            candidate = parent_weight[v] - gain[v]
            if candidate > gain[p]:
                gain[p] = candidate
                choice[p] = v
    else:
        card_gain = [0] * num_nodes
        weight_gain: list[float] = [0] * num_nodes
        for idx in range(num_nodes - 1, 0, -1):
            v = order[idx]
            p = parent[v]
            cand_card = 1 - card_gain[v]
            cand_weight = parent_weight[v] - weight_gain[v]
            if cand_card > card_gain[p] or (cand_card == card_gain[p] and cand_weight > weight_gain[p]):
                card_gain[p] = cand_card
                weight_gain[p] = cand_weight
                choice[p] = v

    mate = [-1] * num_nodes
    for u in order:
        child = choice[u]
        if child >= 0 and mate[u] < 0:
            mate[u] = child
            mate[child] = u
    return mate


class _BlossomSolver:
    """Weighted Edmonds' blossom solver in O(V^3) time with doubled duals."""

    def __init__(
        self,
        num_nodes: int,
        edges: list[tuple[int, int]],
        weights: list[float],
        max_cardinality: bool,
    ) -> None:
        self.n = num_nodes
        self.capacity = 2 * num_nodes
        self.edges = edges
        self.max_cardinality = max_cardinality
        self.weights = weights
        initial_dual = max(weights)
        cap = self.capacity
        self.mate = [-1] * num_nodes
        self.label = [0] * cap
        self.label_edge_0 = [-1] * cap
        self.label_edge_1 = [-1] * cap
        self.in_blossom = list(range(num_nodes))
        self.parent = [-1] * cap
        self.base = list(range(cap))
        self.active = [i < num_nodes for i in range(cap)]
        self.children: list[list[int]] = [[] for _ in range(cap)]
        self.cycle_edges: list[list[tuple[int, int]]] = [[] for _ in range(cap)]
        self.dual = [initial_dual if i < num_nodes else 0 for i in range(cap)]
        self.allowed = [False] * len(edges)
        self.queue: deque[int] = deque()
        self.best_edge = [-1] * cap
        self.blossom_best_edges: list[list[int]] = [[] for _ in range(cap)]
        adj: list[list[tuple[int, int]]] = [[] for _ in range(num_nodes)]
        for eid, (u, v) in enumerate(edges):
            adj[u].append((v, eid))
            adj[v].append((u, eid))
            if weights[eid] == initial_dual and self.mate[u] < 0 and self.mate[v] < 0:
                self.mate[u], self.mate[v] = v, u
        self.adj = adj

    def slack(self, eid: int) -> float:
        u, v = self.edges[eid]
        return self.dual[u] + self.dual[v] - 2 * self.weights[eid]

    def leaves(self, blossom: int) -> list[int]:
        if blossom < self.n:
            return [blossom]
        out: list[int] = []
        stack = [blossom]
        children = self.children
        n = self.n
        while stack:
            current = stack.pop()
            for child in children[current]:
                if child < n:
                    out.append(child)
                else:
                    stack.append(child)
        return out

    def allow_edge(self, source: int, target: int) -> None:
        for neighbor, eid in self.adj[source]:
            if neighbor == target:
                self.allowed[eid] = True
                break

    def assign_label(self, node: int, value: int, through: int = -1) -> None:
        while True:
            blossom = self.in_blossom[node]
            self.label[node] = self.label[blossom] = value
            self.label_edge_0[node] = self.label_edge_0[blossom] = through
            self.label_edge_1[node] = self.label_edge_1[blossom] = node if through >= 0 else -1
            self.best_edge[node] = self.best_edge[blossom] = -1
            if value == 1:
                self.queue.extend(self.leaves(blossom))
                break
            root = self.base[blossom]
            node, value, through = self.mate[root], 1, root

    def scan_blossom(self, v: int, w: int) -> int:
        trace: list[int] = []
        base = -1
        while v >= 0 or w >= 0:
            if v >= 0:
                blossom = self.in_blossom[v]
                if self.label[blossom] & 4:
                    base = self.base[blossom]
                    break
                trace.append(blossom)
                self.label[blossom] = 5
                through = self.label_edge_0[blossom]
                v = -1 if through < 0 else self.label_edge_0[self.in_blossom[through]]
            if w >= 0:
                v, w = w, v
        for blossom in trace:
            self.label[blossom] = 1
        return base

    def add_blossom(self, base: int, v: int, w: int) -> None:
        base_blossom = self.in_blossom[base]
        v_blossom, w_blossom = self.in_blossom[v], self.in_blossom[w]
        blossom = self.active.index(False, self.n)
        self.active[blossom] = True
        self.base[blossom] = base
        self.parent[blossom] = -1
        self.parent[base_blossom] = blossom
        children: list[int] = []
        cycle_edges: list[tuple[int, int]] = [(v, w)]
        while v_blossom != base_blossom:
            self.parent[v_blossom] = blossom
            children.append(v_blossom)
            cycle_edges.append((self.label_edge_0[v_blossom], self.label_edge_1[v_blossom]))
            v = self.label_edge_0[v_blossom]
            v_blossom = self.in_blossom[v]
        children.append(base_blossom)
        children.reverse()
        cycle_edges.reverse()
        while w_blossom != base_blossom:
            self.parent[w_blossom] = blossom
            children.append(w_blossom)
            cycle_edges.append((self.label_edge_1[w_blossom], self.label_edge_0[w_blossom]))
            w = self.label_edge_0[w_blossom]
            w_blossom = self.in_blossom[w]
        self.children[blossom] = children
        self.cycle_edges[blossom] = cycle_edges
        self.label[blossom] = 1
        self.label_edge_0[blossom] = self.label_edge_0[base_blossom]
        self.label_edge_1[blossom] = self.label_edge_1[base_blossom]
        self.dual[blossom] = 0
        for leaf in self.leaves(blossom):
            if self.label[self.in_blossom[leaf]] == 2:
                self.queue.append(leaf)
            self.in_blossom[leaf] = blossom

        best_to: dict[int, int] = {}
        for child in children:
            if self.blossom_best_edges[child]:
                edge_lists = [self.blossom_best_edges[child]]
            else:
                edge_lists = [[eid for _, eid in self.adj[leaf]] for leaf in self.leaves(child)]
            for candidates in edge_lists:
                for eid in candidates:
                    eu, ev = self.edges[eid]
                    other = self.in_blossom[ev] if self.in_blossom[eu] == blossom else self.in_blossom[eu]
                    if other == blossom or self.label[other] != 1:
                        continue
                    previous = best_to.get(other, -1)
                    if previous == -1 or self.slack(eid) < self.slack(previous):
                        best_to[other] = eid
            self.blossom_best_edges[child] = []
            self.best_edge[child] = -1
        merged_best = list(best_to.values())
        self.blossom_best_edges[blossom] = merged_best
        best = -1
        best_slack = math.inf
        for eid in merged_best:
            current_slack = self.slack(eid)
            if current_slack < best_slack:
                best_slack = current_slack
                best = eid
        self.best_edge[blossom] = best

    def expand_blossom(self, blossom: int, end_stage: bool) -> None:
        def recurse(current: int, end: bool):
            children = self.children[current]
            count = len(children)
            for child in children:
                self.parent[child] = -1
                if child >= self.n:
                    if end and self.dual[child] == 0.0:
                        yield child
                    else:
                        for leaf in self.leaves(child):
                            self.in_blossom[leaf] = child
                else:
                    self.in_blossom[child] = child
            if not end and self.label[current] == 2:
                entry_child = self.in_blossom[self.label_edge_1[current]]
                idx = children.index(entry_child)
                step = 1 if idx & 1 else -1
                if idx & 1:
                    idx -= count
                v, w = self.label_edge_0[current], self.label_edge_1[current]
                cycle_edges = self.cycle_edges[current]
                while idx != 0:
                    e0, e1 = cycle_edges[idx % count if step == 1 else (idx - 1) % count]
                    p, q = (e0, e1) if step == 1 else (e1, e0)
                    self.label[w] = self.label[q] = 0
                    self.assign_label(w, 2, v)
                    self.allow_edge(p, q)
                    idx += step
                    e0, e1 = cycle_edges[idx % count if step == 1 else (idx - 1) % count]
                    v, w = (e0, e1) if step == 1 else (e1, e0)
                    self.allow_edge(v, w)
                    idx += step
                child = children[idx % count]
                self.label[w] = self.label[child] = 2
                self.label_edge_0[w] = self.label_edge_0[child] = v
                self.label_edge_1[w] = self.label_edge_1[child] = w
                self.best_edge[w] = self.best_edge[child] = -1
                idx += step
                while children[idx % count] != entry_child:
                    child = children[idx % count]
                    if self.label[child] != 1:
                        for x in self.leaves(child):
                            if self.label[x] != 0:
                                self.label[x] = self.label[self.mate[self.base[child]]] = 0
                                self.assign_label(x, 2, self.label_edge_0[x])
                                break
                    idx += step
            self.active[current] = False
            self.label[current] = 0
            self.label_edge_0[current] = self.label_edge_1[current] = -1
            self.parent[current] = -1
            self.base[current] = -1
            self.dual[current] = 0
            self.best_edge[current] = -1
            self.blossom_best_edges[current] = []
            self.children[current] = []
            self.cycle_edges[current] = []

        stack = [recurse(blossom, end_stage)]
        while stack:
            for child in stack[-1]:
                stack.append(recurse(child, end_stage))
                break
            else:
                stack.pop()

    def augment_blossom(self, blossom: int, node: int) -> None:
        def recurse(current: int, x: int):
            child = x
            while self.parent[child] != current:
                child = self.parent[child]
            if child >= self.n:
                yield child, x
            children = self.children[current]
            cycle_edges = self.cycle_edges[current]
            count = len(children)
            start = children.index(child)
            idx, step = start, 1 if start & 1 else -1
            if start & 1:
                idx -= count
            while idx != 0:
                idx += step
                child = children[idx % count]
                e0, e1 = cycle_edges[idx % count if step == 1 else (idx - 1) % count]
                w, y = (e0, e1) if step == 1 else (e1, e0)
                if child >= self.n:
                    yield child, w
                idx += step
                child = children[idx % count]
                if child >= self.n:
                    yield child, y
                self.mate[w] = y
                self.mate[y] = w
            if start:
                self.children[current] = children[start:] + children[:start]
                self.cycle_edges[current] = cycle_edges[start:] + cycle_edges[:start]
            self.base[current] = self.base[self.children[current][0]]

        stack = [recurse(blossom, node)]
        while stack:
            for child, x in stack[-1]:
                stack.append(recurse(child, x))
                break
            else:
                stack.pop()

    def augment_matching(self, v: int, w: int) -> None:
        for node, target in ((v, w), (w, v)):
            while True:
                blossom = self.in_blossom[node]
                if blossom >= self.n:
                    self.augment_blossom(blossom, node)
                self.mate[node] = target
                matched = self.label_edge_0[blossom]
                if matched < 0:
                    break
                other = self.in_blossom[matched]
                node, target = self.label_edge_0[other], self.label_edge_1[other]
                if other >= self.n:
                    self.augment_blossom(other, target)
                self.mate[target] = node

    def solve(self) -> list[int]:
        n, cap = self.n, self.capacity
        for _ in range(n):
            for i in range(cap):
                self.label[i] = 0
                self.label_edge_0[i] = self.label_edge_1[i] = -1
                self.best_edge[i] = -1
                if i >= n:
                    self.blossom_best_edges[i] = []
            for i in range(len(self.allowed)):
                self.allowed[i] = False
            self.queue.clear()
            for v in range(n):
                if self.mate[v] < 0 and self.label[self.in_blossom[v]] == 0:
                    self.assign_label(v, 1)
            augmented = False
            while True:
                while self.queue and not augmented:
                    v = self.queue.pop()
                    vb = self.in_blossom[v]
                    if self.label[vb] != 1:
                        continue
                    for w, eid in self.adj[v]:
                        wb = self.in_blossom[w]
                        if vb == wb:
                            continue
                        kslack = self.dual[v] + self.dual[w] - 2 * self.weights[eid]
                        if not self.allowed[eid] and kslack <= 0.0:
                            self.allowed[eid] = True
                        if self.allowed[eid]:
                            label_wb = self.label[wb]
                            if label_wb == 0:
                                self.assign_label(w, 2, v)
                            elif label_wb == 1:
                                base = self.scan_blossom(v, w)
                                if base >= 0:
                                    self.add_blossom(base, v, w)
                                    vb = self.in_blossom[v]
                                else:
                                    self.augment_matching(v, w)
                                    augmented = True
                                    break
                            elif self.label[w] == 0:
                                self.label[w] = 2
                                self.label_edge_0[w] = v
                                self.label_edge_1[w] = w
                        else:
                            label_wb = self.label[wb]
                            if label_wb == 1:
                                current_best = self.best_edge[vb]
                                if current_best == -1 or kslack < self.slack(current_best):
                                    self.best_edge[vb] = eid
                            elif self.label[w] == 0:
                                current_best = self.best_edge[w]
                                if current_best == -1 or kslack < self.slack(current_best):
                                    self.best_edge[w] = eid
                if augmented:
                    break

                kind = -1
                delta = math.inf
                index = -1
                if not self.max_cardinality:
                    kind = 1
                    delta = min(self.dual[:n])
                for w in range(n):
                    if self.label[self.in_blossom[w]] == 0 and self.best_edge[w] != -1:
                        d = self.slack(self.best_edge[w])
                        if kind == -1 or d < delta:
                            delta = d
                            kind = 2
                            index = self.best_edge[w]
                for b in range(cap):
                    if self.active[b] and self.parent[b] < 0 and self.label[b] == 1 and self.best_edge[b] != -1:
                        # Doubled integer duals give even slack between two outer blossoms.
                        slack = self.slack(self.best_edge[b])
                        d = slack // 2 if isinstance(slack, int) else slack * 0.5
                        if kind == -1 or d < delta:
                            delta = d
                            kind = 3
                            index = self.best_edge[b]
                for b in range(n, cap):
                    if self.active[b] and self.parent[b] < 0 and self.label[b] == 2:
                        d = self.dual[b]
                        if kind == -1 or d < delta:
                            delta = d
                            kind = 4
                            index = b
                if kind == -1:
                    break

                for v in range(n):
                    lv = self.label[self.in_blossom[v]]
                    if lv == 1:
                        self.dual[v] -= delta
                    elif lv == 2:
                        self.dual[v] += delta
                for b in range(n, cap):
                    if self.active[b] and self.parent[b] < 0:
                        lb = self.label[b]
                        if lb == 1:
                            self.dual[b] += delta
                        elif lb == 2:
                            self.dual[b] -= delta
                if kind == 1:
                    break
                if kind == 2:
                    self.allowed[index] = True
                    eu, ev = self.edges[index]
                    self.queue.append(eu if self.label[self.in_blossom[eu]] == 1 else ev)
                elif kind == 3:
                    self.allowed[index] = True
                    eu, _ = self.edges[index]
                    self.queue.append(eu)
                elif kind == 4:
                    self.dual[index] = 0
                    self.expand_blossom(index, False)
            if not augmented:
                break
            for b in range(n, cap):
                if self.active[b] and self.parent[b] < 0 and self.label[b] == 1 and self.dual[b] == 0.0:
                    self.expand_blossom(b, True)
        return self.mate
