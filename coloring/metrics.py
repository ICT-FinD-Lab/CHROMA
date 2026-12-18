"""Sparse O(N+E) partition metrics; no N-by-N tensors are constructed."""

from __future__ import annotations

from typing import Any

import torch


def remap_groups(group: torch.Tensor) -> torch.Tensor:
    group = group.detach().cpu().long().flatten()
    if group.numel() == 0:
        return group
    _, inverse = torch.unique(group, sorted=True, return_inverse=True)
    return inverse.long()


def simple_undirected_edges(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    edge_index = edge_index.detach().cpu().long()
    if edge_index.ndim != 2:
        raise ValueError("edge_index must be rank two")
    edges = edge_index.t() if edge_index.shape[0] == 2 else edge_index
    if edges.shape[1] != 2:
        raise ValueError("edge_index must have shape [2,E] or [E,2]")
    if len(edges) == 0:
        return torch.empty((0, 2), dtype=torch.long)
    if int(edges.min()) < 0 or int(edges.max()) >= num_nodes:
        raise ValueError("edge endpoint outside [0,num_nodes)")
    edges = edges[edges[:, 0] != edges[:, 1]]
    if not len(edges):
        return torch.empty((0, 2), dtype=torch.long)
    # Sorted integer keys give the same lexicographic order as unique rows.
    u, v = edges.unbind(dim=1)
    if int(num_nodes) ** 2 > torch.iinfo(torch.long).max:  # avoid overflowing an int64 pair key
        return torch.unique(torch.sort(edges, dim=1).values, dim=0)
    keys = torch.unique(torch.minimum(u, v) * num_nodes + torch.maximum(u, v), sorted=True)
    return torch.stack((keys // num_nodes, keys % num_nodes), dim=1)


def assert_proper_coloring(edge_index: torch.Tensor, num_nodes: int, group: torch.Tensor) -> None:
    group = remap_groups(group)
    if len(group) != num_nodes:
        raise ValueError("group length must equal num_nodes")
    edges = simple_undirected_edges(edge_index, num_nodes)
    conflicts = group[edges[:, 0]] == group[edges[:, 1]] if len(edges) else torch.zeros(0, dtype=torch.bool)
    if bool(conflicts.any()):
        raise AssertionError(f"Hard coloring has {int(conflicts.sum())} conflicting edges")


class CachedPartitionEvaluator:
    """Reuse the undirected edge list and degree weights across candidate partitions."""

    def __init__(self, edge_index: torch.Tensor, num_nodes: int) -> None:
        self.num_nodes = int(num_nodes)
        self.edges = simple_undirected_edges(edge_index, num_nodes)
        self.num_edges = int(len(self.edges))
        self.total_pairs = self.num_nodes * (self.num_nodes - 1) // 2
        self.total_nonedges = self.total_pairs - self.num_edges
        self.degree = torch.zeros(self.num_nodes, dtype=torch.float64)
        self.ones = torch.ones(self.num_edges, dtype=torch.float64)
        if self.num_edges:
            self.degree.scatter_add_(0, self.edges[:, 0], self.ones)
            self.degree.scatter_add_(0, self.edges[:, 1], self.ones)
            self.local_edge_weights = (
                1.0 / self.degree[self.edges[:, 0]].clamp_min(1.0)
                + 1.0 / self.degree[self.edges[:, 1]].clamp_min(1.0)
            )
        else:
            self.local_edge_weights = torch.zeros(0, dtype=torch.float64)
        self.active = self.degree > 0

    def evaluate(self, group: torch.Tensor) -> dict[str, Any]:
        group = group.detach().cpu().long().flatten()
        if len(group) != self.num_nodes:
            raise ValueError("group length must equal num_nodes")
        if self.num_nodes and (int(group.min()) < 0 or int(group.max()) >= self.num_nodes):
            raise ValueError("group IDs must lie in [0, num_nodes)")
        num_colors = int(group.max()) + 1 if self.num_nodes else 0
        sizes = torch.bincount(group, minlength=num_colors).double()
        if len(sizes) and bool((sizes == 0).any()):
            raise ValueError("group labels must be dense")
        same_pairs = int(((sizes * (sizes - 1)) / 2).sum())
        same_edges = (
            group[self.edges[:, 0]] == group[self.edges[:, 1]]
            if self.num_edges
            else torch.zeros(0, dtype=torch.bool)
        )
        edge_conflicts = int(same_edges.sum())
        same_nonedges = same_pairs - edge_conflicts
        if same_nonedges < 0:
            raise RuntimeError("same-color nonedge count became negative")

        local_conflicts = torch.zeros(self.num_nodes, dtype=torch.float64)
        if self.num_edges:
            conflict_values = same_edges.double()
            local_conflicts.scatter_add_(0, self.edges[:, 0], conflict_values)
            local_conflicts.scatter_add_(0, self.edges[:, 1], conflict_values)
        local = (
            local_conflicts[self.active] / self.degree[self.active]
            if bool(self.active.any())
            else torch.zeros(0)
        )
        mean_size = float(sizes.mean()) if len(sizes) else 0.0
        std_size = float(sizes.std(unbiased=False)) if len(sizes) else 0.0
        return {
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "num_colors": num_colors,
            "min_group_size": int(sizes.min()) if len(sizes) else 0,
            "max_group_size": int(sizes.max()) if len(sizes) else 0,
            "mean_group_size": mean_size,
            "group_size_std": std_size,
            "group_cv": std_size / mean_size if mean_size else 0.0,
            "same_color_pairs": same_pairs,
            "same_pair_ratio": same_pairs / self.total_pairs if self.total_pairs else 0.0,
            "same_color_edges": edge_conflicts,
            "edge_conflict_ratio": edge_conflicts / self.num_edges if self.num_edges else 0.0,
            "same_color_nonedges": same_nonedges,
            "nonedge_share_ratio": (
                same_nonedges / self.total_nonedges if self.total_nonedges else 0.0
            ),
            "max_group_ratio": (
                float(sizes.max()) / self.num_nodes
                if self.num_nodes and len(sizes)
                else 0.0
            ),
            "local_conflict_mean": float(local.mean()) if len(local) else 0.0,
            "local_conflict_p95": float(torch.quantile(local, 0.95)) if len(local) else 0.0,
            "local_conflict_max": float(local.max()) if len(local) else 0.0,
            "proper_coloring": edge_conflicts == 0,
        }

    def pair_matrices(
        self, group: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        group = group.detach().cpu().long().flatten()
        colors = int(group.max()) + 1 if self.num_nodes else 0
        sizes = torch.bincount(group, minlength=colors).double()
        counts = torch.zeros(colors * colors, dtype=torch.float64)
        local = torch.zeros(colors * colors, dtype=torch.float64)
        if self.num_edges:
            left = group[self.edges[:, 0]]
            right = group[self.edges[:, 1]]
            lo = torch.minimum(left, right)
            hi = torch.maximum(left, right)
            flat = lo * colors + hi
            counts.scatter_add_(0, flat, self.ones)
            local.scatter_add_(0, flat, self.local_edge_weights)
        return sizes, counts.view(colors, colors), local.view(colors, colors)


def evaluate_partition(
    edge_index: torch.Tensor,
    num_nodes: int,
    group: torch.Tensor,
) -> dict[str, Any]:
    """Evaluate one partition, accepting arbitrary integer group labels."""
    return CachedPartitionEvaluator(edge_index, num_nodes).evaluate(remap_groups(group))
