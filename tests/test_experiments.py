"""Offline checks for the partition study and validation-oriented evaluations."""
from argparse import Namespace
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import networkx as nx
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coloring.merging import generate_soft_path
from coloring.metrics import simple_undirected_edges
from diagnostics.adaptive import correlation, evaluate, oriented_auc
from fast_independent import cached_independent_strategy
from main import make_plan
from prepare_groups import permutation_study, construct, recolor
from run_protocol import protocol_digest
from scripts.summarize_adaptive import DEV, EXPECTED, summarize


def plan(method='CHROMP', alpha=None, adaptive=False):
    return make_plan(Namespace(
        dataset='cora', backbone='gcn', method=method, sigma=1., seed=0, device='cpu',
        data_dir=ROOT / 'data', groups=ROOT / 'assets/groups', output=ROOT / 'runs',
        smoke=False, alpha=alpha, adaptive=adaptive,
    ))


class PartitionChecks(unittest.TestCase):
    def test_cache_preserves_color_ties(self):
        for graph in (nx.empty_graph(8), nx.cycle_graph(10), nx.gnp_random_graph(25, .25, seed=1)):
            expected = nx.coloring.greedy_color(graph, strategy='independent_set')
            self.assertEqual(nx.coloring.greedy_color(graph, strategy=cached_independent_strategy), expected)

    def test_permutation_report(self):
        nodes = torch.arange(12)
        edges = torch.stack((nodes, nodes.roll(1)))
        config = json.loads((ROOT / 'configs/chroma.json').read_text())
        states, knee = construct(edges, 12, recolor(edges, 12), config)
        group = states[knee['selected_index']].group
        report = permutation_study(edges, 12, group, config, 3)
        self.assertEqual(report['ARI']['min'], min(r['ARI'] for r in report['permutations']))
        self.assertTrue(all(r['constraints_satisfied'] for r in report['permutations']))

    def test_path_normalizes_once_and_counts_each_edge_once(self):
        # Repeated edges, both directions, a self-loop and an isolated node.
        edges = torch.tensor([[1, 0, 1, 2, 2, 3, 4], [0, 1, 0, 1, 2, 2, 3]])
        canonical = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]])
        self.assertTrue(torch.equal(simple_undirected_edges(edges, 6), canonical))
        with patch('coloring.metrics.simple_undirected_edges', wraps=simple_undirected_edges) as convert:
            path = generate_soft_path(edges, 6, torch.arange(6) * 7,
                                      global_conflict_cap=1, local_conflict_p95_cap=1,
                                      max_group_ratio_cap=.95)
            convert.assert_called_once()
        self.assertGreater(len(path), 2)
        for state in path:
            g = state.group.tolist()
            pairs = {(u, v) for u in range(6) for v in range(u + 1, 6) if g[u] == g[v]}
            adjacent = set(map(tuple, canonical.tolist()))
            conflicts = pairs & adjacent
            self.assertEqual(state.metrics['same_color_edges'], len(conflicts))
            self.assertEqual(state.metrics['same_color_nonedges'], len(pairs - adjacent))
            local = [sum(v in pair for pair in conflicts) / sum(v in pair for pair in adjacent)
                     for v in range(5)]
            self.assertAlmostEqual(state.metrics['local_conflict_p95'],
                                   float(torch.quantile(torch.tensor(local, dtype=torch.double), .95)))


class SharingChecks(unittest.TestCase):
    def test_endpoints_reuse_baselines_and_partial_runs_have_distinct_settings(self):
        self.assertEqual(plan(alpha=0), plan('USP'))
        self.assertEqual(plan(alpha=1), plan('CHROMA'))
        self.assertEqual(plan('TGRASP'), plan())
        partial = [plan(alpha=x) for x in (.5, .75)]
        self.assertNotEqual(partial[0]['work_dir'], partial[1]['work_dir'])
        for entry in partial:
            self.assertIn('--static_correlation_use_group_file', entry['training_args'])
            self.assertNotIn('--defense_group_noise', entry['training_args'])
            entry.update(group_sha256='a'*64, code_sha256={'train.py': 'b'*64})
        self.assertNotEqual(*map(protocol_digest, partial))
        with self.assertRaises(ValueError):
            protocol_digest(dict(partial[0], alpha=.75))
        for invalid in (-.1, 2, float('nan')):
            with self.assertRaises(ValueError):
                plan(alpha=invalid)
        with self.assertRaises(ValueError):
            plan('GRASP', alpha=.5)
        self.assertEqual(plan(adaptive=True)['attack_backend'], 'adaptive')

    def test_signed_scores_and_orientation_chosen_on_validation(self):
        x = torch.tensor([[1., -1.], [-1., 1.]])
        self.assertAlmostEqual(correlation(x, torch.tensor([[0], [1]])).item(), -1., places=6)
        labels = torch.tensor([0, 1])
        outcome = oriented_auc(labels, torch.tensor([1., 0.]), labels, torch.tensor([0., 1.]))
        self.assertEqual(outcome['orientation'], -1)
        self.assertEqual(outcome['test_auc'], 0.)

    def test_balanced_pairs_are_disjoint(self):
        nodes = torch.arange(12)
        edge = torch.stack((nodes, nodes.roll(1)))
        x = torch.randn(12, 4, generator=torch.Generator().manual_seed(2))
        split = dict(valid=nodes[:6], test=nodes[6:])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            evaluate(x, edge, dict(valid=nodes[:6], test=nodes[5:]))
        result = evaluate(x, edge, split, nodes % 3)
        self.assertEqual((result['validation_pair_count'], result['test_pair_count']), (10, 10))
        self.assertEqual(set(result['attacks']), {'correlation', 'whitened_correlation',
                                                   'pair_mlp', 'known_groups'})

    def test_scope_means_require_both_backbones_and_all_seeds(self):
        scores = {k: dict(test_auc=.4, validation_auc=.6, orientation=1)
                  for k in ('correlation', 'whitened_correlation', 'pair_mlp')}
        rows = [dict(dataset=d, backbone=b, seed=i, method='GRASP', sigma=1, attacks=scores)
                for d in DEV for b, i in sorted(EXPECTED)]
        self.assertFalse(any(r['scope'] == 'development' for r in summarize(rows[:-1])))
        means = [r for r in summarize(rows) if r['scope'] == 'development']
        self.assertEqual(len(means), 3)
        self.assertTrue(all(r['test_auc_pct'] == 40 and r['n'] == 30 for r in means))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            list(summarize(rows + rows[:1]))


if __name__ == '__main__':
    unittest.main()
