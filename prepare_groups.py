"""Build CHROMP partitions and measure post-coloring runtime and stability."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parent


def construct(edge, n, coloring, cfg, *, split=True):
    """Split the color classes, merge feasible groups and select the knee."""
    from coloring.initialization import build_initial_partition
    from coloring.merging import generate_soft_path, structural_knee_metadata

    initial = (build_initial_partition(edge, n, coloring, hard_max_group_ratio=cfg['scaffold_cap']).group
               if split else coloring)
    states = generate_soft_path(
        edge, n, initial, lambda_local=cfg['lambda_local'],
        global_conflict_cap=cfg['tau_E'], local_conflict_p95_cap=cfg['tau_Q'],
        max_group_ratio_cap=cfg['tau_M'], audit_top_b=cfg['audit_B'], minimum_colors=2,
    )
    return states, structural_knee_metadata(states, risk_weight=cfg['knee_risk_weight'])


def recolor(edge, n):
    from coloring.initialization import independent_set_coloring
    from fast_independent import cached_independent_strategy

    return independent_set_coloring(edge, n, strategy=cached_independent_strategy)


def summarize(values):
    return dict(mean=statistics.mean(values), sample_sd=statistics.stdev(values) if len(values) > 1 else None)


def permutation_study(edge, n, reference, cfg, count):
    import torch
    from sklearn.metrics import adjusted_rand_score

    rows = []
    for seed in range(260821, 260821 + count):
        new_to_old = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
        old_to_new = torch.empty_like(new_to_old)
        old_to_new[new_to_old] = torch.arange(n)
        permuted = old_to_new[edge]
        states, knee = construct(permuted, n, recolor(permuted, n), cfg)
        selected = states[knee['selected_index']]
        mapped = selected.group[old_to_new]
        metrics = selected.metrics
        cap = min(0.95, max(cfg['tau_M'], states[0].metrics['max_group_ratio'] + 0.02))
        feasible = (metrics['edge_conflict_ratio'] <= cfg['tau_E']
                    and metrics['local_conflict_p95'] <= cfg['tau_Q']
                    and metrics['max_group_ratio'] <= cap)
        rows.append(dict(seed=seed, selected_step=selected.step, constraints_satisfied=feasible,
                         J=metrics['nonedge_share_ratio'] - metrics['edge_conflict_ratio'],
                         ARI=float(adjusted_rand_score(reference.numpy(), mapped.numpy()))))
    ari = [row['ARI'] for row in rows]
    return dict(J=summarize([row['J'] for row in rows]), ARI=dict(min=min(ari), **summarize(ari)),
                permutations=rows)


def main():
    datasets = json.loads((ROOT / 'configs/main_table.json').read_text(encoding='utf-8'))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=sorted(datasets))
    p.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    p.add_argument('--output', type=Path, default=ROOT / 'assets/groups')
    p.add_argument('--rebuild-coloring', action='store_true', help='Recompute the large ogbn-arxiv coloring')
    p.add_argument('--threads', type=int, help='CPU threads (default 1, or 8 for ogbn-arxiv)')
    p.add_argument('--repeats', type=int, default=1, help='Time construction from the same coloring')
    p.add_argument('--permutations', type=int, default=0, help='Rebuild after each random node relabeling')
    p.add_argument('--save-initial', action='store_true', help='Also export the pre-merge partition under initial/')
    a = p.parse_args()
    threads = a.threads if a.threads is not None else (8 if a.dataset == 'ogbn-arxiv' else 1)
    if threads < 1 or a.repeats < 1 or a.permutations < 0:
        p.error('Use positive threads and repeats, and a nonnegative permutation count.')
    target = a.output / f'{a.dataset}.npy'
    initial_file = a.output / 'initial' / target.name
    outputs = [target, target.with_suffix('.json')] + ([initial_file] if a.save_initial else [])
    for path in outputs:
        if path.exists():
            p.error(f'Output exists: {path}. Choose another --output to rebuild.')

    import numpy as np
    import torch
    from dataset import load_dataset
    from coloring.metrics import assert_proper_coloring

    torch.set_num_threads(threads)
    cfg = json.loads((ROOT / 'configs/chroma.json').read_text(encoding='utf-8'))
    started = time.perf_counter()
    graph = load_dataset(a.data_dir.resolve().as_posix() + '/', a.dataset).graph
    edge, n = graph['edge_index'], int(graph['num_nodes'])
    cached = ROOT / 'assets/groups/ogbn-arxiv_initial.npy'
    pre_split = a.dataset == 'ogbn-arxiv' and cached.is_file() and not a.rebuild_coloring
    if pre_split:
        coloring = torch.from_numpy(np.load(cached, allow_pickle=False)).long()
        assert_proper_coloring(edge, n, coloring)
    else:
        coloring = recolor(edge, n)

    times = []
    for i in range(a.repeats):
        start = time.perf_counter()
        states, knee = construct(edge, n, coloring, cfg, split=not pre_split)
        selected = states[knee['selected_index']]
        times.append(time.perf_counter() - start)
        if i and not torch.equal(reference, selected.group):
            raise RuntimeError('Repeated construction produced a different partition')
        reference = selected.group
    report = dict(
        dataset=a.dataset, config=cfg, threads=threads, num_nodes=n,
        initial_groups=states[0].metrics['num_colors'], selected_groups=selected.metrics['num_colors'],
        scaffold_source='packaged ogbn-arxiv scaffold' if pre_split else 'independent-set coloring',
        seconds=time.perf_counter() - started, selected_metrics=selected.metrics,
        value_sha256=hashlib.sha256(reference.numpy().tobytes()).hexdigest(), knee=knee,
        path=[dict(step=s.step, metrics=s.metrics, merged_colors=s.merged_colors, score=s.merge_score)
              for s in states],
    )
    timing_key = 'merge_and_selection_seconds' if pre_split else 'post_coloring_seconds'
    report[timing_key] = dict(runs=times, **summarize(times))
    if a.permutations:
        report['stability'] = permutation_study(edge, n, reference, cfg, a.permutations)
    a.output.mkdir(parents=True, exist_ok=True)
    if a.save_initial:
        initial_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(initial_file, states[0].group.numpy(), allow_pickle=False)
    np.save(target, reference.numpy(), allow_pickle=False)
    target.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Saved {target}, step {selected.step}, {selected.metrics["num_colors"]} groups')
    print(f'{timing_key}: {statistics.mean(times):.3f} (mean of {len(times)} runs)')


if __name__ == '__main__':
    main()
