"""List the training commands for the main comparison or the adaptive evaluations."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def settings(adaptive):
    if adaptive:
        yield 'GRASP', 1.0, None
        for alpha in (1.0, 0.75, 0.5):
            yield 'CHROMP', 1.0, alpha
    else:
        yield 'CLEAN', 0, None
        for sigma in (0.5, 1.0, 1.5, 2.0):
            for method in ('USP', 'GRASP', 'CHROMP'):
                yield method, sigma, None


def main():
    profiles = json.loads((ROOT / 'configs/main_table.json').read_text(encoding='utf-8'))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', choices=sorted(profiles))
    p.add_argument('--adaptive', action='store_true', help='List the 320 runs for Table VII')
    a = p.parse_args()
    if a.output.exists():
        p.error(f'Output already exists: {a.output}')
    available = set(profiles) - ({'ogbn-arxiv'} if a.adaptive else set())
    datasets = a.datasets or sorted(available)
    if not set(datasets) <= available:
        p.error('The adaptive study covers the eight smaller benchmarks.')
    if len(datasets) != len(set(datasets)):
        p.error('Duplicate datasets')
    rows = []
    for dataset in datasets:
        for backbone in ('gcn', 'gat'):
            for seed in range(5):
                for method, sigma, alpha in settings(a.adaptive):
                    command = (f'python main.py --dataset {dataset} --backbone {backbone} '
                               f'--method {method} --sigma {sigma} --seed {seed} --device 0')
                    if a.adaptive:
                        command += ' --adaptive'
                        if alpha is not None:
                            command += f' --alpha {alpha}'
                    row = dict(dataset=dataset, backbone=backbone, method=method, sigma=sigma,
                               seed=seed, epochs=profiles[dataset][backbone]['epochs'])
                    if a.adaptive:
                        row['alpha'] = alpha
                    rows.append(dict(row, command=command))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} commands to {a.output}. No experiments launched.')


if __name__ == '__main__':
    main()
