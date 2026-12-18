"""Summarize validation-oriented test AUC for Table VII and Table S-IV."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_protocol import canonical_method, check_digest
from summarize import run_settings

DEV = ('cora', 'citeseer', 'amazon-computer')
HELD = ('pubmed', 'amazon-photo', 'coauthor-cs', 'coauthor-physics', 'wikics')
SCOPES = {'development': DEV, 'held_out': HELD, 'all': DEV + HELD}
EXPECTED = {(backbone, seed) for backbone in ('gcn', 'gat') for seed in range(5)}


def read_runs(folder):
    protocols, splits = {}, {}
    for path in sorted(folder.rglob('adaptive.json')):
        row = json.loads(path.read_text(encoding='utf-8'))
        if row['smoke'] is True:
            continue
        if not row.get('protocol_sha256'):
            raise ValueError(f'Missing experiment settings in {path}')
        if row['smoke'] is not False or row['attack_backend'] != 'adaptive':
            raise ValueError(f'Unexpected evaluation settings in {path}')
        launch = path.with_name('launch.json')
        if not launch.is_file():
            raise ValueError(f'Missing {launch}')
        settings = run_settings(row, launch)
        cell = (row['dataset'], row['backbone'], row['method'], row.get('alpha'), row['sigma'])
        if protocols.setdefault(cell, settings) != settings:
            raise ValueError(f'Mixed experiment settings for {cell}')
        key = row['dataset'], row['backbone'], row['seed']
        split = check_digest(row['split_sha256'])
        if splits.setdefault(key, split) != split:
            raise ValueError(f'Different node splits for {key}')
        yield row


def summarize(records):
    groups = defaultdict(lambda: defaultdict(dict))
    seen = set()
    for row in records:
        dataset, point = row['dataset'], (row['backbone'], row['seed'])
        method = canonical_method(row['method'])
        alpha = row.get('alpha') if method == 'CHROMA' else None
        if method == 'CHROMA':
            method = 'CHROMP'
            if alpha is None or not 0 < alpha <= 1:
                raise ValueError('Missing or invalid CHROMP shared variance fraction')
        setting = method, alpha, row['sigma']
        key = dataset, point, setting
        if key in seen:
            raise ValueError(f'Duplicate run: {key}')
        seen.add(key)
        for attack in ('correlation', 'whitened_correlation', 'pair_mlp', 'known_groups'):
            if attack == 'known_groups' and method != 'CHROMP':
                continue
            score = row['attacks'][attack]
            value = score['test_auc']
            if not 0 <= value <= 1 or not 0 <= score['validation_auc'] <= 1:
                raise ValueError(f'Invalid AUC for {key}')
            if score['orientation'] != (1 if score['validation_auc'] >= 0.5 else -1):
                raise ValueError(f'Inconsistent validation orientation for {key}')
            groups[(attack, *setting)][dataset][point] = 100 * value

    for (attack, method, alpha, sigma), runs in sorted(groups.items()):
        scopes = {name: [name] for name in sorted(runs)}
        for scope, names in SCOPES.items():
            if all(set(runs.get(name, {})) == EXPECTED for name in names):
                scopes[scope] = names
        for scope, names in scopes.items():
            values = [v for name in names for v in runs[name].values()]
            yield dict(attack=attack, scope=scope, method=method, alpha=alpha, sigma=sigma,
                       n=len(values), complete=all(set(runs[name]) == EXPECTED for name in names),
                       test_auc_pct=statistics.mean(values))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True, help='Directory containing adaptive runs')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error(f'Output exists: {a.output}')
    try:
        rows = list(summarize(read_runs(a.input)))
    except (ValueError, KeyError) as exc:
        p.error(str(exc))
    if not rows:
        p.error('No formal adaptive results found.')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} means to {a.output}.')


if __name__ == '__main__':
    main()
