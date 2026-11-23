"""Aggregate all declared seeds; never pick a source seed by test error."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import statistics

from data import read_json


def summarize(root, expected=(0, 1, 2)):
    groups = defaultdict(list)
    for path in sorted(root.glob('*/*/seed*/report.json')):
        report = read_json(path)
        groups[(report['target'], report['model'], report['unit'])].append(report)
    output = []
    for (target, model, unit), reports in sorted(groups.items()):
        seeds = sorted(r['seed'] for r in reports)
        if len(seeds) != len(set(seeds)):
            raise ValueError('Duplicate seed reports')
        signatures = {(r['source_manifest_sha256'], r['rotation'], r['epochs'], r['lr']) for r in reports}
        if len(signatures) != 1:
            raise ValueError('Cannot average runs with different splits/configurations')
        row = dict(target=target, model=model, unit=unit, seeds=','.join(map(str, seeds)),
                   complete=seeds == sorted(expected), rotation=reports[0]['rotation'])
        for split in ('val', 'test'):
            for metric in ('MAE', 'RMSE', 'R2'):
                values = [r['metrics'][split][metric] for r in reports]
                values = [v for v in values if v is not None]
                row[split + '_' + metric + '_mean'] = statistics.mean(values) if values else None
                row[split + '_' + metric + '_std'] = statistics.stdev(values) if len(values) > 1 else None
        row['test_train_median_baseline_MAE'] = reports[0]['metrics']['test']['training_median_baseline']['MAE']
        row['total_parameters'] = reports[0]['total_parameters']
        seconds = [r['timing']['training_and_source_test_seconds'] for r in reports if r['timing']]
        row['mean_training_and_test_seconds'] = statistics.mean(seconds) if seconds else None
        output.append(row)
    # Cross-model comparison must use identical property-specific sample IDs/manifests.
    for target in {k[0] for k in groups}:
        signatures = {r['source_manifest_sha256'] for k, values in groups.items() if k[0] == target for r in values}
        if len(signatures) != 1:
            raise ValueError('Models did not use the same source split for ' + target)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--expected-seeds', default='0,1,2')
    args = p.parse_args()
    rows = summarize(args.runs, tuple(int(s) for s in args.expected_seeds.split(',')))
    if not rows:
        raise FileNotFoundError('No completed reports under ' + str(args.runs))
    path = args.runs / 'summary.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r['target'], r['model'], 'seeds=', r['seeds'], 'complete=', r['complete'],
              'test MAE=', r['test_MAE_mean'], '+/-', r['test_MAE_std'], r['unit'])
    print('Saved:', path)


if __name__ == '__main__':
    main()
