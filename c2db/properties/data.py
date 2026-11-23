"""Server-only label audit on the existing deduplicated C2DB cohort and master split."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import digest, load_prepared, sha256, validate_splits, write_json
from catalog import DEFERRED, SOURCE, TARGETS, finite_number, value_for


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def within(root, relative):
    path = (root / relative).resolve()
    path.relative_to(root.resolve())
    return path


def target_contract(target, labels, master, min_total, min_per_split):
    splits = {name: [i for i in ids if i in labels] for name, ids in master.items()}
    counts = {name: len(ids) for name, ids in splits.items()}
    reasons = []
    if len(labels) < min_total:
        reasons.append('fewer_than_min_total')
    if min(counts.values()) < min_per_split:
        reasons.append('fewer_than_min_per_split')
    train = [labels[i] for i in splits['train']]
    mean = statistics.mean(train) if train else None
    scale = statistics.pstdev(train) if train else None
    if scale is None or scale <= 1e-12:
        reasons.append('constant_or_empty_training_target')
    return dict(target=target, specification=TARGETS[target], unit=TARGETS[target]['unit'],
                available=len(labels), splits=splits, split_counts=counts,
                eligible=not reasons, skip_reasons=reasons,
                target_transform=dict(kind='zscore', fit_on='source train only', mean=mean, scale=scale),
                summary=dict(min=min(labels.values()) if labels else None,
                             max=max(labels.values()) if labels else None,
                             zeros=sum(v == 0 for v in labels.values()),
                             negative=sum(v < 0 for v in labels.values())))


def prepare(args):
    if sys.platform == 'win32':
        raise RuntimeError('Run preparation on the server; do not copy the C2DB dataset locally.')
    if args.output.exists():
        raise FileExistsError('Use a new DATA_VERSION; output already exists: ' + str(args.output))
    rows, base, base_hash = load_prepared(args.base_prepared)
    if base['split_seed'] != 123 or base['split_strategy'] != 'random':
        raise ValueError('This experiment requires the audited random seed=123 master split.')
    if base.get('own_energy_labels_used') is not False or not base.get('external_structures'):
        raise ValueError('Base preparation must record external structure decontamination and no external labels.')
    labels = {name: {} for name in TARGETS}
    fields = Counter()
    numeric = Counter()
    fingerprints = []
    structures = []
    for index, row in enumerate(rows):
        info = row['source_files']
        path = within(args.source, info['json'])
        xyz = path.with_name('structure.xyz')
        if sha256(path) != info['json_sha256'] or sha256(xyz) != info['xyz_sha256']:
            raise ValueError('Raw source changed since the audited formation preparation: ' + str(path))
        data = read_json(path)
        if str(data['uid']) != row['id']:
            raise ValueError('UID mismatch: ' + str(path))
        fields.update(data.keys())
        numeric.update(k for k, v in data.items() if finite_number(v))
        for name, spec in TARGETS.items():
            value = value_for(data, spec, row['natoms'])
            if value is not None and math.isfinite(value):
                labels[name][row['id']] = value
        fingerprints.append(dict(id=row['id'], **info))
        structures.append({k: row[k] for k in ('id', 'atoms', 'composition', 'natoms')})
        if (index + 1) % 1000 == 0:
            print('Audited', index + 1, '/', len(rows), flush=True)
    tasks = {name: target_contract(name, values, base['splits'], args.min_total, args.min_per_split)
             for name, values in labels.items()}
    consumed = {key for spec in TARGETS.values() for key in spec['keys']}
    excluded = {key: dict(present=count, numeric=numeric[key],
                         reason=DEFERRED.get(key, 'Unreviewed metadata, scalar, category or tensor; not auto-trained.'))
                for key, count in sorted(fields.items()) if key not in consumed}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'structures.json', structures)
    shared = dict(schema=1, scope='property labels on the previously audited hform-eligible C2DB cohort',
                  base_manifest_sha256=base_hash, base_manifest=base,
                  source=str(args.source.resolve()), source_files_sha256=digest(fingerprints),
                  structures_sha256=sha256(args.output / 'structures.json'),
                  catalog_sha256=sha256(HERE / 'catalog.py'), prepare_sha256=sha256(__file__),
                  source_documentation=SOURCE, min_total=args.min_total, min_per_split=args.min_per_split,
                  split_policy='filter the seed=123 master split by finite property labels; do NOT reshuffle',
                  eligible=[name for name, task in tasks.items() if task['eligible']],
                  excluded_fields=excluded, external_property_labels_used=False)
    write_json(args.output / 'manifest.json', shared)
    shared_hash = sha256(args.output / 'manifest.json')
    audit = []
    for name, task in tasks.items():
        folder = args.output / name
        task.update(shared_manifest_sha256=shared_hash)
        write_json(folder / 'labels.json', labels[name])
        task['labels_sha256'] = sha256(folder / 'labels.json')
        write_json(folder / 'manifest.json', task)
        for split, ids in task['splits'].items():
            (folder / (split + '_ids.txt')).write_text('\n'.join(ids) + '\n', encoding='utf-8')
        audit.append(dict(target=name, unit=task['unit'], eligible=task['eligible'], n=task['available'],
                          **task['split_counts'], reason=';'.join(task['skip_reasons'])))
    with (args.output / 'audit.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['target', 'unit', 'eligible', 'n', 'train', 'val', 'test', 'reason'])
        writer.writeheader()
        writer.writerows(audit)
    print('Eligible:', ', '.join(shared['eligible']) or 'NONE')
    print('Training jobs (two models x three seeds):', 6 * len(shared['eligible']))
    print('Audit:', args.output / 'audit.csv')


def load_task(folder, target):
    if target not in TARGETS:
        raise ValueError('Unreviewed target: ' + target)
    shared = read_json(folder / 'manifest.json')
    task = read_json(folder / target / 'manifest.json')
    if task['target'] != target or task['specification'] != TARGETS[target] or task['unit'] != TARGETS[target]['unit']:
        raise ValueError('Target specification mismatch')
    if not task['eligible'] or target not in shared['eligible']:
        raise ValueError('Target was not eligible: ' + target)
    if task['shared_manifest_sha256'] != sha256(folder / 'manifest.json'):
        raise ValueError('Shared manifest changed')
    if shared['catalog_sha256'] != sha256(HERE / 'catalog.py'):
        raise ValueError('Target catalog changed; prepare a new version')
    if shared['structures_sha256'] != sha256(folder / 'structures.json'):
        raise ValueError('Structures changed')
    if task['labels_sha256'] != sha256(folder / target / 'labels.json'):
        raise ValueError('Labels changed')
    labels = read_json(folder / target / 'labels.json')
    if not all(finite_number(y) for y in labels.values()):
        raise ValueError('Nonfinite labels')
    expected = target_contract(target, labels, shared['base_manifest']['splits'],
                               shared['min_total'], shared['min_per_split'])
    for key in ('splits', 'split_counts', 'target_transform', 'eligible', 'available'):
        if task[key] != expected[key]:
            raise ValueError('Invalid target contract: ' + key)
    validate_splits(task['splits'], list(labels))
    rows = read_json(folder / 'structures.json')
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids) or not set(labels).issubset(ids):
        raise ValueError('Structure/label identity mismatch')
    return rows, labels, task, shared


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-prepared', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--min-total', type=int, default=500)
    p.add_argument('--min-per-split', type=int, default=40)
    args = p.parse_args()
    if args.min_total < 10 or args.min_per_split < 2:
        p.error('Require min-total >= 10 and min-per-split >= 2')
    prepare(args)


if __name__ == '__main__':
    main()
