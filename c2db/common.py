"""Shared experiment contracts; importing this module needs only the stdlib."""
import hashlib
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                   encoding='utf-8')
    tmp.replace(path)


def verify_vendor(model):
    provenance = json.loads((ROOT / 'sources.json').read_text(encoding='utf-8'))[model]
    base = ROOT / 'vendor' / model
    for name, expected in provenance['files'].items():
        if not (base / name).is_file() or sha256(base / name) != expected:
            raise ValueError('Vendored source changed: ' + str(base / name))
    return base, provenance


def split_ids(rows, seed=123, strategy='random'):
    """Canonical UID order, then the same Python shuffle/rounding as PRISM."""
    rows = sorted(rows, key=lambda r: r['id'])
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate sample IDs')
    if len(ids) < 10:
        raise ValueError('At least 10 samples needed for 8:1:1')
    if strategy == 'random':
        random.Random(seed).shuffle(ids)
        nv = nt = int(len(ids) * 0.1)
        out = dict(train=ids[:len(ids)-nv-nt], val=ids[-nv-nt:-nt], test=ids[-nt:])
    elif strategy == 'composition':
        groups = {}
        for row in rows:
            groups.setdefault(row['composition'], []).append(row['id'])
        if len(groups) < 10:
            raise ValueError('At least 10 composition groups required')
        names = sorted(groups)
        random.Random(seed).shuffle(names)
        # Whole groups; ratios are approximate in numbers of structures.
        nv = nt = max(1, int(len(names) * 0.1))
        parts = dict(train=names[:-nv-nt], val=names[-nv-nt:-nt], test=names[-nt:])
        out = {k: [i for g in gs for i in groups[g]] for k, gs in parts.items()}
    else:
        raise ValueError(strategy)
    validate_splits(out, ids)
    return out


def validate_splits(splits, ids):
    if set(splits) != {'train', 'val', 'test'}:
        raise ValueError('Expected train/val/test')
    flat = [i for part in splits.values() for i in part]
    if any(not p for p in splits.values()) or len(flat) != len(set(flat)) or set(flat) != set(ids):
        raise ValueError('Split overlap, empty partition or missing IDs')


def load_prepared(folder):
    folder = Path(folder)
    m = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if m['target'] != 'hform' or m['unit'] != 'eV/atom':
        raise ValueError('Only hform in eV/atom is supported')
    if sha256(folder / 'records.json') != m['records_sha256']:
        raise ValueError('Prepared records changed; prepare a new dataset version')
    rows = json.loads((folder / 'records.json').read_text(encoding='utf-8'))
    validate_splits(m['splits'], [r['id'] for r in rows])
    if m['splits'] != split_ids(rows, m['split_seed'], m['split_strategy']):
        raise ValueError('Split IDs do not match the documented algorithm')
    if any(not math.isfinite(float(r['hform'])) for r in rows):
        raise ValueError('Nonfinite targets')
    return rows, m, sha256(folder / 'manifest.json')


def metrics(true, pred):
    if len(true) != len(pred) or not true:
        raise ValueError('Prediction/target length mismatch')
    if any(not math.isfinite(float(x)) for x in list(true) + list(pred)):
        raise ValueError('Nonfinite predictions/targets')
    mean = sum(true) / len(true)
    sse = sum((a-b)**2 for a, b in zip(true, pred))
    sst = sum((a-mean)**2 for a in true)
    return {'n': len(true), 'MAE_meV_per_atom': 1000*sum(abs(a-b) for a,b in zip(true,pred))/len(true),
            'RMSE_meV_per_atom': 1000*math.sqrt(sse/len(true)),
            'R2': 1-sse/sst if len(true)>1 and sst>0 else None}
