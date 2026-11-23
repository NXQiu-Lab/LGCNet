"""Print an auditable job plan, or run reviewed properties sequentially in separate processes."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
from data import load_task, read_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['plan', 'check', 'smoke', 'train', 'report'])
    p.add_argument('--model', choices=['both', 'lgcnet', 'prism'], default='both')
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--targets', default='all', help='all or comma-separated audited target names')
    p.add_argument('--seeds', default='0,1,2')
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--lgcnet-rotation', choices=['off', 'on'], default='off')
    p.add_argument('--prism-rotation', choices=['off', 'on'], default='on')
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--lr', type=float, default=.001)
    args = p.parse_args()
    shared = read_json(args.prepared / 'manifest.json')
    targets = shared['eligible'] if args.targets == 'all' else args.targets.split(',')
    seeds = [int(s) for s in args.seeds.replace(' ', ',').split(',') if s]
    if not targets or len(set(targets)) != len(targets) or not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= {0, 1, 2}:
        p.error('Empty, duplicate or invalid targets/seeds')
    if not args.run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_id):
        p.error('Invalid RUN_ID')
    if args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0 or args.workers < 0:
        p.error('Invalid training settings')
    if any(name not in shared['eligible'] for name in targets):
        p.error('Requested a target that failed preparation; read audit.csv')
    models = ['lgcnet', 'prism'] if args.model == 'both' else [args.model]
    jobs = []
    # Validate every requested manifest before starting the first GPU job.
    for name in targets:
        _, _, task, _ = load_task(args.prepared, name)
        print(name, task['unit'], 'split=', task['split_counts'], flush=True)
        for model in models:
            rotation = getattr(args, model + '_rotation')
            for seed in seeds:
                jobs.append((name, model, rotation, seed))
    print('Planned training jobs:', len(jobs), '(single GPU, sequential)', flush=True)
    print('LGCNet rotation:', args.lgcnet_rotation, '; PRISM rotation:', args.prism_rotation, flush=True)
    print('Epochs:', args.epochs, 'lr:', args.lr, '; labels standardized using training split only', flush=True)
    if args.action == 'plan':
        for name, model, rotation, seed in jobs:
            print(' '.join([name, model, 'seed=' + str(seed), 'rotation=' + rotation]))
        return
    flags = dict(check=['--check'], smoke=['--smoke'], train=[], report=['--report-only'])[args.action]
    for name, model, rotation, seed in jobs:
        if args.action in ('check', 'smoke') and seed != seeds[0]:
            continue
        command = [sys.executable, '-B', str(HERE / 'train_property.py'), '--model', model, '--target', name,
                   '--rotation', rotation, '--seed', str(seed), '--run-id', args.run_id,
                   '--prepared', str(args.prepared.resolve()), '--workers', str(args.workers),
                   '--epochs', str(args.epochs), '--lr', str(args.lr)] + flags
        print('Starting:', name, model, 'seed=', seed, 'action=', args.action, flush=True)
        # One process per model avoids collisions between vendored modules named models/dataset/train.
        subprocess.run(command, check=True, env=os.environ.copy())



if __name__ == '__main__':
    main()
