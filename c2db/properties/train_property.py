"""Independent scalar-property pretraining using the unmodified vendored networks/train loops."""
import argparse
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import digest, sha256, verify_vendor, write_json
from external_model import configure, create_network
from data import load_task, read_json


def metrics(truth, prediction, unit):
    if not truth or len(truth) != len(prediction):
        raise ValueError('Invalid prediction count')
    if not all(math.isfinite(float(x)) for x in list(truth) + list(prediction)):
        raise ValueError('Nonfinite predictions/labels')
    sse = sum((a - b) ** 2 for a, b in zip(truth, prediction))
    mean = statistics.mean(truth)
    sst = sum((a - mean) ** 2 for a in truth)
    return dict(n=len(truth), unit=unit,
                MAE=sum(abs(a - b) for a, b in zip(truth, prediction)) / len(truth),
                RMSE=math.sqrt(sse / len(truth)), R2=1 - sse / sst if sst > 1e-20 else None)


def unscale(values, transform):
    return [float(v) * transform['scale'] + transform['mean'] for v in values]


def build_loaders(args, rows, labels, task, shared, provenance):
    import torch
    from torch_geometric.loader import DataLoader
    from dataset.figshare_dataset import Figshare_Dataset
    # Cache geometry ONCE per model/cohort, not once per property or seed.
    cache_key = digest(dict(structures=shared['structures_sha256'], sources=provenance['files'],
                            adapter=sha256(__file__), torch=torch.__version__,
                            pyg=importlib.metadata.version('torch-geometric')))
    cache = HERE / 'cache' / args.model / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    lock = cache / 'building.lock'
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError('Shared graph cache locked. Check for another process before removing: ' + str(lock))
    try:
        os.close(fd)
        graphs = Figshare_Dataset(root=str(cache), name='structures', radius=5.0, augment=False,
                                  data=[{'atoms': {'props': [], **r['atoms']}} for r in rows],
                                  targets=[0.0] * len(rows))
        if len(graphs) != len(rows):
            raise ValueError('Graph cache length mismatch')
    finally:
        lock.unlink()
    index = {r['id']: i for i, r in enumerate(rows)}
    datasets = {}
    for split, ids in task['splits'].items():
        datasets[split] = PropertyDataset(graphs, [index[i] for i in ids],
                                         [(labels[i] - task['target_transform']['mean']) /
                                          task['target_transform']['scale'] for i in ids],
                                         augment=args.rotation == 'on' and split == 'train')
    return [DataLoader(datasets[name], batch_size=64, shuffle=name == 'train',
                       num_workers=args.workers, pin_memory=True,
                       persistent_workers=args.workers > 0 and name != 'test')
            for name in ('train', 'val', 'test')]


class PropertyDataset:
    """Label adapter only; upstream graphs and rotation implementation are unchanged."""
    def __init__(self, graphs, indices, labels, augment):
        self.graphs, self.indices, self.labels, self.augment = graphs, indices, labels, augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        import torch
        graph = self.graphs[self.indices[i]].clone()
        if self.augment:
            graph = self.graphs.augment_data(graph)
        graph.y = torch.tensor(self.labels[i], dtype=torch.float32)
        return graph


def evaluate(model, loader, ids, labels, task, output):
    import torch
    model.eval()
    values = []
    with torch.no_grad():
        for batch in loader:
            pred, _ = model(batch.to('cuda:0'))
            values.extend(pred.detach().cpu().reshape(-1).tolist())
    values = unscale(values, task['target_transform'])
    truth = [labels[i] for i in ids]
    result = metrics(truth, values, task['unit'])
    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'target', 'unit', 'true', 'pred', 'abs_error'])
        writer.writerows((i, task['target'], task['unit'], y, p, abs(y-p))
                         for i, y, p in zip(ids, truth, values))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['lgcnet', 'prism'], required=True)
    p.add_argument('--target', required=True)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--rotation', choices=['on', 'off'], required=True)
    p.add_argument('--seed', type=int, choices=[0, 1, 2], default=0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--workers', type=int, default=5)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument('--check', action='store_true')
    flags.add_argument('--smoke', action='store_true')
    flags.add_argument('--report-only', action='store_true')
    args = p.parse_args()
    if not args.run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_id):
        p.error('RUN_ID may contain only letters, numbers, underscores and hyphens')
    if args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0 or args.workers < 0:
        p.error('Invalid training settings')
    if sys.platform == 'win32' and not args.check:
        raise RuntimeError('Run GPU jobs on the Linux GPU server; no local/CPU training fallback.')
    os.environ.update(WANDB_MODE='disabled', WANDB_DISABLED='true', WANDB_SILENT='true',
                      TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
    rows, labels, task, shared = load_task(args.prepared, args.target)
    code, provenance = verify_vendor(args.model)
    sys.path.insert(0, str(code))
    import torch
    from torch_geometric import seed_everything
    from torch_geometric.graphgym.logger import set_printing
    from logger.logger import create_logger
    from train.train import train
    run = HERE / 'runs' / args.run_id / args.target / args.model / ('seed' + str(args.seed))
    cfg = configure(args, run)
    cfg.name = 'c2db_' + args.target + '_' + args.model
    cfg.figshare_target = args.target
    cfg.wandb_project = 'C2DB_single_properties'
    if args.model == 'prism':
        import schedulefree
    contract = dict(schema=1, model=args.model, target=args.target, unit=task['unit'], seed=args.seed,
                    run_id=args.run_id, epochs=args.epochs, lr=args.lr, batch=64, workers=args.workers,
                    rotation=args.rotation, augmentation_by_split=dict(train=args.rotation == 'on', val=False, test=False),
                    target_transform=task['target_transform'],
                    model_output='standardized target; inverse-transform is REQUIRED for physical predictions',
                    source_manifest_sha256=sha256(args.prepared / args.target / 'manifest.json'),
                    source_code=provenance, adapter_sources={str(f.relative_to(HERE.parent)): sha256(f)
                        for f in (Path(__file__), HERE / 'data.py', HERE / 'catalog.py',
                                  HERE.parent / 'common.py', HERE.parent / 'external_model.py')},
                    optimizer=cfg.optimizer, initialization='random; no pretrained weights',
                    selection='minimum source validation MAE; test never selects epochs, seeds or properties',
                    external_labels_used=False,
                    network='unchanged PRISM scalar head' if args.model == 'prism' else
                            'unchanged LGCNet composition_residual head; no sign auxiliary loss or clipping')
    if args.check:
        print('Imports/vendor/labels/splits OK:', args.model, args.target, task['unit'], task['split_counts'])
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU training fallback')
    if run.exists() and not args.smoke:
        if not (run / 'run_contract.json').exists() or read_json(run / 'run_contract.json') != contract:
            raise RuntimeError('Existing run differs; use a fresh RUN_ID: ' + str(run))
        if (run / 'report.json').exists() and not args.report_only:
            report = read_json(run / 'report.json')
            if sha256(run / 'ckpt/best.ckpt') != report['checkpoint_sha256']:
                raise ValueError('Completed checkpoint changed')
            print('Verified complete, skipped:', run)
            return
        if not args.report_only:
            raise RuntimeError('Incomplete run preserved; use a fresh RUN_ID, or report only if training finished: ' + str(run))
    if args.report_only and not (run / 'test/stats.json').exists():
        raise RuntimeError('--report-only requires a finished official training/test loop')
    seed_everything(args.seed)
    start = time.perf_counter()
    loaders = build_loaders(args, rows, labels, task, shared, provenance)
    # Model initialization must not depend on whether the geometry cache was warm.
    seed_everything(args.seed)
    model = create_network(args.model).to('cuda:0')
    count = sum(v.numel() for v in model.parameters())
    cfg.params_count = count
    if args.model == 'lgcnet' and count != 8127262:
        raise ValueError('Unexpected LGCNet architecture: ' + str(count))
    if args.smoke:
        model.eval()
        with torch.no_grad():
            pred, truth = model(next(iter(loaders[0])).to('cuda:0'))
        if pred.shape != truth.shape or not torch.isfinite(pred).all():
            raise ValueError('Invalid forward output')
        print('GPU forward OK:', args.model, args.target, 'parameters=', count)
        return
    if not args.report_only:
        run.mkdir(parents=True, exist_ok=False)
        write_json(run / 'run_contract.json', contract)
        write_json(run / 'manifest.json', task)
        write_json(run / 'shared_manifest.json', shared)
        write_json(run / 'target_transform.json', task['target_transform'])
        environment = {name: importlib.metadata.version(name) for name in
                       ['torch', 'torch-geometric', 'numpy', 'pymatgen', 'ase', 'jarvis-tools']}
        environment.update(python=sys.version, gpu=torch.cuda.get_device_name(0))
        if args.model == 'prism':
            environment['schedulefree'] = importlib.metadata.version('schedulefree')
            optimizer = schedulefree.AdamWScheduleFree(model.parameters(), lr=cfg.lr, weight_decay=0.,
                betas=(.9, .999), eps=1e-8, warmup_steps=int(cfg.optim.max_epoch * len(loaders[0]) * cfg.warmup))
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        write_json(run / 'environment.json', environment)
        set_printing()
        setup_seconds = time.perf_counter() - start
        train_start = time.perf_counter()
        print('Official train loop:', code / 'train/train.py', 'target=', args.target,
              'rotation=', args.rotation, 'log units=standardized; report units=', task['unit'], flush=True)
        train(model, loaders, optimizer, create_logger())
        write_json(run / 'timing.json', dict(graph_setup_seconds=setup_seconds,
                   training_and_source_test_seconds=time.perf_counter() - train_start))
    checkpoint = run / 'ckpt/best.ckpt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model_state'], strict=True)
    stats = [json.loads(line) for line in (run / 'val/stats.json').read_text().splitlines() if line.strip()]
    best = min(stats, key=lambda r: r['MAE'])
    train_y = [labels[i] for i in task['splits']['train']]
    summary = {}
    eval_start = time.perf_counter()
    for split, loader in zip(('val', 'test'), loaders[1:]):
        ids = task['splits'][split]
        summary[split] = evaluate(model, loader, ids, labels, task, run / (split + '_predictions.csv'))
        truth = [labels[i] for i in ids]
        for name, value in [('mean', statistics.mean(train_y)), ('median', statistics.median(train_y))]:
            summary[split]['training_' + name + '_baseline'] = metrics(truth, [value] * len(ids), task['unit'])
    report = dict(**contract, checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                  total_parameters=count, trainable_parameters=count, best_epoch=best['epoch'],
                  split_counts=task['split_counts'], metrics=summary, analysis_seconds=time.perf_counter()-eval_start,
                  timing=read_json(run / 'timing.json') if (run / 'timing.json').exists() else None)
    write_json(run / 'report.json', report)
    print('Completed:', run / 'report.json', flush=True)


if __name__ == '__main__':
    main()
