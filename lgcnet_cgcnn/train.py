import argparse
import csv
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import MultiStepLR, OneCycleLR
from torch.utils.data import DataLoader, Subset

from cgcnn.data import CIFData, JarvisJSONData, collate_pool
from cgcnn.model import CrystalGraphConvNet
from cgcnn.utils import Normalizer, atomic_write_json, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train CGCNN baseline and LGC ablations on the same split"
    )
    parser.add_argument("data_root", help="CGCNN CIF directory or JARVIS JSON file")
    parser.add_argument(
        "--dataset-format",
        choices=("auto", "cif", "jarvis_json"),
        default="auto",
    )
    parser.add_argument("--target", default="formation_energy_peratom")
    parser.add_argument("--name", default="cgcnn_lgc")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument(
        "--framework",
        choices=sorted(CrystalGraphConvNet.FRAMEWORKS),
        default="full",
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--split-seed", type=int, default=123)
    parser.add_argument(
        "--split-strategy",
        choices=("random", "reduced_formula_group", "chemical_system"),
        default="random",
    )
    parser.add_argument("--split-file", default=None)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--eval-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--loss", choices=("mae", "mse"), default="mae")
    parser.add_argument(
        "--scheduler", choices=("onecycle", "multistep"), default="onecycle"
    )
    parser.add_argument("--warmup", type=float, default=0.01)
    parser.add_argument("--lr-milestones", default="100,150")
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-num-nbr", type=int, default=12)
    parser.add_argument("--radius", type=float, default=8.0)
    parser.add_argument("--dmin", type=float, default=0.0)
    parser.add_argument("--distance-step", type=float, default=0.2)
    parser.add_argument("--cache-size", type=int, default=4096)
    parser.add_argument("--jarvis-cache-dir", default=None)
    parser.add_argument("--precompute-only", action="store_true")
    parser.add_argument("--precompute-workers", type=int, default=8)
    parser.add_argument("--atom-fea-len", type=int, default=64)
    parser.add_argument("--n-conv", type=int, default=3)
    parser.add_argument("--h-fea-len", type=int, default=128)
    parser.add_argument("--n-hidden", type=int, default=1)
    parser.add_argument(
        "--property-head",
        choices=("legacy", "composition_residual"),
        default="legacy",
    )
    parser.add_argument(
        "--cgcnn-head-order",
        choices=("current", "official"),
        default="current",
        help=(
            "current preserves earlier cgcnn_LGC results; official adds the "
            "pre-linear Softplus used by txie-93/cgcnn"
        ),
    )
    parser.add_argument("--virtual-num-nodes", type=int, default=8)
    parser.add_argument("--virtual-hidden-dim", type=int, default=None)
    parser.add_argument("--virtual-num-heads", type=int, default=4)
    parser.add_argument("--virtual-basis-dim", type=int, default=16)
    parser.add_argument("--virtual-dropout", type=float, default=0.1)
    parser.add_argument(
        "--virtual-mix-slots", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--max-formula-tokens", type=int, default=100)
    parser.add_argument("--composition-num-layers", type=int, default=2)
    parser.add_argument("--composition-num-heads", type=int, default=4)
    parser.add_argument("--composition-dropout", type=float, default=0.1)
    parser.add_argument(
        "--reduce-formula-tokens", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--use-element-context", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--use-fourier-element-projector",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--element-kan-harmonics", type=int, default=1)
    parser.add_argument("--element-kan-hidden-dim", type=int, default=96)
    parser.add_argument("--element-kan-dropout", type=float, default=0.0)
    return parser.parse_args()


def select_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def split_indices(dataset, args):
    id_to_index = {sample_id: index for index, sample_id in enumerate(dataset.ids)}
    if len(id_to_index) != len(dataset):
        raise ValueError("dataset ids must be unique")
    if args.split_file:
        with open(args.split_file, "r", encoding="utf-8") as handle:
            saved = json.load(handle)
        split = {}
        for split_name in ("train", "validation", "test"):
            ids = saved.get(split_name)
            if not isinstance(ids, list):
                raise ValueError(f"split file is missing list '{split_name}'")
            missing = [sample_id for sample_id in ids if sample_id not in id_to_index]
            if missing:
                raise ValueError(
                    f"split contains ids absent from dataset: {missing[:5]}"
                )
            split[split_name] = [id_to_index[sample_id] for sample_id in ids]
    else:
        ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
        if any(value <= 0 for value in ratios) or abs(sum(ratios) - 1.0) > 1.0e-8:
            raise ValueError("train/validation/test ratios must be positive and sum to 1")
        rng = random.Random(args.split_seed)
        if args.split_strategy == "random":
            indices = list(range(len(dataset)))
            rng.shuffle(indices)
            n_validation = int(len(indices) * args.val_ratio)
            n_test = int(len(indices) * args.test_ratio)
            n_train = len(indices) - n_validation - n_test
            split = {
                "train": indices[:n_train],
                "validation": indices[n_train : n_train + n_validation],
                "test": indices[n_train + n_validation :],
            }
        else:
            if not hasattr(dataset, "group_key"):
                raise ValueError(
                    f"{args.split_strategy} is only available for JARVIS JSON"
                )
            groups = defaultdict(list)
            for index in range(len(dataset)):
                groups[dataset.group_key(index, args.split_strategy)].append(index)
            grouped_indices = list(groups.values())
            rng.shuffle(grouped_indices)
            n_validation = int(len(dataset) * args.val_ratio)
            n_test = int(len(dataset) * args.test_ratio)
            split = {"train": [], "validation": [], "test": []}
            for group_indices in grouped_indices:
                if len(split["test"]) < n_test:
                    split["test"].extend(group_indices)
                elif len(split["validation"]) < n_validation:
                    split["validation"].extend(group_indices)
                else:
                    split["train"].extend(group_indices)
            rng.shuffle(split["train"])
            rng.shuffle(split["validation"])
            rng.shuffle(split["test"])
    flattened = sum((split[name] for name in ("train", "validation", "test")), [])
    if len(flattened) != len(set(flattened)):
        raise ValueError("train/validation/test splits overlap")
    if any(not split[name] for name in split):
        raise ValueError("each split must contain at least one sample")
    return split


def split_payload(dataset, split, args):
    return {
        "split_seed": args.split_seed,
        "split_strategy": args.split_strategy,
        "train": [dataset.ids[index] for index in split["train"]],
        "validation": [dataset.ids[index] for index in split["validation"]],
        "test": [dataset.ids[index] for index in split["test"]],
    }


def move_batch(inputs, targets, device):
    (
        atom_fea,
        nbr_fea,
        nbr_idx,
        crystal_idx,
        positions,
        atomic_numbers,
        formula_token_ids,
        formula_padding_mask,
        reduced_formula_token_ids,
        reduced_formula_padding_mask,
    ) = inputs
    moved = (
        atom_fea.to(device, non_blocking=True),
        nbr_fea.to(device, non_blocking=True),
        nbr_idx.to(device, non_blocking=True),
        [indices.to(device, non_blocking=True) for indices in crystal_idx],
        positions.to(device, non_blocking=True),
        atomic_numbers.to(device, non_blocking=True),
        formula_token_ids.to(device, non_blocking=True),
        formula_padding_mask.to(device, non_blocking=True),
        reduced_formula_token_ids.to(device, non_blocking=True),
        reduced_formula_padding_mask.to(device, non_blocking=True),
    )
    return moved, targets.to(device, non_blocking=True)


def train_epoch(
    model, loader, optimizer, criterion, normalizer, device, batch_scheduler=None
):
    model.train()
    total_loss = 0.0
    total_samples = 0
    for inputs, targets, _ in loader:
        inputs, targets = move_batch(inputs, targets, device)
        optimizer.zero_grad(set_to_none=True)
        predictions = model(*inputs)
        loss = criterion(predictions, normalizer.norm(targets))
        loss.backward()
        optimizer.step()
        if batch_scheduler is not None:
            batch_scheduler.step()
        batch_size = targets.shape[0]
        total_loss += float(loss.detach()) * batch_size
        total_samples += batch_size
    return total_loss / total_samples


@torch.no_grad()
def evaluate(model, loader, normalizer, device, include_predictions=False):
    model.eval()
    total_absolute_error = 0.0
    total_samples = 0
    records = []
    for inputs, targets, sample_ids in loader:
        inputs, targets = move_batch(inputs, targets, device)
        predictions = normalizer.denorm(model(*inputs))
        total_absolute_error += float(torch.abs(predictions - targets).sum())
        total_samples += targets.shape[0]
        if include_predictions:
            records.extend(
                {
                    "id": sample_id,
                    "target": float(target),
                    "prediction": float(prediction),
                }
                for sample_id, target, prediction in zip(
                    sample_ids, targets.cpu(), predictions.cpu()
                )
            )
    return total_absolute_error / total_samples, records


def make_model(dataset, args):
    return CrystalGraphConvNet(
        orig_atom_fea_len=dataset.atom_feature_length,
        nbr_fea_len=dataset.neighbor_feature_length,
        atom_fea_len=args.atom_fea_len,
        n_conv=args.n_conv,
        h_fea_len=args.h_fea_len,
        n_h=args.n_hidden,
        framework=args.framework,
        property_head=args.property_head,
        cgcnn_head_order=args.cgcnn_head_order,
        virtual_num_nodes=args.virtual_num_nodes,
        virtual_hidden_dim=args.virtual_hidden_dim,
        virtual_num_heads=args.virtual_num_heads,
        virtual_basis_dim=args.virtual_basis_dim,
        virtual_dropout=args.virtual_dropout,
        virtual_mix_slots=args.virtual_mix_slots,
        max_formula_tokens=args.max_formula_tokens,
        composition_num_layers=args.composition_num_layers,
        composition_num_heads=args.composition_num_heads,
        composition_dropout=args.composition_dropout,
        reduce_formula_tokens=args.reduce_formula_tokens,
        use_element_context=args.use_element_context,
        use_fourier_element_projector=args.use_fourier_element_projector,
        element_kan_harmonics=args.element_kan_harmonics,
        element_kan_hidden_dim=args.element_kan_hidden_dim,
        element_kan_dropout=args.element_kan_dropout,
        distance_dmin=args.dmin,
        distance_dmax=args.radius,
        distance_step=args.distance_step,
    )


def make_dataset(args):
    dataset_format = args.dataset_format
    if dataset_format == "auto":
        dataset_format = (
            "jarvis_json" if Path(args.data_root).is_file() else "cif"
        )
    if dataset_format == "jarvis_json":
        return JarvisJSONData(
            args.data_root,
            target=args.target,
            max_num_nbr=args.max_num_nbr,
            radius=args.radius,
            dmin=args.dmin,
            step=args.distance_step,
            cache_dir=args.jarvis_cache_dir,
            memory_cache_size=args.cache_size,
        )
    return CIFData(
        args.data_root,
        max_num_nbr=args.max_num_nbr,
        radius=args.radius,
        dmin=args.dmin,
        step=args.distance_step,
        cache_size=args.cache_size,
    )


def precompute_dataset(dataset, workers):
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=max(0, workers),
        persistent_workers=workers > 0,
    )
    total = len(dataset)
    for completed, _ in enumerate(loader, start=1):
        if completed == 1 or completed % 1000 == 0 or completed == total:
            print(f"precompute={completed}/{total}", flush=True)


def make_loader(dataset, indices, args, shuffle, generator=None, workers=None):
    workers = args.workers if workers is None else max(0, int(workers))
    loader_kwargs = {}
    if workers > 0:
        loader_kwargs.update(
            persistent_workers=True,
            prefetch_factor=max(1, args.prefetch_factor),
        )
    return DataLoader(
        Subset(dataset, indices),
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate_pool,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
        **loader_kwargs,
    )


def main():
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("WANDB_DISABLED", "true")
    os.environ.setdefault("WANDB_SILENT", "true")
    args = parse_args()
    seed_everything(args.seed)
    device = select_device(args.device)

    dataset = make_dataset(args)
    if args.precompute_only:
        precompute_dataset(dataset, args.precompute_workers)
        print(f"precompute complete: {len(dataset)} graphs")
        return
    run_dir = Path(args.results_dir) / args.name / str(args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    split = split_indices(dataset, args)
    atomic_write_json(run_dir / "split.json", split_payload(dataset, split, args))
    all_targets = dataset.targets
    normalizer = Normalizer([all_targets[index] for index in split["train"]])
    model = make_model(dataset, args).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    config = vars(args).copy()
    config.update(
        {
            "device_resolved": str(device),
            "parameter_count": parameter_count,
            "normalizer": normalizer.state_dict(),
            "split_sizes": {name: len(values) for name, values in split.items()},
        }
    )
    atomic_write_json(run_dir / "config.json", config)

    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = make_loader(
        dataset, split["train"], args, shuffle=True, generator=train_generator
    )
    validation_loader = make_loader(
        dataset,
        split["validation"],
        args,
        shuffle=False,
        workers=args.eval_workers,
    )
    test_loader = make_loader(
        dataset, split["test"], args, shuffle=False, workers=args.eval_workers
    )
    if args.optimizer == "sgd":
        optimizer = SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
    milestones = [
        int(value) for value in args.lr_milestones.split(",") if value.strip()
    ]
    if args.scheduler == "onecycle":
        scheduler = OneCycleLR(
            optimizer,
            max_lr=args.lr,
            # Match the LGCNet scheduler budget exactly. LGCNet reserves one
            # extra scheduler step per epoch even though batch_accumulation=1
            # advances it only after optimizer updates.
            total_steps=args.epochs * (len(train_loader) + 1),
            pct_start=args.warmup,
        )
    else:
        scheduler = MultiStepLR(
            optimizer, milestones=milestones, gamma=args.lr_gamma
        )
    criterion = nn.L1Loss() if args.loss == "mae" else nn.MSELoss()
    best_validation_mae = float("inf")
    best_epoch = 0
    start_time = time.time()

    print(
        f"framework={args.framework} device={device} parameters={parameter_count:,} "
        f"split={len(split['train'])}/{len(split['validation'])}/{len(split['test'])}"
    )
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            normalizer,
            device,
            batch_scheduler=scheduler if args.scheduler == "onecycle" else None,
        )
        validation_mae, _ = evaluate(
            model, validation_loader, normalizer, device
        )
        if args.scheduler == "multistep":
            scheduler.step()
        if validation_mae < best_validation_mae:
            best_validation_mae = validation_mae
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "normalizer": normalizer.state_dict(),
                    "config": config,
                },
                run_dir / "best.pt",
            )
        print(
            f"epoch={epoch:04d} train_{args.loss}={loss:.6f} "
            f"validation_mae={validation_mae:.6f} best={best_validation_mae:.6f}"
        )

    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_mae, predictions = evaluate(
        model, test_loader, normalizer, device, include_predictions=True
    )
    test_dir = run_dir / "test"
    test_dir.mkdir(exist_ok=True)
    with open(test_dir / "predictions.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("id", "target", "prediction"))
        writer.writeheader()
        writer.writerows(predictions)
    stats = {
        "target": args.target,
        "framework": args.framework,
        "property_head": args.property_head,
        "cgcnn_head_order": args.cgcnn_head_order,
        "optimizer": args.optimizer,
        "split_strategy": args.split_strategy,
        "split_seed": args.split_seed,
        "mae": test_mae,
        "n_samples": len(split["test"]),
        "best_validation_mae": best_validation_mae,
        "best_epoch": best_epoch,
        "parameter_count": parameter_count,
        "elapsed_seconds": time.time() - start_time,
    }
    atomic_write_json(test_dir / "stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
