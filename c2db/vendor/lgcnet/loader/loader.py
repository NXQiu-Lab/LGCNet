# Copyright Universitat Politècnica de Catalunya 2024 https://imatge.upc.edu
# Distributed under the MIT License.
# (See accompanying file README.md file or copy at http://opensource.org/licenses/MIT)

import torch
from dataset.datasetADP import DatasetADP
from dataset.figshare_dataset import Figshare_Dataset, _structure_from_entry
from dataset.utils import compute_knn
from torch_geometric.graphgym.config import cfg
from torch_geometric.loader import DataLoader
import random
import os.path as osp
import numpy as np
import json
import math
import logging
import os
from collections import Counter, defaultdict
from functools import reduce
from jarvis.core.specie import get_node_attributes


def is_valid_scalar_target(value):
    if value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def load_json_dataset(json_path, target_key, temperature_key=None):
    """
    Load dataset from local JSON file.
    
    Args:
        json_path: Path to JSON file
        target_key: Key name for target property in JSON
        temperature_key: Optional required scalar temperature field
    
    Returns:
        List of data entries and corresponding targets
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    dat = []
    all_targets = []
    
    skipped_temperature = 0
    for entry in data:
        if target_key not in entry:
            continue

        if temperature_key is not None and (
            temperature_key not in entry
            or not is_valid_scalar_target(entry[temperature_key])
        ):
            skipped_temperature += 1
            continue
        
        target_value = entry[target_key]
        
        if isinstance(target_value, list):
            all_targets.append(torch.tensor(target_value))
            dat.append(entry)
        elif is_valid_scalar_target(target_value):
            dat.append(entry)
            all_targets.append(target_value)
    
    if skipped_temperature:
        logging.warning(
            "Skipped %d rows with missing/invalid temperature field %r",
            skipped_temperature,
            temperature_key,
        )
    return dat, all_targets


def _material_identifier(entry):
    for key in ("jid", "material_id", "task_id", "id"):
        value = entry.get(key)
        if value is not None and str(value).strip():
            return str(value)
    raise KeyError(
        "material_id_group requires one of: jid, material_id, task_id, id"
    )


def _atomic_numbers_from_entry(entry):
    structure = _structure_from_entry(entry)
    atomic_numbers = []
    for symbol in structure.elements:
        value = get_node_attributes(symbol, atom_features="atomic_number")
        if isinstance(value, (list, tuple)):
            value = value[0]
        atomic_numbers.append(int(value))
    return atomic_numbers


def _composition_counts_key(atomic_numbers, reduce_formula=False):
    counts = Counter(int(number) for number in atomic_numbers)
    if reduce_formula and counts:
        divisor = reduce(math.gcd, counts.values())
        counts = Counter({number: count // divisor for number, count in counts.items()})
    return tuple(sorted(counts.items()))


def _split_group_key(entry, split_strategy):
    if split_strategy == "material_id_group":
        return _material_identifier(entry)
    atomic_numbers = _atomic_numbers_from_entry(entry)
    if split_strategy == "reduced_formula_group":
        return _composition_counts_key(atomic_numbers, reduce_formula=True)
    if split_strategy == "chemical_system":
        return tuple(sorted(set(int(number) for number in atomic_numbers)))
    raise ValueError(f"Unsupported group split strategy: {split_strategy}")


def _prediction_metadata(entry, temperature_key=None):
    atomic_numbers = _atomic_numbers_from_entry(entry)
    reduced_formula = _composition_counts_key(atomic_numbers, reduce_formula=True)
    chemical_system = sorted(set(int(number) for number in atomic_numbers))
    sample_id = next(
        (
            entry[key]
            for key in ("jid", "material_id", "task_id", "id")
            if key in entry and entry[key] is not None
        ),
        "",
    )
    metadata = {
        "sample_id": str(sample_id),
        "reduced_formula": "|".join(f"{number}:{count}" for number, count in reduced_formula),
        "chemical_system": "-".join(str(number) for number in chemical_system),
        "num_elements": len(chemical_system),
        "num_atoms": len(atomic_numbers),
    }
    if temperature_key is not None:
        metadata["temperature"] = float(entry[temperature_key])
    return metadata


def compute_temperature_stats(entries, temperature_key):
    temperatures = np.asarray(
        [float(entry[temperature_key]) for entry in entries],
        dtype=np.float64,
    )
    if temperatures.size == 0:
        raise ValueError("Cannot compute temperature statistics from an empty split")
    mean = float(temperatures.mean())
    std = float(temperatures.std())
    if not math.isfinite(mean) or not math.isfinite(std):
        raise ValueError("Temperature statistics must be finite")
    if std < 1e-12:
        logging.warning(
            "Training temperatures are constant; using temperature std=1.0"
        )
        std = 1.0
    return mean, std


def _write_temperature_audit(
    temperature_key,
    temperature_mean,
    temperature_std,
    standardize_temperature,
):
    audit = {
        "temperature_key": temperature_key,
        "standardized": bool(standardize_temperature),
        "train_temperature_mean": temperature_mean,
        "train_temperature_std": temperature_std,
    }
    logging.info("Temperature audit: %s", audit)
    run_dir = getattr(cfg, "run_dir", "")
    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        with open(osp.join(run_dir, "temperature_stats.json"), "w") as f:
            json.dump(audit, f, indent=2)


def _split_overlap_rate(test_keys, train_keys):
    if not test_keys:
        return 0.0
    train_key_set = set(train_keys)
    return sum(1 for key in test_keys if key in train_key_set) / len(test_keys)


def _write_split_audit(split_strategy, ids_train, ids_val, ids_test, group_keys):
    train_keys = [group_keys[i] for i in ids_train] if group_keys else []
    val_keys = [group_keys[i] for i in ids_val] if group_keys else []
    test_keys = [group_keys[i] for i in ids_test] if group_keys else []
    audit = {
        "split_strategy": split_strategy,
        "num_train": len(ids_train),
        "num_val": len(ids_val),
        "num_test": len(ids_test),
        "unique_train_groups": len(set(train_keys)),
        "unique_val_groups": len(set(val_keys)),
        "unique_test_groups": len(set(test_keys)),
        "val_group_overlap_with_train": _split_overlap_rate(val_keys, train_keys),
        "test_group_overlap_with_train": _split_overlap_rate(test_keys, train_keys),
    }
    logging.info("Split audit: %s", audit)
    run_dir = getattr(cfg, "run_dir", "")
    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        with open(osp.join(run_dir, "split_audit.json"), "w") as f:
            json.dump(audit, f, indent=2)


def create_loader():
    """
    Create data loader object

    Returns: List of PyTorch data loaders

    """
    if cfg.dataset.name == "ADP":
        refcodes = ["dataset/csv/train_files.csv", "dataset/csv/val_files.csv", "dataset/csv/test_files.csv"]
        if cfg.model in ["icomformer", "ecomformer"]:
            assert cfg.max_neighbours is not None, "max_neighbours are needed for e/iComformer"
            cfg.dataset_path = compute_knn(cfg.max_neighbours, cfg.radius, cfg.dataset_path, refcodes)

        optimize_cell = True if cfg.model == "icomformer" else False
        dataset_train, dataset_val, dataset_test = (DatasetADP(root=osp.join(cfg.dataset_path, "data/"), file_names=refcodes[0], hydrogens=cfg.use_H, standarize_temp = cfg.standarize_temp, augment=cfg.augment, optimize_cell=optimize_cell),
                                                    DatasetADP(root=osp.join(cfg.dataset_path, "data/"), file_names=refcodes[1], hydrogens=cfg.use_H, standarize_temp = cfg.standarize_temp, optimize_cell=optimize_cell),
                                                    DatasetADP(root=osp.join(cfg.dataset_path, "data/"), file_names=refcodes[2], hydrogens=cfg.use_H, standarize_temp = cfg.standarize_temp, optimize_cell=optimize_cell) 
                                                )
    elif cfg.dataset.name in {"estm", "jarvis", "megnet", "jarvis_local", "mp"}:
        seed = int(getattr(cfg, "split_seed", 123))  # PotNet uses seed=123 for the comparative table
        target = cfg.figshare_target
        split_strategy = getattr(cfg, "split_strategy", "random")
        val_prediction_metadata = None
        test_prediction_metadata = None
        temperature_key = None
        temperature_mean = None
        temperature_std = None
        standardize_temperature = False
        
        # Local JSON entries may contain JARVIS atoms dicts or MP CIF strings.
        if cfg.dataset.name in {"estm", "jarvis_local", "jarvis", "mp"}:
            if not osp.isfile(cfg.dataset_path):
                raise FileNotFoundError(
                    f"JSON dataset file not found: {cfg.dataset_path}. "
                    "Please provide path to local JSON file."
                )
            
            # Extract directory path from JSON file path for dataset root
            json_file_path = cfg.dataset_path
            dataset_root = osp.dirname(json_file_path)
            
            use_temperature = bool(getattr(cfg, "use_temp", False))
            temperature_key = (
                str(getattr(cfg, "temperature_key", "Temperature"))
                if use_temperature
                else None
            )
            dat, all_targets = load_json_dataset(
                json_file_path,
                target,
                temperature_key=temperature_key,
            )
            
            if split_strategy == "random":
                ids_train, ids_val, ids_test = create_train_val_test(dat, seed=seed)
                group_keys = None
            elif split_strategy in {
                "material_id_group",
                "reduced_formula_group",
                "chemical_system",
            }:
                group_keys = [_split_group_key(entry, split_strategy) for entry in dat]
                if split_strategy == "material_id_group":
                    ids_train, ids_val, ids_test = (
                        create_material_group_train_val_test(
                            group_keys,
                            seed=seed,
                        )
                    )
                else:
                    ids_train, ids_val, ids_test = create_group_train_val_test(
                        group_keys,
                        seed=seed,
                    )
            else:
                raise ValueError(
                    "split_strategy must be one of: random, "
                    "material_id_group, reduced_formula_group, chemical_system"
                )
            _write_split_audit(split_strategy, ids_train, ids_val, ids_test, group_keys)
            dat_train = [dat[i] for i in ids_train]
            dat_val = [dat[i] for i in ids_val]
            dat_test = [dat[i] for i in ids_test]
            targets_train = [all_targets[i] for i in ids_train]
            targets_val = [all_targets[i] for i in ids_val]
            targets_test = [all_targets[i] for i in ids_test]
            val_prediction_metadata = [
                _prediction_metadata(entry, temperature_key=temperature_key)
                for entry in dat_val
            ]
            test_prediction_metadata = [
                _prediction_metadata(entry, temperature_key=temperature_key)
                for entry in dat_test
            ]

            if temperature_key is not None:
                standardize_temperature = bool(
                    getattr(cfg, "standarize_temp", True)
                )
                temperature_mean, temperature_std = compute_temperature_stats(
                    dat_train,
                    temperature_key,
                )
                _write_temperature_audit(
                    temperature_key,
                    temperature_mean,
                    temperature_std,
                    standardize_temperature,
                )
            
            dataset_name = cfg.dataset.name
            dataset_root_path = dataset_root
        elif cfg.dataset.name == "megnet":
            if bool(getattr(cfg, "use_temp", False)):
                raise ValueError("Temperature input is not supported for megnet pickle files")
            if split_strategy != "random":
                raise ValueError(
                    f"split_strategy={split_strategy} is only supported for JSON datasets, "
                    "not pre-split megnet pickle files"
                )
            # Load from local pickle files (megnet bulk/shear modulus)
            import pickle as pk
            
            target = cfg.figshare_target
            dataset_root = cfg.dataset_path
            
            if cfg.figshare_target == "bulk modulus":
                pkl_files = {
                    "train": osp.join(dataset_root, "bulk_megnet_train.pkl"),
                    "val": osp.join(dataset_root, "bulk_megnet_val.pkl"),
                    "test": osp.join(dataset_root, "bulk_megnet_test.pkl")
                }
            elif cfg.figshare_target == "shear modulus":
                pkl_files = {
                    "train": osp.join(dataset_root, "shear_megnet_train.pkl"),
                    "val": osp.join(dataset_root, "shear_megnet_val.pkl"),
                    "test": osp.join(dataset_root, "shear_megnet_test.pkl")
                }
            else:
                raise ValueError(f"megnet dataset only supports 'bulk modulus' and 'shear modulus' targets, got '{cfg.figshare_target}'")
            
            # Load pickle files
            try:
                data_train = pk.load(open(pkl_files["train"], "rb"))
                data_val = pk.load(open(pkl_files["val"], "rb"))
                data_test = pk.load(open(pkl_files["test"], "rb"))
            except FileNotFoundError as e:
                raise FileNotFoundError(
                    f"Dataset file not found: {e}. "
                    f"Please ensure the pickle files are in {dataset_root}"
                )
            
            # Extract data and targets (pickle files already contain train/val/test splits)
            targets_train = []
            dat_train = []
            targets_val = []
            dat_val = []
            targets_test = []
            dat_test = []
            
            for split_data, split_datalist, split_targets in zip(
                [data_train, data_val, data_test],
                [dat_train, dat_val, dat_test],
                [targets_train, targets_val, targets_test]
            ):
                for i in split_data:
                    if is_valid_scalar_target(i[target]):
                        split_datalist.append(i)
                        split_targets.append(i[target])
            
            dataset_name = "megnet"
            dataset_root_path = dataset_root
        
        radius = cfg.radius
        split_suffix = "" if split_strategy == "random" else "_" + split_strategy
        prefix = dataset_name + "_" + str(radius) + "_" + str(cfg.max_neighbours) + "_" + target + "_" + str(seed) + split_suffix
        
        dataset_kwargs = {
            "root": dataset_root_path,
            "radius": radius,
            "max_neigh": cfg.max_neighbours,
        }
        if temperature_key is not None:
            dataset_kwargs.update(
                temperature_key=temperature_key,
                temperature_mean=temperature_mean,
                temperature_std=temperature_std,
                standardize_temperature=standardize_temperature,
            )
        dataset_train = Figshare_Dataset(data=dat_train, targets=targets_train, name=prefix+"_train", **dataset_kwargs)
        dataset_val = Figshare_Dataset(data=dat_val, targets=targets_val, name=prefix+"_val", **dataset_kwargs)
        dataset_test = Figshare_Dataset(data=dat_test, targets=targets_test, name=prefix+"_test", **dataset_kwargs)
        if val_prediction_metadata is not None:
            dataset_val.prediction_metadata = val_prediction_metadata
        if test_prediction_metadata is not None:
            dataset_test.prediction_metadata = test_prediction_metadata
    else:
        raise Exception("Dataset not implemented")
    
    def loader_kwargs(num_workers, persistent_workers):
        num_workers = max(0, int(num_workers))
        kwargs = {
            "num_workers": num_workers,
            "pin_memory": True,
        }
        if num_workers > 0:
            kwargs["persistent_workers"] = persistent_workers
            kwargs["prefetch_factor"] = max(1, int(getattr(cfg, "prefetch_factor", 2)))
        return kwargs

    train_workers = max(0, int(getattr(cfg, "workers", 0)))
    eval_workers = max(0, int(getattr(cfg, "eval_workers", 0)))
    loaders = [
        DataLoader(
            dataset_train,
            batch_size=cfg.batch,
            shuffle=True,
            **loader_kwargs(train_workers, persistent_workers=train_workers > 0),
        ),
        DataLoader(
            dataset_val,
            batch_size=cfg.batch,
            shuffle=False,
            **loader_kwargs(eval_workers, persistent_workers=False),
        ),
        DataLoader(
            dataset_test,
            batch_size=cfg.batch,
            shuffle=False,
            **loader_kwargs(eval_workers, persistent_workers=False),
        )
    ]
    
    return loaders



def create_train_val_test(data, val_ratio=0.1, test_ratio=0.1, seed=123):
    ids = list(np.arange(len(data)))
    n = len(data)
    n_val = int(n * val_ratio)
    n_test = int(n * test_ratio)
    n_train = n - n_val - n_test
    random.seed(seed)
    random.shuffle(ids)
    ids_train = ids[:n_train]
    ids_val = ids[-(n_val + n_test): -n_test]
    ids_test = ids[-n_test:]
    return ids_train, ids_val, ids_test


def create_group_train_val_test(group_keys, val_ratio=0.1, test_ratio=0.1, seed=123):
    groups = defaultdict(list)
    for idx, key in enumerate(group_keys):
        groups[key].append(idx)

    grouped_ids = list(groups.values())
    random.seed(seed)
    random.shuffle(grouped_ids)

    n = len(group_keys)
    n_val_target = int(n * val_ratio)
    n_test_target = int(n * test_ratio)

    ids_test = []
    ids_val = []
    ids_train = []

    for ids in grouped_ids:
        if len(ids_test) < n_test_target:
            ids_test.extend(ids)
        elif len(ids_val) < n_val_target:
            ids_val.extend(ids)
        else:
            ids_train.extend(ids)

    random.shuffle(ids_train)
    random.shuffle(ids_val)
    random.shuffle(ids_test)
    return ids_train, ids_val, ids_test


def _select_group_subset(grouped_ids, num_groups, target_rows):
    """Select exactly num_groups with a total size nearest target_rows."""
    if num_groups == 0:
        return [], list(grouped_ids)

    # Dynamic programming is cheap here (ESTM has 82 materials and 659 rows)
    # and avoids a test fold dominated by whichever large material is shuffled
    # first. The incoming group order is already seeded, so ties remain
    # deterministic for a given split seed.
    states = {(0, 0): ()}
    for group_index, ids in enumerate(grouped_ids):
        previous_states = list(states.items())
        for (count, row_count), selected in previous_states:
            if count >= num_groups:
                continue
            key = (count + 1, row_count + len(ids))
            if key not in states:
                states[key] = selected + (group_index,)

    candidates = [key for key in states if key[0] == num_groups]
    if not candidates:
        raise ValueError(
            f"Cannot select {num_groups} groups from {len(grouped_ids)} groups"
        )
    best_key = min(candidates, key=lambda key: abs(key[1] - target_rows))
    selected_indices = set(states[best_key])
    selected_groups = [
        ids for index, ids in enumerate(grouped_ids) if index in selected_indices
    ]
    remaining_groups = [
        ids for index, ids in enumerate(grouped_ids) if index not in selected_indices
    ]
    return selected_groups, remaining_groups


def create_material_group_train_val_test(
    group_keys,
    val_ratio=0.1,
    test_ratio=0.1,
    seed=123,
):
    """Split material groups while balancing both group and row counts."""
    groups = defaultdict(list)
    for idx, key in enumerate(group_keys):
        groups[key].append(idx)

    grouped_ids = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(grouped_ids)

    num_groups = len(grouped_ids)
    num_val_groups = max(1, int(num_groups * val_ratio)) if val_ratio > 0 else 0
    num_test_groups = max(1, int(num_groups * test_ratio)) if test_ratio > 0 else 0
    if num_val_groups + num_test_groups >= num_groups:
        raise ValueError(
            "Not enough material groups for non-empty train/validation/test splits"
        )

    num_rows = len(group_keys)
    test_groups, remaining_groups = _select_group_subset(
        grouped_ids,
        num_test_groups,
        round(num_rows * test_ratio),
    )
    val_groups, train_groups = _select_group_subset(
        remaining_groups,
        num_val_groups,
        round(num_rows * val_ratio),
    )

    ids_train = [idx for ids in train_groups for idx in ids]
    ids_val = [idx for ids in val_groups for idx in ids]
    ids_test = [idx for ids in test_groups for idx in ids]
    rng.shuffle(ids_train)
    rng.shuffle(ids_val)
    rng.shuffle(ids_test)
    return ids_train, ids_val, ids_test
