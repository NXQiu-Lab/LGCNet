

import torch
from dataset.figshare_dataset import Figshare_Dataset
from dataset.utils import compute_knn
from torch_geometric.graphgym.config import cfg
from torch_geometric.loader import DataLoader
import random
import os.path as osp
import numpy as np

def create_loader():
    """
    Create data loader object

    Returns: List of PyTorch data loaders

    """
    if cfg.dataset.name == "jarvis" or cfg.dataset.name=="megnet":
        from jarvis.db.figshare import data as jdata
        from dataset.figshare_dataset import Figshare_Dataset
        import math
        import pandas as pd


        if cfg.dataset.name == "jarvis":
            cfg.dataset.name = "dft_3d_2021"

        seed = 123 #PotNet uses seed=123 for the comparative table
        target = cfg.figshare_target
        if cfg.figshare_target in ["shear modulus", "bulk modulus"] and cfg.dataset.name == "megnet":
            import pickle as pk
            target = cfg.figshare_target
            if cfg.figshare_target == "bulk modulus":
                try:
                    data_train = pk.load(open("./dataset/megnet/bulk_megnet_train.pkl", "rb"))
                    data_val = pk.load(open("./dataset/megnet/bulk_megnet_val.pkl", "rb"))
                    data_test = pk.load(open("./dataset/megnet/bulk_megnet_test.pkl", "rb"))
                except:
                    raise Exception("Bulk modulus dataset not found, please download it from https://figshare.com/projects/Bulk_and_shear_datasets/165430")
            elif cfg.figshare_target == "shear modulus":
                try:
                    data_train = pk.load(open("./dataset/megnet/shear_megnet_train.pkl", "rb"))
                    data_val = pk.load(open("./dataset/megnet/shear_megnet_val.pkl", "rb"))
                    data_test = pk.load(open("./dataset/megnet/shear_megnet_test.pkl", "rb"))
                except:
                    raise Exception("Shear modulus dataset not found, please download it from https://figshare.com/projects/Bulk_and_shear_datasets/165430")
            
            targets_train = []
            dat_train = []
            targets_val = []
            dat_val = []
            targets_test = []
            dat_test = []
            for split, datalist, targets in zip([data_train, data_val, data_test], 
                                            [dat_train, dat_val, dat_test],
                                            [targets_train, targets_val, targets_test]):
                for i in split:
                    if (
                        i[target] is not None
                        and i[target] != "na"
                        and not math.isnan(i[target])
                    ):
                        datalist.append(i)
                        targets.append(i[target])
            
        else:
            data = jdata(cfg.dataset.name)
            dat = []
            all_targets = []
            for i in data:
                if isinstance(i[target], list):
                    all_targets.append(torch.tensor(i[target]))
                    dat.append(i)

                elif (
                        i[target] is not None
                        and i[target] != "na"
                        and not math.isnan(i[target])
                ):
                    dat.append(i)
                    all_targets.append(i[target])
            
            ids_train, ids_val, ids_test = create_train_val_test(dat, seed=seed) 
            dat_train = [dat[i] for i in ids_train]
            dat_val = [dat[i] for i in ids_val]
            dat_test = [dat[i] for i in ids_test]
            targets_train = [all_targets[i] for i in ids_train]
            targets_val = [all_targets[i] for i in ids_val]
            targets_test = [all_targets[i] for i in ids_test]
        
        radius = cfg.radius
        prefix = cfg.dataset.name+"_"+str(radius)+"_"+target+"_"+str(seed)
        dataset_train = Figshare_Dataset(root=cfg.dataset_path, data=dat_train, targets=targets_train, radius=radius, name=prefix+"_train")
        dataset_val = Figshare_Dataset(root=cfg.dataset_path, data=dat_val, targets=targets_val, radius=radius, name=prefix+"_val")
        dataset_test = Figshare_Dataset(root=cfg.dataset_path, data=dat_test, targets=targets_test, radius=radius, name=prefix+"_test")
    elif cfg.dataset.name == "matbench":
        from matbench.bench import MatbenchBenchmark
        from dataset.matbench_dataset import Matbench_Dataset
        mb = MatbenchBenchmark(subset=[cfg.figshare_target], autoload=False)
        for task in mb.tasks:
            if task.dataset_name == cfg.figshare_target:
                task.load()
                train_inputs, train_outputs = task.get_train_and_val_data(cfg.seed)
                test_inputs, test_outputs = task.get_test_data(cfg.seed, include_target=True)
                n = len(train_inputs)
                n_val = int(n * 0.1)
                random.seed(123)
                ids = list(np.arange(n))
                random.shuffle(ids)
                ids_train = ids[:n-n_val]
                ids_val = ids[-n_val:]

                val_inputs = [train_inputs[i] for i in ids_val]
                val_outputs = [train_outputs[i] for i in ids_val]
                train_inputs = [train_inputs[i] for i in ids_train]
                train_outputs = [train_outputs[i] for i in ids_train]
                
                prefix = cfg.figshare_target+"_"+str(cfg.seed)
                dataset_train = Matbench_Dataset(root=cfg.dataset_path, augment=cfg.augment, data=train_inputs, targets=train_outputs, radius=cfg.radius, name=prefix+"_train")
                dataset_val = Matbench_Dataset(root=cfg.dataset_path, data=val_inputs, targets=val_outputs, radius=cfg.radius, name=prefix+"_val")
                dataset_test = Matbench_Dataset(root=cfg.dataset_path, data=test_inputs, targets=test_outputs, radius=cfg.radius, name=prefix+"_test")

    else:
        raise Exception("Dataset not implemented")
    
    loaders = [
        DataLoader(dataset_train, batch_size=cfg.batch, persistent_workers=True,
                                  shuffle=True, num_workers=cfg.workers,
                                  pin_memory=True),
        DataLoader(dataset_val, batch_size=cfg.batch, persistent_workers=True,
                                    shuffle=False, num_workers=cfg.workers,
                                    pin_memory=True),
        DataLoader(dataset_test, batch_size=cfg.batch, persistent_workers=False,
                                    shuffle=False, num_workers=cfg.workers,
                                    pin_memory=True)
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