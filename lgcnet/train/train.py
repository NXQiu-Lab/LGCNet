# Copyright Universitat Politècnica de Catalunya 2024 https://imatge.upc.edu
# Distributed under the MIT License.
# (See accompanying file README.md file or copy at http://opensource.org/licenses/MIT)


import csv
import torch
import logging
import wandb
import time
import os
import numpy as np
import os.path as osp
from tqdm import tqdm
from torch_geometric.graphgym.config import cfg
from torch.optim.lr_scheduler import OneCycleLR
from train.metrics import compute_metrics_and_logging, compute_loss


def save_scalar_predictions(pred, true, metadata, output_path):
    pred = pred.detach().cpu().reshape(pred.shape[0], -1)
    true = true.detach().cpu().reshape(true.shape[0], -1)
    if pred.shape != true.shape or pred.shape[1] != 1:
        raise ValueError(
            "Per-sample CSV export currently supports scalar regression only; "
            f"got true={tuple(true.shape)}, pred={tuple(pred.shape)}"
        )
    if metadata is not None and len(metadata) != pred.shape[0]:
        raise ValueError(
            f"Prediction metadata length {len(metadata)} does not match {pred.shape[0]} samples"
        )

    output_dir = osp.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fieldnames = [
        "sample_index",
        "sample_id",
        "true",
        "pred",
        "abs_error",
        "reduced_formula",
        "chemical_system",
        "num_elements",
        "num_atoms",
    ]
    include_temperature = bool(metadata) and any(
        "temperature" in row for row in metadata
    )
    if include_temperature:
        fieldnames.insert(2, "temperature")
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(pred.shape[0]):
            sample_metadata = metadata[index] if metadata is not None else {}
            true_value = float(true[index, 0].item())
            pred_value = float(pred[index, 0].item())
            row = {
                "sample_index": index,
                "sample_id": sample_metadata.get("sample_id", ""),
                "true": true_value,
                "pred": pred_value,
                "abs_error": abs(pred_value - true_value),
                "reduced_formula": sample_metadata.get("reduced_formula", ""),
                "chemical_system": sample_metadata.get("chemical_system", ""),
                "num_elements": sample_metadata.get("num_elements", ""),
                "num_atoms": sample_metadata.get("num_atoms", ""),
            }
            if include_temperature:
                row["temperature"] = sample_metadata.get("temperature", "")
            writer.writerow(row)


def flatten_dict(metrics):
    """Flatten a list of train/val/test metrics into one dict to send to wandb.

    Args:
        metrics: List of Dicts with metrics

    Returns:
        A flat dictionary with names prefixed with "train/" , "val/"
    """
    prefixes = ['train', 'val']
    result = {}
    for i in range(len(metrics)):
        # Take the latest metrics.
        stats = metrics[i][-1]
        result.update({f"{prefixes[i]}/{k}": v for k, v in stats.items()})
    return result

def train(model, loaders, optimizer, loggers):
    """
    Train the model

    Args:
        model: PyTorch model
        loaders: List of PyTorch data loaders
        optimizer: PyTorch optimizer
        loggers: List of loggers

    Returns: None

    """

    
    wandb_kwargs = {"project": cfg.wandb_project, "name": cfg.name, "config": cfg}
    wandb_entity = getattr(cfg, 'wandb_entity', None)
    if wandb_entity is not None:
        wandb_kwargs["entity"] = wandb_entity
    run = wandb.init(**wandb_kwargs)

    num_splits = len(loggers)
    full_epoch_times = []
    perf = [[] for _ in range(num_splits-1)]
    ckpt_dir = osp.join(cfg.run_dir,"ckpt/")

    scheduler = OneCycleLR(optimizer, max_lr=cfg.lr, total_steps=cfg.optim.max_epoch * len(loaders[0]) // cfg.batch_accumulation + cfg.optim.max_epoch , pct_start=cfg.warmup)

    for cur_epoch in range(cfg.optim.max_epoch):
        start_time = time.perf_counter()
        
        train_epoch(
            loggers[0],
            loaders[0],
            model,
            optimizer,
            cfg.batch_accumulation,
            scheduler,
            collect_predictions=should_collect_full_metrics(cur_epoch),
        )
        perf[0].append(loggers[0].write_epoch(cur_epoch))

        eval_epoch(
            loggers[1],
            loaders[1],
            model,
            collect_predictions=should_collect_full_metrics(cur_epoch),
        )
        perf[1].append(loggers[1].write_epoch(cur_epoch))
       
        full_epoch_times.append(time.perf_counter() - start_time)    
        run.log(flatten_dict(perf), step=cur_epoch)

        
        # Log current best stats on eval epoch.     
        best_epoch = int(np.array([vp['MAE'] for vp in perf[1]]).argmin())
        
        best_train = f"train_MAE: {perf[0][best_epoch]['MAE']:.4f}"
        
        best_val = f"val_MAE: {perf[1][best_epoch]['MAE']:.4f}"

        bstats = {"best/epoch": best_epoch}
        for i, s in enumerate(['train', 'val']): 
            bstats[f"best/{s}_loss"] = perf[i][best_epoch]['loss']
            bstats[f"best/{s}_MAE"] = perf[i][best_epoch]['MAE']
        logging.info(bstats)
        run.log(bstats, step=cur_epoch)
        run.summary["full_epoch_time_avg"] = np.mean(full_epoch_times)
        run.summary["full_epoch_time_sum"] = np.sum(full_epoch_times)

        # Checkpoint the best epoch params.
        if best_epoch == cur_epoch:
            ckpt = {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }
            
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt_path = osp.join(ckpt_dir, 'best.ckpt')
            
            torch.save(ckpt, ckpt_path)
        
            logging.info(f"Best checkpoint saved at {ckpt_path}")
        

        logging.info(
            f"> Epoch {cur_epoch}: took {full_epoch_times[-1]:.1f}s "
            f"(avg {np.mean(full_epoch_times):.1f}s) | "
            f"Best so far: epoch {best_epoch}\t"
            f"train_loss: {perf[0][best_epoch]['loss']:.4f} {best_train}\t"
            f"val_loss: {perf[1][best_epoch]['loss']:.4f} {best_val}\t"
        )
    
    
    ckpt = torch.load(ckpt_path)
    model.load_state_dict(ckpt["model_state"])
    
    eval_epoch(loggers[-1], loaders[-1], model, test_metrics=True, collect_predictions=True)
    
    perf_test = loggers[-1].write_epoch(best_epoch)
    best_test = f"test_MAE: {perf_test['MAE']:.4f}"
    run.log({f"test/{k}": v for k, v in perf_test.items()})
    bstats[f"best/test_loss"] = perf_test['loss']
    bstats[f"best/test_MAE"] = perf_test['MAE']
    logging.info(bstats)
    run.log(bstats)

    logging.info(
                f"> Epoch {cur_epoch}: took {full_epoch_times[-1]:.1f}s "
                f"(avg {np.mean(full_epoch_times):.1f}s) | "
                f"Best so far: epoch {best_epoch}\t"
                f"train_loss: {perf[0][best_epoch]['loss']:.4f} {best_train}\t"
                f"val_loss: {perf[1][best_epoch]['loss']:.4f} {best_val}\t"
                f"test_loss: {perf_test['loss']:.4f} {best_test}"
            )
    
    logging.info(f"Avg time per epoch: {np.mean(full_epoch_times):.2f}s")
    logging.info(f"Total train loop time: {np.sum(full_epoch_times) / 3600:.2f}h")
    

    for logger in loggers:
        logger.close()
   
    logging.info('Task done, results saved in %s', ckpt_dir)

    run.finish()


def should_collect_full_metrics(cur_epoch):
    every = int(getattr(cfg, "full_metrics_every", 1))
    return every > 0 and (cur_epoch % every == 0)


def disable_tqdm():
    return bool(getattr(cfg, "disable_tqdm", False))


def train_epoch(logger, loader, model, optimizer, batch_accumulation, scheduler, collect_predictions=True):
    """
    Train the model for one epoch.
    Args:
        logger (Logger): Logger object to log training information.
        loader (DataLoader): DataLoader object providing the training data.
        model (nn.Module): The model to be trained.
        optimizer (Optimizer): Optimizer for updating the model parameters.
        batch_accumulation (int): Number of batches to accumulate gradients before updating the model parameters.
        scheduler (Scheduler): Learning rate scheduler.
    Raises:
        Exception: If the specified loss function is not implemented.
    Returns:
        None
    """
    model.train()
    optimizer.zero_grad()
    

    for iter, batch in tqdm(enumerate(loader), total=len(loader), ncols=50, disable=disable_tqdm()):
        time_start = time.time()
        batch = batch.to("cuda:0", non_blocking=True)

        pred, true = model(batch)
            
        MAE,MSE = compute_loss(pred, true)

        if cfg.loss == "MAE":
            loss = MAE
        elif cfg.loss == "MSE":
            loss = MSE
        else:
            raise Exception("Loss not implemented")

        # Optional model-owned auxiliary objectives are applied only during
        # training. Validation/test MAE and loss retain their historical
        # property-metric definition for checkpoint comparison.
        auxiliary_loss = None
        if hasattr(model, "get_auxiliary_loss"):
            auxiliary_loss = model.get_auxiliary_loss()
            if auxiliary_loss is not None:
                loss = loss + auxiliary_loss

        auxiliary_metrics = {}
        if hasattr(model, "get_auxiliary_metrics"):
            auxiliary_metrics = model.get_auxiliary_metrics() or {}
        if auxiliary_loss is not None:
            auxiliary_metrics = dict(auxiliary_metrics)
            auxiliary_metrics["property_loss"] = MAE if cfg.loss == "MAE" else MSE
            auxiliary_metrics["auxiliary_loss"] = auxiliary_loss

        loss.mean().backward()


        if ((iter + 1) % batch_accumulation == 0) or (iter + 1 == len(loader)):
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        

        compute_metrics_and_logging(pred = pred.detach(), 
                                    true = true.detach(), 
                                    mae = MAE.detach(), 
                                    mse = MSE.detach(),
                                    loss = loss.detach(),
                                    lr = optimizer.param_groups[0]['lr'], 
                                    time_used = time.time()-time_start, 
                                    logger = logger,
                                    collect_predictions=collect_predictions,
                                    extra_stats=auxiliary_metrics)


def eval_epoch(logger, loader, model, test_metrics=False, collect_predictions=True):
    """
    Evaluate the model for one epoch.
    Args:
        logger (Logger): Logger object for logging metrics and information.
        loader (DataLoader): DataLoader object providing the dataset.
        model (nn.Module): The model to be evaluated.
        test_metrics (bool, optional): Flag to indicate if test metrics should be computed. Defaults to False.
    Raises:
        Exception: If the specified loss function in the configuration is not implemented.
    Returns:
        None
    """
    model.eval()
    saved_pred = []
    saved_true = []
    
    with torch.no_grad():

        for iter, batch in tqdm(enumerate(loader), total=len(loader), ncols=50, disable=disable_tqdm()):
            time_start = time.time()
            batch = batch.to("cuda:0", non_blocking=True)

            pred, true = model(batch)

            if test_metrics and getattr(cfg, "save_test_predictions", False):
                saved_pred.append(pred.detach().cpu())
                saved_true.append(true.detach().cpu())
                
            MAE,MSE = compute_loss(pred, true)

            if cfg.loss == "MAE":
                loss = MAE
            elif cfg.loss == "MSE":
                loss = MSE
            else:
                raise Exception("Loss not implemented")

            auxiliary_metrics = {}
            if hasattr(model, "get_auxiliary_metrics"):
                auxiliary_metrics = model.get_auxiliary_metrics() or {}
            

            compute_metrics_and_logging(pred = pred.detach(), 
                                        true = true.detach(), 
                                        mae = MAE.detach(), 
                                        mse = MSE.detach(),
                                        loss = loss.detach(),
                                        lr = 0, 
                                        time_used = time.time()-time_start, 
                                        logger = logger,
                                        test_metrics=test_metrics,
                                        collect_predictions=collect_predictions,
                                        extra_stats=auxiliary_metrics)

    if test_metrics and getattr(cfg, "save_test_predictions", False):
        output_path = osp.join(cfg.run_dir, "test", "predictions.csv")
        metadata = getattr(loader.dataset, "prediction_metadata", None)
        save_scalar_predictions(
            torch.cat(saved_pred, dim=0),
            torch.cat(saved_true, dim=0),
            metadata,
            output_path,
        )
        logging.info(f"Saved test predictions to {output_path}")

        
