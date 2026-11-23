

import torch
import torch.nn as nn
import numpy as np
from torch_geometric.graphgym.config import cfg

# Metrics Config
SMOOTH = 1e-8
l1_loss = nn.L1Loss(reduction="mean")
mse_loss = nn.MSELoss(reduction="mean")

def compute_loss(pred, true):
    """
    Computes the Mean Absolute Error (MAE) and Mean Squared Error (MSE) between the predicted and true values.

    Args:
        pred (Tensor): The predicted values.
        true (Tensor): The ground truth values.

    Returns:
        tuple: A tuple containing the MAE and MSE.
    """
    MAE = l1_loss(pred, true)
    MSE = mse_loss(pred, true)
    return MAE, MSE



@torch.no_grad()
def compute_metrics_and_logging(pred, true, mae, mse, loss, lr, time_used, logger):

    logger.update_stats(true = true.to("cpu"),
                        pred = pred.to("cpu"),
                        loss = loss.mean().item(),
                        MAE = mae.mean().item(),
                        MSE = mse.mean().item(),
                        RMSE = torch.sqrt(mse).mean().item(),
                        MAPE = (torch.mean(torch.abs((true - pred) / (true + 1e-8))) * 100).item(),
                        lr = lr,
                        time_used = time_used,
                        params = cfg.params_count,
                        dataset_name = cfg.dataset.name,
                    )