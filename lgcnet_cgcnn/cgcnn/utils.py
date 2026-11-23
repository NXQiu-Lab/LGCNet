import json
import os
import random
from pathlib import Path

import numpy as np
import torch


class Normalizer:
    def __init__(self, values):
        values = torch.as_tensor(values, dtype=torch.float32)
        self.mean = values.mean()
        self.std = values.std(unbiased=False).clamp_min(1.0e-12)

    def norm(self, values):
        return (values - self.mean.to(values.device)) / self.std.to(values.device)

    def denorm(self, values):
        return values * self.std.to(values.device) + self.mean.to(values.device)

    def state_dict(self):
        return {"mean": float(self.mean), "std": float(self.std)}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)

