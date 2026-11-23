

import torch
from torch_geometric.graphgym.config import cfg


def create_model():
    """
    Creates and returns a model based on the configuration specified in `cfg`.

    Returns:
    model: An instance of the specified model class, moved to the CUDA device.
    Raises:
    Exception: If the specified model in `cfg.model` is not implemented.
"""
   
    if cfg.model == "CartNet":
        from models.local_backbone import CartNet
        model = CartNet(dim_in=cfg.dim_in,
                        dim_rbf=cfg.dim_rbf, 
                        num_layers=cfg.num_layers, 
                        invariant=cfg.invariant, 
                        temperature=False, 
                        use_envelope=cfg.envelope,
                        atom_types=True,
                        cholesky=False
                    ).to("cuda:0")
    elif cfg.model == "prism":
        from models.prism import Prism
        model = Prism(dim_in=cfg.dim_in,
                      dim_rbf=cfg.dim_rbf, 
                      num_layers=cfg.num_layers,
                      radius=cfg.radius, 
                      invariant=cfg.invariant, 
                      use_envelope=cfg.envelope,
                    ).to("cuda:0")
    elif cfg.model == "ecomformer":
        from models.comformer import eComformer
        model = eComformer(dim_in=cfg.dim_in).to("cuda:0")
    elif cfg.model == "icomformer":
        from models.comformer import iComformer
        model = iComformer(dim_in=cfg.dim_in).to("cuda:0")
    elif cfg.model == "ecomformer_prism":
        from models.comformer_prism import eComformer
        model = eComformer(dim_in=cfg.dim_in).to("cuda:0")
    elif cfg.model == "icomformer_prism":
        from models.comformer_prism import iComformer
        model = iComformer(dim_in=cfg.dim_in).to("cuda:0")
    else:
        raise Exception("Model not implemented")
    return model
