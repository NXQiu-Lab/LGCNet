# Copyright Universitat Polit猫cnica de Catalunya 2024 https://imatge.upc.edu
# Distributed under the MIT License.
# (See accompanying file README.md file or copy at http://opensource.org/licenses/MIT)

import torch
import torch.nn.functional as F
import logging
import argparse
import os.path as osp
import pickle
from tqdm import tqdm
from logger.logger import create_logger
from loader.loader import create_loader
from models.master import create_model
from train.train import save_scalar_predictions, train
from torch_geometric.graphgym.utils.comp_budget import params_count
from torch_geometric import seed_everything
from torch_geometric.graphgym.config import cfg, set_cfg
from torch_geometric.graphgym.logger import set_printing


def inference(model, loader):
    """
    Run inference using the trained model and data loader, compute metrics, and save the results.
    Args:
        model (torch.nn.Module): The trained model to be evaluated.
        loader (torch.utils.data.DataLoader): DataLoader for the dataset to perform inference on.
    This function sets the model to evaluation mode and disables gradient calculations.
    It iterates over the data loader, collects predictions and ground truths, and computes metrics such as IoU,
    Mean Absolute Error (MAE), and similarity index for each batch. The metrics are logged, and all inference outputs
    are saved to a pickle file specified by `cfg.inference_output`.
    """
    model.eval()
    
    with torch.no_grad():
        inference_output = {"pred": [], "true": []}
        disable_tqdm = getattr(cfg, "disable_tqdm", False)
        for iter, batch in tqdm(enumerate(loader), total=len(loader), ncols=50, disable=disable_tqdm):
            batch = batch.to("cuda:0", non_blocking=True)
            _pred, _true = model(batch)
            inference_output["pred"].append(_pred.detach().to("cpu"))
            inference_output["true"].append(_true.detach().to("cpu"))
        
        pred = torch.cat(inference_output["pred"], dim=0)
        true = torch.cat(inference_output["true"], dim=0)
        mae = F.l1_loss(pred, true)
        
        logging.info(f"Mean MAE: {mae.item()}")

        if getattr(cfg, "save_test_predictions", False):
            metadata = getattr(loader.dataset, "prediction_metadata", None)
            csv_output = osp.splitext(cfg.inference_output)[0] + ".csv"
            save_scalar_predictions(pred, true, metadata, csv_output)
            logging.info(f"Saved inference predictions to {csv_output}")

        pickle.dump(inference_output, open(cfg.inference_output, "wb"))

def montecarlo(model, loader):
    """
    Performs Monte Carlo simulations to evaluate the model's performance under random rotations.
    Args:
        model (torch.nn.Module): The trained model to be evaluated.
        loader (torch.utils.data.DataLoader): DataLoader providing the dataset for evaluation.
    """
    import roma

    model.eval()
    mae_montecarlo = []
    with torch.no_grad():
        disable_tqdm = getattr(cfg, "disable_tqdm", False)
        for i in tqdm(range(100), ncols=50, desc="Montecarlo", disable=disable_tqdm):
            inference_output = {"pred": [], "true": [], "mae": []}
            for iter, batch in tqdm(enumerate(loader), total=len(loader), ncols=50, disable=disable_tqdm):
                batch_copy = batch.clone()
                batch = batch.to("cuda:0", non_blocking=True)
                pseudo_true, _ = model(batch)
                R = roma.utils.random_rotmat(size=1, device=pseudo_true.device).squeeze(0)
                batch_copy = batch_copy.to("cuda:0", non_blocking=True)
                batch_copy.cart_dir = batch_copy.cart_dir @ R
                pred, _ = model(batch_copy)
                inference_output["pred"].append(pred.detach().to("cpu"))
                inference_output["true"].append(pseudo_true.detach().to("cpu"))
                inference_output["mae"].append(F.l1_loss(pred, pseudo_true, reduce="none").detach().to("cpu"))
            pickle.dump(inference_output, open(cfg.inference_output.replace(".pkl", "_montecarlo_"+str(i)+".pkl"), "wb"))
            logging.info(f"Montecarlo {i}")
            logging.info(f"MAE: {torch.cat(inference_output['mae'], dim=0).mean().item()}")
            mae_montecarlo+=inference_output["mae"]
    
    mae_montecarlo = torch.cat(mae_montecarlo, dim=0)
    logging.info(f"Montecarlo MAE: {mae_montecarlo.mean().item()} +/- {mae_montecarlo.std().item()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--seed', type=int, default=0, help='Seed for the experiment')
    parser.add_argument('--name', type=str, default="LGCNet", help="name of the Wandb experiment" )
    parser.add_argument("--batch", type=int, default=4, help="Batch size")
    parser.add_argument("--batch_accumulation", type=int, default=16, help="Batch Accumulation")
    parser.add_argument("--dataset", type=str, default="jarvis_local", help="Dataset name. Available: ADP, estm/jarvis_local/jarvis/mp (JSON file), megnet (pickle files)")
    parser.add_argument("--dataset_path", type=str, default="./dataset/ADP_DATASET/")
    parser.add_argument(
        "--prepare_dataset_only",
        action="store_true",
        help="Build/load the processed dataset cache and exit before model creation",
    )
    parser.add_argument(
        "--split_strategy",
        type=str,
        default="random",
        choices=[
            "random",
            "material_id_group",
            "reduced_formula_group",
            "chemical_system",
        ],
        help=(
            "Dataset split strategy for JSON datasets. random preserves the "
            "historical fixed split; material_id_group, reduced_formula_group, "
            "and chemical_system keep groups out of more than one split."
        ),
    )
    parser.add_argument("--split_seed", type=int, default=123, help="Seed for dataset splitting")
    parser.add_argument("--inference", action="store_true", help="Inference")
    parser.add_argument(
        "--inference_split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split used by --inference (default: test)",
    )
    parser.add_argument("--montecarlo", action="store_true", help="Montecarlo")
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Path of the checkpoints of the model")
    parser.add_argument("--inference_output", type=str, default="./inference.pkl", help="Path to the inference output")
    parser.add_argument(
        "--save_test_predictions",
        "--save_inference_predictions",
        dest="save_test_predictions",
        action="store_true",
        help="Save scalar inference predictions and sample metadata next to --inference_output",
    )
    parser.add_argument("--figshare_target", type=str, default="formation_energy_peratom", help="Figshare dataset target")
    parser.add_argument("--wandb_project", type=str, default="LGCNet", help="Wandb project name")
    parser.add_argument("--wandb_entity", type=str, default=None, help="Name of the wandb entity (default: current user)")
    parser.add_argument("--loss", type=str, default="MAE", help="Loss function")
    parser.add_argument(
        "--property_head",
        type=str,
        default="legacy",
        choices=[
            "legacy",
            "composition_residual",
            "formation_sign_aux",
            "graph_mean_mlp",
            "bandgap_two_stage",
        ],
        help=(
            "Readout head: legacy atomwise mean, composition_residual, "
            "formation_sign_aux, graph_mean_mlp, or bandgap_two_stage"
        ),
    )
    parser.add_argument(
        "--bandgap_metal_threshold",
        type=float,
        default=1e-8,
        help="Targets at or below this band gap are treated as metal for bandgap_two_stage",
    )
    parser.add_argument(
        "--bandgap_aux_classification_weight",
        type=float,
        default=0.1,
        help="BCE auxiliary weight for the metal/nonmetal classifier",
    )
    parser.add_argument(
        "--bandgap_nonmetal_regression_weight",
        type=float,
        default=0.1,
        help="Auxiliary L1 weight for positive-gap regression on nonmetals",
    )
    parser.add_argument(
        "--formation_positive_threshold",
        type=float,
        default=0.0,
        help="Target threshold for the positive-formation auxiliary label",
    )
    parser.add_argument(
        "--formation_sign_aux_weight",
        type=float,
        default=0.05,
        help="BCE auxiliary weight for formation-energy sign classification",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--warmup", type=float, default=0.01, help="Warmup")
    parser.add_argument('--model', type=str, default="LGCNet", help="Model Name")
    parser.add_argument("--max_neighbours", type=int, default=25, help="Max neighbours (only for iComformer/eComformer)")
    parser.add_argument("--radius", type=float, default=5.0, help="Radius for the Radius Graph Neighbourhood")
    parser.add_argument("--num_layers", type=int, default=4, help="Number of layers")
    parser.add_argument("--dim_in", type=int, default=256, help="Input dimension")
    parser.add_argument("--dim_rbf", type=int, default=64, help="Number of RBF")
    parser.add_argument("--use_virtual_bridge", action="store_true", help="Enable LGCNet virtual-node bridge")
    parser.add_argument("--virtual_num_nodes", type=int, default=4, help="Number of virtual bridge nodes per graph")
    parser.add_argument("--virtual_hidden_dim", type=int, default=None, help="Hidden dimension of virtual bridge nodes (default: dim_in)")
    parser.add_argument("--virtual_num_heads", type=int, default=4, help="Number of virtual bridge attention heads")
    parser.add_argument("--virtual_basis_dim", type=int, default=16, help="RBF dimension for atom-virtual edge features")
    parser.add_argument("--virtual_dropout", type=float, default=0.1, help="Dropout rate for virtual bridge updates")
    parser.add_argument("--virtual_position", type=str, default="post", choices=["post", "interleave"], help="Where to insert the virtual bridge")
    parser.add_argument("--virtual_mix_slots", action="store_true", help="Enable attention mixing between virtual bridge nodes before broadcast")
    composition_group = parser.add_argument_group(
        "Composition / BERTOS-style formula context",
        (
            "--use_composition_fingerprint enables the full legacy Composition "
            "path by default: formula Transformer, position embeddings, "
            "oxidation aggregate stats, graph-level update, and residual fusion. "
            "The element-context and reduced-formula options are optional "
            "Composition enhancements."
        ),
    )
    composition_group.add_argument(
        "--use_composition_fingerprint",
        action="store_true",
        help="Enable the full legacy Composition formula-context path",
    )
    composition_group.add_argument(
        "--bertos_max_formula_tokens",
        type=int,
        default=100,
        help="Maximum BERTOS-style formula tokens per graph",
    )
    composition_group.add_argument(
        "--bertos_num_layers",
        type=int,
        default=2,
        help="Number of BERTOS-style Transformer layers",
    )
    composition_group.add_argument(
        "--bertos_num_heads",
        type=int,
        default=4,
        help="Number of BERTOS-style attention heads",
    )
    composition_group.add_argument(
        "--bertos_no_oxidation_stats",
        action="store_true",
        help="Ablation: remove the four oxidation-state-inspired latent summaries",
    )
    composition_group.add_argument(
        "--bertos_no_position_embedding",
        action="store_true",
        help="Ablation: disable formula-token position embeddings",
    )
    composition_group.add_argument(
        "--bertos_no_global_context",
        action="store_true",
        help="Ablation: remove the graph-level CLS context branch",
    )
    composition_group.add_argument(
        "--bertos_reduce_formula_tokens",
        "--composition_reduce_formula_tokens",
        dest="bertos_reduce_formula_tokens",
        action="store_true",
        help="Enhancement: use reduced-composition formula tokens",
    )
    composition_group.add_argument(
        "--bertos_element_context",
        "--composition_element_context",
        dest="bertos_element_context",
        action="store_true",
        help="Enhancement: add per-element formula-token context",
    )
    composition_group.add_argument(
        "--bertos_no_fusion_gate",
        action="store_true",
        help="Ablation: replace gated global/element fusion with an additive sum",
    )
    composition_group.add_argument(
        "--bertos_fourier_element_projector",
        action="store_true",
        help=(
            "Replace the element-context projection MLP with a "
            "parameter-efficient Fourier-KAN projector"
        ),
    )
    composition_group.add_argument(
        "--bertos_element_kan_harmonics",
        type=int,
        default=1,
        help="Number of Fourier harmonics in the element-context projector",
    )
    composition_group.add_argument(
        "--bertos_element_kan_hidden_dim",
        type=int,
        default=96,
        help="Hidden width of the element-context Fourier-KAN projector",
    )
    composition_group.add_argument(
        "--bertos_element_kan_dropout",
        type=float,
        default=0.0,
        help="Dropout inside the element-context Fourier-KAN projector",
    )
    parser.add_argument("--context_dropout", type=float, default=0.1, help="Dropout rate for context blocks")
    parser.add_argument('--augment', action='store_true', help='augment')
    parser.add_argument("--invariant", action="store_true", help="Rotation Invariant model")
    parser.add_argument("--disable_temp", action="store_false", help="Disable Temperature")
    parser.add_argument(
        "--use_temp",
        action="store_true",
        help=(
            "Enable temperature input for JSON datasets such as ESTM. ADP keeps "
            "its historical default-on temperature behavior."
        ),
    )
    parser.add_argument(
        "--temperature_key",
        type=str,
        default="Temperature",
        help="JSON field containing the sample temperature",
    )
    parser.add_argument("--no_standarize_temp", action="store_false", help="Standarize temperature")
    parser.add_argument("--disable_envelope", action="store_false", help="Disable envelope")
    parser.add_argument('--disable_H', action='store_false', help='Hydrogens')
    parser.add_argument('--disable_atom_types', action='store_false', help='Atom types')
    parser.add_argument("--threads", type=int, default=4, help="Number of PyTorch intra-op CPU threads")
    parser.add_argument("--interop_threads", type=int, default=1, help="Number of PyTorch inter-op CPU threads")
    parser.add_argument("--workers", type=int, default=4, help="Number of training DataLoader workers")
    parser.add_argument("--eval_workers", type=int, default=1, help="Number of validation/test DataLoader workers")
    parser.add_argument("--prefetch_factor", type=int, default=4, help="DataLoader prefetch factor when workers > 0")
    parser.add_argument(
        "--full_metrics_every",
        type=int,
        default=1,
        help="Compute CPU-heavy r2/Spearman every N epochs; 0 logs MAE/MSE only except test",
    )
    parser.add_argument("--disable_tqdm", action="store_true", help="Disable tqdm progress bars")
    parser.add_argument("--use_les", action="store_true", help="Enable optional LES long-range fusion")
    parser.add_argument("--les_config", type=str, default=None, help="Optional LES YAML config")
    parser.add_argument("--les_sigma", type=float, default=1.0)
    parser.add_argument("--les_dl", type=float, default=2.0)
    parser.add_argument("--les_n_layers", type=int, default=3)
    parser.add_argument("--les_n_hidden", type=str, default="32,16")
    parser.add_argument(
        "--les_ewald_backend",
        type=str,
        default="reference",
        choices=["reference", "batched"],
        help="LES Ewald implementation; batched preserves the reference formula",
    )
    parser.add_argument(
        "--les_ewald_chunk_size",
        type=int,
        default=512,
        help="Number of reciprocal vectors processed per batched Ewald chunk",
    )
    parser.add_argument(
        "--les_ewald_grid_buckets",
        type=str,
        default="2,4,6,8,12,16,24,32",
        help="Reusable positive reciprocal-grid bucket sizes",
    )
    parser.add_argument("--les_remove_charge_mean", dest="les_remove_charge_mean", action="store_true")
    parser.add_argument("--les_allow_net_charge", dest="les_remove_charge_mean", action="store_false")
    parser.set_defaults(les_remove_charge_mean=True)
    
    set_cfg(cfg)

    args = parser.parse_args()
    if args.bertos_element_context and not args.use_composition_fingerprint:
        parser.error("--bertos_element_context requires --use_composition_fingerprint")
    if args.bertos_reduce_formula_tokens and not args.use_composition_fingerprint:
        parser.error("--bertos_reduce_formula_tokens requires --use_composition_fingerprint")
    if args.bertos_fourier_element_projector and not args.bertos_element_context:
        parser.error("--bertos_fourier_element_projector requires --bertos_element_context")
    if args.bertos_no_global_context and not args.bertos_element_context:
        parser.error("--bertos_no_global_context requires --bertos_element_context")
    if (
        args.bertos_no_oxidation_stats
        or args.bertos_no_position_embedding
        or args.bertos_no_global_context
        or args.bertos_no_fusion_gate
    ) and not args.use_composition_fingerprint:
        parser.error("CAAE ablation flags require --use_composition_fingerprint")
    if args.bertos_element_kan_harmonics <= 0:
        parser.error("--bertos_element_kan_harmonics must be positive")
    if args.bertos_element_kan_hidden_dim <= 0:
        parser.error("--bertos_element_kan_hidden_dim must be positive")
    if not 0.0 <= args.bertos_element_kan_dropout < 1.0:
        parser.error("--bertos_element_kan_dropout must be in [0, 1)")
    if args.formation_sign_aux_weight < 0.0:
        parser.error("--formation_sign_aux_weight must be non-negative")
    if args.les_ewald_chunk_size <= 0:
        parser.error("--les_ewald_chunk_size must be positive")
    try:
        les_grid_buckets = [
            int(value.strip())
            for value in args.les_ewald_grid_buckets.split(",")
            if value.strip()
        ]
    except ValueError:
        parser.error("--les_ewald_grid_buckets must be comma-separated integers")
    if not les_grid_buckets or min(les_grid_buckets) <= 0:
        parser.error("--les_ewald_grid_buckets must contain positive integers")
    cfg.seed = args.seed
    cfg.name = args.name
    cfg.run_dir = "results/"+cfg.name+"/"+str(cfg.seed)
    cfg.inference_output = args.inference_output
    cfg.save_test_predictions = args.save_test_predictions
    cfg.dataset.task_type = "regression"
    cfg.batch = args.batch
    cfg.batch_accumulation = args.batch_accumulation
    cfg.dataset.name = args.dataset
    cfg.dataset_path = args.dataset_path
    cfg.split_strategy = args.split_strategy
    cfg.split_seed = args.split_seed
    cfg.figshare_target = args.figshare_target
    cfg.property_head = args.property_head
    cfg.bandgap_metal_threshold = args.bandgap_metal_threshold
    cfg.bandgap_aux_classification_weight = args.bandgap_aux_classification_weight
    cfg.bandgap_nonmetal_regression_weight = args.bandgap_nonmetal_regression_weight
    cfg.formation_positive_threshold = args.formation_positive_threshold
    cfg.formation_sign_aux_weight = args.formation_sign_aux_weight
    cfg.wandb_project = args.wandb_project
    if args.wandb_entity is not None:
        cfg.wandb_entity = args.wandb_entity
    cfg.loss = args.loss
    cfg.optim.max_epoch = args.epochs
    cfg.lr = args.lr
    cfg.warmup = args.warmup
    cfg.model = args.model
    cfg.max_neighbours = -1 if cfg.model== "LGCNet" else args.max_neighbours
    cfg.radius = args.radius
    cfg.num_layers = args.num_layers
    cfg.dim_in = args.dim_in
    cfg.dim_rbf = args.dim_rbf
    cfg.use_virtual_bridge = args.use_virtual_bridge
    cfg.virtual_num_nodes = args.virtual_num_nodes
    cfg.virtual_hidden_dim = args.virtual_hidden_dim if args.virtual_hidden_dim is not None else args.dim_in
    cfg.virtual_num_heads = args.virtual_num_heads
    cfg.virtual_basis_dim = args.virtual_basis_dim
    cfg.virtual_dropout = args.virtual_dropout
    cfg.virtual_position = args.virtual_position
    cfg.virtual_mix_slots = args.virtual_mix_slots
    cfg.use_composition_fingerprint = args.use_composition_fingerprint
    cfg.bertos_max_formula_tokens = args.bertos_max_formula_tokens
    cfg.bertos_num_layers = args.bertos_num_layers
    cfg.bertos_num_heads = args.bertos_num_heads
    cfg.bertos_use_oxidation_stats = not args.bertos_no_oxidation_stats
    cfg.bertos_use_position_embedding = not args.bertos_no_position_embedding
    cfg.bertos_use_global_context = not args.bertos_no_global_context
    cfg.bertos_reduce_formula_tokens = args.bertos_reduce_formula_tokens
    cfg.bertos_element_context = args.bertos_element_context
    cfg.bertos_use_fusion_gate = not args.bertos_no_fusion_gate
    cfg.bertos_fourier_element_projector = args.bertos_fourier_element_projector
    cfg.bertos_element_kan_harmonics = args.bertos_element_kan_harmonics
    cfg.bertos_element_kan_hidden_dim = args.bertos_element_kan_hidden_dim
    cfg.bertos_element_kan_dropout = args.bertos_element_kan_dropout
    cfg.context_dropout = args.context_dropout
    cfg.augment = False if cfg.model in ["icomformer", "ecomformer"] else args.augment
    cfg.invariant = args.invariant
    cfg.use_temp = args.disable_temp if cfg.dataset.name == "ADP" else args.use_temp
    cfg.temperature_key = args.temperature_key
    cfg.standarize_temp = args.no_standarize_temp
    cfg.envelope = args.disable_envelope
    cfg.use_H = args.disable_H
    cfg.use_atom_types = args.disable_atom_types
    cfg.workers = args.workers
    cfg.eval_workers = args.eval_workers
    cfg.prefetch_factor = args.prefetch_factor
    cfg.full_metrics_every = args.full_metrics_every
    cfg.disable_tqdm = args.disable_tqdm
    cfg.use_les = args.use_les
    cfg.les_config_path = args.les_config or ""
    cfg.les_sigma = args.les_sigma
    cfg.les_dl = args.les_dl
    cfg.les_n_layers = args.les_n_layers
    cfg.les_n_hidden = args.les_n_hidden
    cfg.les_remove_charge_mean = args.les_remove_charge_mean
    cfg.les_ewald_backend = args.les_ewald_backend
    cfg.les_ewald_chunk_size = args.les_ewald_chunk_size
    cfg.les_ewald_grid_buckets = args.les_ewald_grid_buckets


    torch.set_num_threads(max(1, args.threads))
    try:
        torch.set_num_interop_threads(max(1, args.interop_threads))
    except RuntimeError:
        logging.warning("torch.set_num_interop_threads was called too late; keeping the current value")

    set_printing()

    #Seed
    seed_everything(cfg.seed)

    logging.info(f"Experiment will be saved at: {cfg.run_dir}")

    loaders = create_loader()

    if args.prepare_dataset_only:
        logging.info("Dataset cache preparation completed; exiting before model creation")
        raise SystemExit(0)

    model = create_model()

    logging.info(model)
    cfg.params_count = params_count(model)
    logging.info(f"Number of parameters: {cfg.params_count}")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    loggers = create_logger()

    if args.inference:
        assert args.checkpoint_path is not None, "Weights path not provided"
        ckpt = torch.load(args.checkpoint_path)
        model.load_state_dict(ckpt["model_state"])
        cfg.inference_output = args.inference_output
        split_index = {"train": 0, "val": 1, "test": 2}[args.inference_split]
        logging.info(f"Running inference on split: {args.inference_split}")
        inference(model, loaders[split_index])
    elif args.montecarlo:
        assert args.checkpoint_path is not None, "Weights path not provided"
        ckpt = torch.load(args.checkpoint_path)
        model.load_state_dict(ckpt["model_state"])
        cfg.inference_output = args.inference_output
        montecarlo(model, loaders[-1])
    else:
        train(model, loaders, optimizer, loggers)
