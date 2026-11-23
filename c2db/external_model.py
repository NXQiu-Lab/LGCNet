"""Inference constructor snapshot from the recorded C2DB training adapter. No training entry point."""

def configure(args, run):
    from torch_geometric.graphgym.config import cfg, set_cfg
    set_cfg(cfg)
    values = dict(seed=args.seed, name='c2db_hform_'+args.model, run_dir=str(run),
                  batch=64, batch_accumulation=1, figshare_target='hform',
                  wandb_project='C2DB_formation', wandb_entity='PRISM_PROJECT', loss='MAE',
                  lr=args.lr, warmup=0.01, model='prism' if args.model=='prism' else 'LGCNet',
                  optimizer='adam_schedulefree' if args.model=='prism' else 'adam',
                  w_decay=0.0, radius=5.0, radius_cell=15.0, radius_feat=1.0, rbf_feat=5.0,
                  num_layers=4, dim_in=256, dim_rbf=64, dropout=0.0, invariant=False,
                  envelope=True, use_atom_types=True, augment=args.rotation=='on', workers=args.workers,
                  use_temp=False, save_test_predictions=False, full_metrics_every=1,
                  disable_tqdm=False, dataset_path=str(args.prepared))
    for key,value in values.items():
        setattr(cfg,key,value)
    cfg.dataset.name='c2db_local'
    cfg.dataset.task_type='regression'
    cfg.optim.max_epoch=args.epochs
    return cfg


def create_network(model):
    if model=='prism':
        from models.prism import Prism
        return Prism(dim_in=256,dim_rbf=64,num_layers=4,radius=5.0,
                     invariant=False,use_envelope=True)
    from models.lgcnet import LGCNet
    return LGCNet(dim_in=256,dim_rbf=64,num_layers=4,radius=5.0,invariant=False,
                   temperature=False,use_envelope=True,atom_types=True,
                   use_virtual_bridge=True,virtual_num_nodes=8,virtual_hidden_dim=256,
                   virtual_num_heads=4,virtual_basis_dim=16,virtual_dropout=0.1,
                   virtual_position='interleave',virtual_mix_slots=True,
                   use_composition_fingerprint=True,bertos_max_formula_tokens=100,
                   bertos_num_layers=2,bertos_num_heads=4,bertos_reduce_formula_tokens=True,
                   bertos_use_element_context=True,bertos_use_fourier_element_projector=False,
                   property_target='e_form',property_head='composition_residual',
                   context_dropout=0.15,use_les=False)
