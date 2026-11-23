from torch_geometric.graphgym.config import cfg


def create_model():
    """Build the single LGCNet family used by the five retained targets."""
    if cfg.model != "LGCNet":
        raise ValueError("The clean project only supports model=LGCNet")

    from models.lgcnet import LGCNet

    les_arguments = None
    if cfg.use_les:
        if cfg.les_config_path:
            import yaml

            with open(cfg.les_config_path, "r", encoding="utf-8") as handle:
                les_arguments = yaml.safe_load(handle) or {}
            les_arguments.setdefault("remove_charge_mean", cfg.les_remove_charge_mean)
            les_arguments.setdefault("ewald_backend", cfg.les_ewald_backend)
            les_arguments.setdefault(
                "ewald_chunk_size", cfg.les_ewald_chunk_size
            )
            les_arguments.setdefault(
                "ewald_grid_buckets",
                [
                    int(value.strip())
                    for value in cfg.les_ewald_grid_buckets.split(",")
                    if value.strip()
                ],
            )
        else:
            les_arguments = {
                "n_layers": cfg.les_n_layers,
                "n_hidden": [int(x.strip()) for x in cfg.les_n_hidden.split(",")],
                "sigma": cfg.les_sigma,
                "dl": cfg.les_dl,
                "remove_charge_mean": cfg.les_remove_charge_mean,
                "ewald_backend": cfg.les_ewald_backend,
                "ewald_chunk_size": cfg.les_ewald_chunk_size,
                "ewald_grid_buckets": [
                    int(value.strip())
                    for value in cfg.les_ewald_grid_buckets.split(",")
                    if value.strip()
                ],
            }

    return LGCNet(
        dim_in=cfg.dim_in,
        dim_rbf=cfg.dim_rbf,
        num_layers=cfg.num_layers,
        invariant=cfg.invariant,
        temperature=cfg.use_temp,
        use_envelope=cfg.envelope,
        atom_types=cfg.use_atom_types,
        use_virtual_bridge=cfg.use_virtual_bridge,
        virtual_num_nodes=cfg.virtual_num_nodes,
        virtual_hidden_dim=cfg.virtual_hidden_dim,
        virtual_num_heads=cfg.virtual_num_heads,
        virtual_basis_dim=cfg.virtual_basis_dim,
        virtual_dropout=cfg.virtual_dropout,
        virtual_position=cfg.virtual_position,
        virtual_mix_slots=cfg.virtual_mix_slots,
        use_composition_fingerprint=cfg.use_composition_fingerprint,
        bertos_max_formula_tokens=cfg.bertos_max_formula_tokens,
        bertos_num_layers=cfg.bertos_num_layers,
        bertos_num_heads=cfg.bertos_num_heads,
        bertos_use_oxidation_stats=cfg.bertos_use_oxidation_stats,
        bertos_use_position_embedding=cfg.bertos_use_position_embedding,
        bertos_use_global_context=cfg.bertos_use_global_context,
        bertos_reduce_formula_tokens=cfg.bertos_reduce_formula_tokens,
        bertos_use_element_context=cfg.bertos_element_context,
        bertos_use_fusion_gate=cfg.bertos_use_fusion_gate,
        bertos_use_fourier_element_projector=(
            cfg.bertos_fourier_element_projector
        ),
        bertos_element_kan_harmonics=cfg.bertos_element_kan_harmonics,
        bertos_element_kan_hidden_dim=cfg.bertos_element_kan_hidden_dim,
        bertos_element_kan_dropout=cfg.bertos_element_kan_dropout,
        property_target=cfg.figshare_target,
        property_head=cfg.property_head,
        bandgap_metal_threshold=cfg.bandgap_metal_threshold,
        bandgap_aux_classification_weight=cfg.bandgap_aux_classification_weight,
        bandgap_nonmetal_regression_weight=cfg.bandgap_nonmetal_regression_weight,
        formation_positive_threshold=cfg.formation_positive_threshold,
        formation_sign_aux_weight=cfg.formation_sign_aux_weight,
        context_dropout=cfg.context_dropout,
        use_les=cfg.use_les,
        les_arguments=les_arguments,
    ).to("cuda:0")
