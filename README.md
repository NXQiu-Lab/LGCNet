# LGCNet

Local–Global–Composition information fusion for crystal property prediction, with a CartNet local backbone and a CGCNN implementation for backbone comparisons.

This is a local code-release preparation package. Dataset payloads, trained weights, test programs, predictions and training logs are intentionally absent. The model is exposed as `LGCNet` in `lgcnet/models/lgcnet.py`. Class/module names, launcher paths and runtime defaults are adapted for this release; model calculations and parameter attribute names are unchanged. The local geometric backbone derives from CartNet, whose attribution and copyright notices are retained.

## Layout

- `lgcnet/`: main model, dataset loaders, training implementation and original experiment launchers.
- `c2db/`: C2DB preprocessing and training adapters, with frozen source dependencies.
- `lgcnet_cgcnn/`: alternative local-backbone implementation and experiment launchers.
- `data/`: documentation placeholders only.
- `environment.yml`: one shared environment for all implementations.

## Environment

Use Linux (or an appropriate Linux GPU environment), Bash 5.1 or later, and an NVIDIA GPU compatible with CUDA 11.8.

```bash
conda env create -f environment.yml
conda activate lgcnet
```

The unified environment is assembled from the bundled PRISM dependency versions and the C2DB/CGCNN requirements. It has not yet been installed and GPU-validated as a single environment. It is not an export of the original training server environment.

## Training entry points

The following are existing experiment launchers. Supply the datasets before running them. GPU_IDS and MAX_PARALLEL default to one GPU/process; WANDB is disabled. Training itself may create checkpoints and evaluation outputs locally, which are excluded from publication.

| Task | Entry point |
| --- | --- |
| JARVIS Ehull, random split | `lgcnet/scripts/jarvis/train_ehull_best_random_multiseed.sh` |
| MP formation energy | `lgcnet/scripts/mp/train_mp_formation_new_dataset_single_config.sh` (`CONFIG=current`) |
| MP PBE band gap | `lgcnet/scripts/mp/train_mp_bandgap_new_dataset_virtual_rf_ec_graph_mlp_multiseed.sh` |
| MP bulk modulus | `lgcnet/scripts/megent/train_mp_bulk_shear_exp2_3_full_ablation_seed01.sh` (`TARGET_KEYS=bulk CANDIDATES=full`) |
| MP shear modulus | `lgcnet/scripts/megent/train_mp_bulk_shear_missing_composition_ablation_seed01.sh` (`TARGET_KEYS=shear CANDIDATES=bridge_composition`) |
| C2DB formation energy | `c2db/scripts/pretrain/run_rotation.sh train lgcnet off` (`PROFILE=controlled`) |
| C2DB other properties | `c2db/scripts/properties/run.sh` (see usage and target catalog) |
| CGCNN formation energy / Ehull | `lgcnet_cgcnn/scripts/train_jarvis_formation_ehull_4seeds.sh` |

Example, from the repository root after data are available:

```bash
GPU_IDS=0 MAX_PARALLEL=1 bash lgcnet/scripts/jarvis/train_ehull_best_random_multiseed.sh
CONFIG=current GPU_IDS=0 MAX_PARALLEL=1 bash lgcnet/scripts/mp/train_mp_formation_new_dataset_single_config.sh
PROFILE=controlled GPU_IDS=0 MAX_PARALLEL=1 bash c2db/scripts/pretrain/run_rotation.sh train lgcnet off
```

The original `megent` directory spelling is retained to preserve script dependencies. Ablation launchers remain beside their shared helpers. Existing launchers can contain research variants; only configurations matched to the final manuscript should be reported as paper reproductions.

## Remaining release prerequisites

1. Recover and verify the final JARVIS MBJ, formation-energy, optB88vdW band-gap and total-energy main launchers; the local snapshot does not contain the `train_best` entry points referenced by its old README. Do not substitute an ablation configuration for those experiments.
2. Restore the exact C2DB prepared datasets and splits. C2DB preprocessing uses external structures for overlap filtering; supplying a different external cohort changes the dataset. For the archived data release, prefer the original prepared version.
3. Validate this shared environment on the training platform and match final seeds/configurations to the paper. No data-dependent training verification was possible for this code-only package.
4. Select the project-wide license for the authors' contributions; preserve upstream notices. See THIRD_PARTY_NOTICES.md.

No GitHub repository has been initialized or contacted for publication.
