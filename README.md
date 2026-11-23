# LGCNet

**Local–Global–Composition Information Fusion for Crystal Property Prediction**

LGCNet is a graph neural network that integrates local atomic geometry, global structural information, and chemical composition to predict crystal properties. It combines geometric message passing with virtual-node communication and a composition-aware atom encoder, allowing atomic representations to incorporate information from both their local environments and the crystal as a whole.

The framework is studied on JARVIS, Materials Project, and C2DB datasets for thermodynamic, electronic, mechanical, and magnetic property prediction. A CGCNN-based implementation is also included to investigate the applicability of the information-fusion framework to a different local backbone.

## Model overview

LGCNet brings together three sources of information:

- **Local geometry:** geometric message passing captures interactions within atomic neighborhoods.
- **Global structure:** multiple virtual nodes exchange information with atomic representations to connect distant environments.
- **Chemical composition:** a Transformer-based composition encoder supplies composition-dependent context to atomic representations.

These representations are combined for property prediction using task-specific readout configurations. The repository includes the model implementations, data-processing routines, training scripts, and ablation experiments.

## Repository structure

```text
LGCNet/
├── lgcnet/                 # Main LGCNet implementation
│   ├── main.py             # Training entry point
│   ├── models/             # Model, global communication, and composition encoder
│   ├── dataset/            # Dataset processing
│   ├── loader/             # Data loading and splitting
│   ├── train/              # Training and evaluation routines
│   ├── logger/             # Training logging
│   └── scripts/            # Task-specific training and ablation scripts
├── lgcnet_cgcnn/            # LGC framework with a CGCNN local backbone
├── c2db/                   # C2DB processing and training workflows
├── data/                   # Dataset documentation
├── environment.yml         # Shared Python environment
└── THIRD_PARTY_NOTICES.md   # Third-party code attribution
```

## Installation

The training scripts use Linux, Bash 5.1 or later, and an NVIDIA GPU. The shared environment specifies PyTorch 2.4.0 and CUDA 11.8.

```bash
conda env create -f environment.yml
conda activate lgcnet
```

## Data

The project uses JARVIS, Materials Project, and C2DB data. Dataset files and training, validation, and test split indices will be provided separately. See [data/README.md](data/README.md) for data organization.

## Training

Run the following examples from the repository root after placing the required data in the corresponding directories. `GPU_IDS` selects the GPU devices, and `MAX_PARALLEL` controls the number of concurrent training processes.

**JARVIS energy above hull:**

```bash
GPU_IDS=0 MAX_PARALLEL=1 \
bash lgcnet/scripts/jarvis/train_ehull_best_random_multiseed.sh
```

**Materials Project formation energy:**

```bash
CONFIG=current GPU_IDS=0 MAX_PARALLEL=1 \
bash lgcnet/scripts/mp/train_mp_formation_new_dataset_single_config.sh
```

**C2DB formation energy:**

```bash
PROFILE=controlled GPU_IDS=0 MAX_PARALLEL=1 \
bash c2db/scripts/pretrain/run_rotation.sh train lgcnet off
```

Additional task and ablation settings are defined in the corresponding training scripts. Dataset locations can be specified through `DATASET_PATH` for JARVIS and Materials Project, or `PREPARED_DIR` for C2DB.

## Acknowledgments

The local geometric backbone builds on CartNet. The repository also includes a CGCNN-based implementation and PRISM code for comparative experiments. Upstream copyright and license notices are retained; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution details.
