# Materials Project

For formation energy and PBE band gap, download the [MEGNet JSON archive](https://ndownloader.figshare.com/files/26724977) listed by [NIST JARVIS](https://pages.nist.gov/jarvis/databases/). The bulk and shear modulus inputs are available through the [elastic modulus Figshare project](https://figshare.com/projects/Bulk_and_shear_datasets/165430) published by the [Matformer authors](https://github.com/YKQ98/Matformer#dataset).

Extract the input files under `data/mp/` using the names expected by the loaders:

```text
data/mp/
├── megnet.json
├── bulk_megnet_train.pkl
├── bulk_megnet_val.pkl
├── bulk_megnet_test.pkl
├── shear_megnet_train.pkl
├── shear_megnet_val.pkl
└── shear_megnet_test.pkl
```

Compare the downloaded files with the SHA-256 values in the [split manifests](splits/). The JSON-based tasks use the order of the records in `megnet.json`, target filtering, and split seed 123. The elastic modulus tasks read the separate train, validation, and test files in their original order.

Run the examples below from the repository root after setting up the project environment:

```bash
CONFIG=current SPLIT_SEED=123 \
  bash lgcnet/scripts/mp/train_mp_formation_new_dataset_single_config.sh

SPLIT_SEED=123 \
  bash lgcnet/scripts/mp/train_mp_bandgap_new_dataset_virtual_rf_ec_graph_mlp_multiseed.sh

TARGET_KEYS=bulk CANDIDATES=full \
  bash lgcnet/scripts/megent/train_mp_bulk_shear_exp2_3_full_ablation_seed01.sh

TARGET_KEYS=shear CANDIDATES=bridge_composition \
  bash lgcnet/scripts/megent/train_mp_bulk_shear_missing_composition_ablation_seed01.sh
```

For files stored elsewhere, set `DATASET_PATH` to the absolute path of `megnet.json` for formation energy and PBE band gap, or to the directory containing the six `.pkl` files for the modulus tasks.
