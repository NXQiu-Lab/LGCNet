# Computational 2D Materials Database (C2DB)

The [DTU Figshare record](https://data.dtu.dk/articles/dataset/Computational_2D_Materials_Database_C2DB_/14616660) documents the 2021 C2DB release of approximately 4,000 materials. The LGCNet formation-energy benchmark uses 15,613 preprocessed structures sourced from the [Computational 2D Materials Database](https://c2db.fysik.dtu.dk/).

## Formation energy

Download [c2db_hform_v1.zip](c2db_hform_v1.zip?raw=true). Extract the two files directly into `data/c2db/`:

```text
data/c2db/
├── records.json
└── manifest.json
```

`records.json` contains the experimental structures and formation-energy labels. It is identical to the file used for training. The accompanying `manifest.json` retains the split assignments, dataset checksums, and aggregate filtering information. It omits internal filesystem paths and details of the external structures used for overlap checks. The [formation-energy split manifest](splits/hform.json) lists 12,491 training, 1,561 validation, and 1,561 test structures.

After setting up the project environment, run this command from the repository root:

```bash
PROFILE=controlled bash c2db/scripts/pretrain/run_rotation.sh train lgcnet off
```

Set `PREPARED_DIR` to the directory containing `records.json` and `manifest.json` if the files are stored elsewhere.

## Other C2DB properties

The [split manifests](splits/) also provide the material identifiers and input hashes for `ehull`, `gap`, `gap_dir`, `gap_hse`, `gap_dir_hse`, `efermi`, and `abs_magmom_per_atom`. The prepared structure and label files for these tasks are currently unavailable from this repository. The property training workflow expects `properties/structures.json`, a shared `properties/manifest.json`, and each target's `labels.json` and `manifest.json` under `properties/<target>/` within `data/c2db/`.
