# Computational 2D Materials Database (C2DB)

The original database is documented in the [official DTU Figshare record](https://data.dtu.dk/articles/dataset/Computational_2D_Materials_Database_C2DB_/14616660). The C2DB version in that record describes about 4,000 materials. The LGCNet formation-energy benchmark contains 15,613 structures after preprocessing. This GitHub repository provides the preprocessing scripts and the benchmark split manifests. The prepared structure and label files are required for the training commands below and are currently unavailable from this repository.

Place the prepared input files in this layout:

```text
data/c2db/
├── records.json
├── manifest.json
└── properties/
    ├── structures.json
    ├── manifest.json
    └── <target>/
        ├── labels.json
        └── manifest.json
```

Keep the original manifests with the prepared files. The [split manifests](splits/) list the training, validation, and test material IDs and give the SHA-256 checksums recorded for the original inputs. Formation energy (`hform`) uses the master partition. The other seven targets retain the same partition assignment for structures with available labels.

After obtaining the matching prepared files, run these examples from the repository root:

```bash
PROFILE=controlled bash c2db/scripts/pretrain/run_rotation.sh train lgcnet off

TARGETS=ehull,gap,gap_dir,gap_hse,gap_dir_hse,efermi,abs_magmom_per_atom \
  bash c2db/scripts/properties/run.sh train lgcnet
```

If the prepared files are stored elsewhere, set `PREPARED_DIR` to the directory containing `records.json` for formation energy, or to the directory containing `structures.json` for the other properties.
