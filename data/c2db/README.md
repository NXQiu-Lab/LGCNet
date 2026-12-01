# Computational 2D Materials Database (C2DB)

The [official DTU Figshare record](https://data.dtu.dk/articles/dataset/Computational_2D_Materials_Database_C2DB_/14616660) documents the 2021 C2DB release of approximately 4,000 materials. The LGCNet formation-energy benchmark contains 15,613 preprocessed structures. Use the Figshare record for upstream provenance. The [split manifests](splits/) identify the exact benchmark records and provide the expected input hashes. The prepared inputs for the training commands below are currently unavailable from this repository.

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

Keep the original preprocessing manifests with the prepared files. Verify the SHA-256 of `records.json`, `structures.json`, and each `labels.json` against `source_sha256_from_run_manifests` in the corresponding split manifest. Formation energy (`hform`) uses the master partition. The other seven targets retain the same partition assignment for structures with available labels.

After obtaining the matching prepared files, run these examples from the repository root:

```bash
PROFILE=controlled bash c2db/scripts/pretrain/run_rotation.sh train lgcnet off

TARGETS=ehull,gap,gap_dir,gap_hse,gap_dir_hse,efermi,abs_magmom_per_atom \
  bash c2db/scripts/properties/run.sh train lgcnet
```

If the prepared files are stored elsewhere, set `PREPARED_DIR` to the directory containing `records.json` for formation energy, or to the directory containing `structures.json` for the other properties.
