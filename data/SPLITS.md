# LGCNet dataset splits

This directory documents the train, validation, and test partitions used in the LGCNet study. The JSON manifests contain ordered material identifiers and metadata for matching them to the experimental input files.

| Dataset | Split manifests | Experimental inputs |
| --- | --- | --- |
| JARVIS | [JARVIS splits](jarvis/splits/) | `jdft_3d-8-18-2021.json` from the [NIST JARVIS 2021-08-18 archive](https://ndownloader.figshare.com/files/29204826) |
| Materials Project | [MP splits](mp/splits/) | `megnet.json` for formation energy and PBE band gap. The volume and shear modulus benchmarks use the separate `bulk_megnet_*.pkl` and `shear_megnet_*.pkl` train, validation, and test inputs. |
| C2DB | [C2DB splits](c2db/splits/) | The formation-energy input uses `records.json` and its original manifest. The other properties use the prepared `structures.json`, per-target `labels.json`, and their original manifests. See the [official DTU Figshare record](https://data.dtu.dk/articles/dataset/Computational_2D_Materials_Database_C2DB_/14616660) for the upstream database. |

## Manifest format

- `splits.train`, `splits.val`, and `splits.test` list material identifiers in the saved or reconstructed order.
- `split_counts` contains the number of samples in each partition.
- `source` records the input file names and SHA-256 hashes. C2DB input hashes are transcribed from the original training manifests in `source_sha256_from_run_manifests`.
- `source_row_indices`, where present, gives the zero-based position in the original JSON array for each identifier in a split. This field disambiguates repeated material identifiers.
- `provenance` and `validation` describe how the partition was recovered and checked.

## Split protocols

JARVIS and the MP formation-energy and PBE band-gap benchmarks use the source record order, target-specific filtering, and split seed 123. The JARVIS energy-above-hull benchmark has separate random and reduced-formula group partitions. Some JARVIS identifiers occur on multiple source rows. The manifests retain the original sample assignments and include row indices to resolve those identifiers. The CGCNN manifests preserve the `__row<index>` suffixes used by that loader for repeated material identifiers. With those suffixes resolved, the CGCNN and main-model manifests match for the two comparison tasks.

In the archived JARVIS random partitions, repeated identifiers with identical atomic structure data occur in both training and test for 2 formation-energy, 2 optB88vdW band-gap, 2 total-energy, 1 MBJ band-gap, and 3 energy-above-hull identifiers. The reduced-formula group partition for energy above hull has no shared reduced formulas or material identifiers across partitions.

The MP modulus benchmarks use their supplied train, validation, and test input files. The C2DB formation-energy partition is the master split. For the other C2DB targets, eligible structures are selected within their original partitions according to label availability. The target-specific partitions preserve that assignment.

C2DB split manifests here are an index of the partition assignments. The C2DB training adapters also read the original preprocessing manifests distributed with the corresponding input files.

See [the dataset page](README.md) for access and file placement.
