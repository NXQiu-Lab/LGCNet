# JARVIS-DFT 3D

The dataset is hosted at the [NIST JARVIS Figshare record](https://doi.org/10.6084/m9.figshare.6815699). Download the [2021-08-18 archive](https://ndownloader.figshare.com/files/29204826), extract `jdft_3d-8-18-2021.json`, and place it at `data/jarvis/jdft_3d-8-18-2021.json`. This archive is listed under `dft_3d_2021` in the [NIST JARVIS dataset catalog](https://pages.nist.gov/jarvis/databases/).

The SHA-256 of the uncompressed JSON used in the experiments is:

```text
084ddb3fd910b095f088906c195c5930e95510cdf18ea1361b95ffad3eb4f0eb
```

The [split manifests](splits/) cover formation energy, total energy, the optB88vdW and MBJ band gaps, and energy above the hull. The two Ehull manifests record the random and reduced-formula group partitions. Training constructs the split from the original JSON row order, target filtering, and the split seed. Use the manifests to check the assignment and refer to `source_row_indices` for repeated material IDs.

After setting up the project environment, run this example from the repository root for the Ehull random split:

```bash
SPLIT_SEED=123 bash lgcnet/scripts/jarvis/train_ehull_best_random_multiseed.sh
```

Set `DATASET_PATH` to the absolute path of the extracted JSON if the file is stored outside the repository.
