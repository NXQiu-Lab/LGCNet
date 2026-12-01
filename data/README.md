# Datasets

The original datasets are available through their upstream Figshare records. The LGCNet code, preprocessing scripts, and [experiment split manifests](SPLITS.md) are maintained in this GitHub repository. Each setup guide lists the input files, expected locations, and training commands.

| Dataset | Figshare source | Setup |
| --- | --- | --- |
| JARVIS-DFT 3D | [NIST JARVIS Figshare record](https://doi.org/10.6084/m9.figshare.6815699) · [2021-08-18 download](https://ndownloader.figshare.com/files/29204826) | [JARVIS setup](jarvis/README.md) |
| Materials Project | [MEGNet JSON download](https://ndownloader.figshare.com/files/26724977) · [Matformer elastic modulus data](https://figshare.com/projects/Bulk_and_shear_datasets/165430) | [Materials Project setup](mp/README.md) |
| C2DB | [Official DTU Figshare record](https://data.dtu.dk/articles/dataset/Computational_2D_Materials_Database_C2DB_/14616660) | [C2DB setup](c2db/README.md) |

Use the checksums in the split manifests to identify the experimental input files. The C2DB training workflow requires a prepared subset. See the C2DB guide for its file layout and the status of those files.
