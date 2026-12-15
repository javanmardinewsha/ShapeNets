# Data access

| Case | Input and setup |
|---|---|
| BFO | [Zenodo 4555979](https://doi.org/10.5281/zenodo.4555979), Ghosh, Nelson, Ziatdinov and Kalinin, CC BY 4.0. Full notebook fetches and checks the image/parameter files. Set `BFO_QUARTER_RAW` to the verified raw directory and `BFO_QUARTER_ROOT` for outputs. The controlled check needs no experimental data. |
| Graphene | [Numerical conversion, Zenodo 4885132](https://doi.org/10.5281/zenodo.4885132), M. Ziatdinov, CC BY 4.0. Original [ORNL STEM dataset](https://doi.org/10.13139/ORNLNCCS/1773705) by O. Dyck. The notebook checks the 1,243,323,939-byte archive against the published MD5. Set `GRAPHENE_ARCHIVE_PATH` to reuse a verified file. |
| PZT phase | Contact the corresponding authors for access from the trajectory-lithography project, subject to the providers’ approval. Set `TRAJECTORY_PROJECT` to that project root. Required: `PFM_Initial_Data_Descriptors/snapshot_verified/campaign/*PZTO_LDART_*.ibw` (14 scans), `Shape_Operator_Litho/results/synthetic_mixed/weights.pt`, and `Shape_Operator_Litho/results/E3_pzto111_orientation.json`. |
| PZT amplitude | Obtain the supplied `striped_images_dataset` folder or ZIP with its native files and `image_manifest.csv`. Set `SHAPENETS_PZT_DATA` to that path. The optional `SHAPENETS_PZT_LEDGER` points to the acquisition ledger. The archive check verifies array hashes, shape and dtype. |
| Particles | Contact the corresponding authors to request the contributor [CSSAS mixed-alloy archive](https://drive.google.com/file/d/15phzchCUBtWoar-FP8GWnu1E9mTkul_y/view). The required EMD fields are 0146, 0111 and 0139. Place them under `SHAPENETS_PARTICLE_DATA` or rename them `cssas_0146.emd`, `cssas_0111.emd` and `cssas_0139.emd` in that directory. |

Requests to use or redistribute PZT and particle images are subject to the data providers’ approval. Raw data, output images from those datasets, and the circulation draft are outside the Git snapshot.
