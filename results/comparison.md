| index | accuracy | macro_f1 | size_mb | train_minutes |
|---|---|---|---|---|
| mobilenet_v3 | 0.9923 | 0.9928 | 17.1 | 3.5 |
| resnet50 | 0.9987 | 0.9988 | 94.4 | 7.8 |
| ensemble | 0.9987 | 0.9983 |  |  |

F1 per kelas:

| index | mobilenet_v3 | resnet50 | ensemble |
|---|---|---|---|
| Anthracnose | 1.0 | 1.0 | 1.0 |
| Bacterial_Canker | 1.0 | 0.9959 | 1.0 |
| Cutting_Weevil | 1.0 | 1.0 | 1.0 |
| Die_Back | 0.9915 | 1.0 | 0.9915 |
| Gall_Midge | 0.9774 | 1.0 | 1.0 |
| Healthy | 0.9948 | 0.9948 | 0.9948 |
| Powdery_Mildew | 0.9958 | 1.0 | 1.0 |
| Sooty_Mould | 0.9831 | 1.0 | 1.0 |