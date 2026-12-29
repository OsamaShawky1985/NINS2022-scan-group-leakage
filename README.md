# NINS2022 scan-group leakage

Code and non-image data for the paper:

> O. Shawky, M. Abdel-Kader, W. Mohammed. "Reconstructing Scan Groups from Slice Metadata: Evaluation Leakage and Limited Generalization of Transfer Learning for Brain Tumor Detection on NINS2022." *International Journal of Intelligent Engineering and Systems* (under review).

The repository contains no images. Obtain the NINS2022 dataset from its original publication, then check that your copy matches ours with `dataset_fingerprint.py --check`.

Release hash of the copy used in the paper: `c0191498004814b6fe04021c99a00593` (5,285 files, 37 folders).

## Contents

| Folder | Contents |
|---|---|
| `code/` | All scripts, in the order below |
| `data/` | Folder-to-label mapping (Table A1), group manifest, dataset fingerprint, duplicate classes, de-duplicated slice list |
| `results/` | Group split, fold composition (Table A2), out-of-fold predictions for every run, seed and fold, run settings |

## Reproducing the paper

Run from `code/`. Python 3.12. Feature extraction and the MLP heads use TensorFlow; fine-tuning, logistic regression and the MIL model use PyTorch.

| Step | Script | Output | Paper |
|---|---|---|---|
| 1 | `dataset_fingerprint.py --root <NINS2022>` | `data/fingerprint.csv` | Data availability |
| 2 | `reconstruct_groups.py --root <NINS2022>` | `data/manifest.csv` (130 groups) | Section 3.2, Fig. 1 |
| 3 | `find_duplicates.py` | `data/duplicates.csv`, `data/exclude_list.csv` | Sections 3.3, 4.1 |
| 4 | `p1_gap_validation.py` | gap statistics, image continuity, conservative groups | Section 4.1 |
| 5 | `extract_features.py --backbone vgg16 / resnet50 / densenet121` | frozen features | Section 3.4 |
| 6 | `p1_rerun_heads.py` | `results/split_group.csv`, `fold_composition.csv`, `preds.csv` | Sections 3.5, 4.2–4.5 |
| 7 | `p1_extra_models.py`, `p1_finetune_torch.py` | `preds_extra.csv`, `preds_finetune.csv` | Section 4.3 |
| 8 | `p1_eval_reruns.py` | Tables 3–5 (bootstrap, paired differences, operating points) | Sections 3.6, 4.2–4.5 |
| 9 | `p1_make_fig1_fig4.py`, `p1_make_fig5.py` | Figures 1, 4, 5 | — |

Seeds: 42, 43 and 44 (fine-tuning: 42). The fold assignment is deterministic. Each script lists its options with `--help`.

## License

Code: MIT (see `LICENSE`). The NINS2022 images are not redistributed and remain under the terms of the original dataset.
