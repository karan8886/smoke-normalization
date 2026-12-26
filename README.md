# Satellite Smoke Detection Under Distribution Shift — code

Code for the paper *Satellite Smoke Detection Under Distribution Shift* (K. Pathak and E. Pathak, IEEE Access, under review).
Five backbones are trained on USTC_SmokeRS (MODIS) and tested on a second MODIS dataset (IIITDMJ_Smoke) and on GOES
imagery (GOES-Smoke). The experiments measure which adaptation steps recover the drop in accuracy: Instance Normalization
at the input, refitting the decision threshold, a linear probe, fine-tuning and LP-FT, compared with a model trained
on the target.

- GOES-Smoke data: Zenodo, DOI [10.5281/zenodo.24573852](https://doi.org/10.5281/zenodo.24573852) (CC BY 4.0).
- Licence of this code: MIT (`LICENSE`). Model checkpoints and run outputs are not included.

## Contents

| Path | Purpose |
|---|---|
| `smoke/common.py` | Model (backbone + six-class head), configurations, determinism, environment check |
| `smoke/data.py` | Loading of USTC_SmokeRS, IIITDMJ_Smoke and GOES-Smoke; training/validation/test sets |
| `splits/iiitdmj_split.json` | IIITDMJ_Smoke split: test set, validation set and groups (an image, its fog version and other very similar images share a group) |
| `splits/ustc_splits.csv` | USTC_SmokeRS split: training, validation or test set of each image, for seeds 42, 1 and 7 |
| `splits/goes_groups.csv` | GOES-Smoke group of each image (a group is placed entirely in or outside the test set) and the HMS density of each smoke tile; the split itself is given by the folders of the release |
| `splits/label_draws.csv` | Target labels of the three label draws (GOES-Smoke and IIITDMJ_Smoke fog-free): an image is in the budget-N label set if `n_min` <= N |
| `splits/matched_lrs.csv` | Learning rate selected in each run of the matched-label-budget check (Table 9) |
| `scripts/render_goes_tile.py` | Renders a tile from the raw ABI Level-1b files, given a scan and a location, with the settings used for GOES-Smoke (not needed to use the dataset; packages in `requirements-render.txt`) |
| `scripts/prepare_goes.py` | Builds the GOES array from the public GOES-Smoke release |
| `scripts/prepare_iiitdmj.py` | Builds the IIITDMJ image cache in split-file order |
| `scripts/train_source.py` | Trains a backbone on USTC_SmokeRS and stores its IIITDMJ predictions |
| `scripts/input_normalization.py` | Inference-time normalizations compared in Table 3 (CLAHE, histogram matching, min-max, z-score, dark object subtraction and others), applied to the trained MBv3 models |
| `scripts/adapt.py` | Threshold refit, linear probe, learning-rate selection, fine-tuning, LP-FT, target-trained model |
| `scripts/select_target_lr.py` | Learning-rate selection for the target-trained model |
| `tables/make_tables.py` | Tables 2, 4 and 5 and Fig. 2, from the run outputs |

## Environment

The experiments ran on single NVIDIA T4 GPUs with Python 3.13 and the versions in `requirements.txt`
(PyTorch 2.11.0 built for CUDA 12.8):

```
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The training and adaptation scripts stop if the environment differs from this; `--allow-drift` runs them anyway (for
example on a CPU), in which case results can differ slightly.

## Data

- **USTC_SmokeRS** (Ba et al., Remote Sensing 2019): publicly available at `huggingface.co/datasets/jonathan-roberts1/USTC_SmokeRS` (parquet files, checked by hash).
- **IIITDMJ_Smoke** (Chaturvedi et al., 2023): publicly available on IEEE DataPort, doi:10.21227/rmbw-3z21. Then
  `python scripts/prepare_iiitdmj.py --root <IIITDMJ_Smoke folder> --out <iiitdmj_cache>`
  (the `train/`, `val/` and `test/` folders in the paths are the dataset's own folders; the split used is the one in `splits/iiitdmj_split.json`)
- **GOES-Smoke**: download from Zenodo, then
  `python scripts/prepare_goes.py --release <GOES-Smoke_v1.0 folder> --out goes_smoke.npz`

## Reproducing the paper

Seeds are 42, 1 and 7; backbones `mbv3`, `r50`, `mobilevit`, `levit`, `vit`. Every script has `--help`.

1. **Train on USTC_SmokeRS** (per backbone `{b}_baseline` and `{b}_in`, and `mbv3_coloraug` for the color-augmented model of Table 3; per seed):
   `python scripts/train_source.py --cfg mbv3_baseline --seed 42 --ustc <USTC dir> --iiitdmj-cache <iiitdmj_cache> --out runs/source/s42`
2. **Adaptation with target labels** (per target, backbone and seed; IIITDMJ: `--dataset iiitdmj --data <iiitdmj_cache>`):
   - unadapted model, threshold refit and linear probe (N = 50–800, three label draws):
     `python scripts/adapt.py --stage free --dataset goes --data goes_smoke.npz --cfg mbv3_baseline --seed 42 --ckpt runs/source/s42/source_mbv3_baseline_s42.pt --out runs/adapt`
   - learning-rate selection (seed 42): `--stage sweep --arm ft` and `--stage sweep --arm lpft`
   - fine-tuning and LP-FT: `--stage train --arm ft --sweep-dir runs/adapt` (and `--arm lpft`)
3. **Target-trained model**: on GOES, seed 42, for each rate of the grid (3e-5, 1e-4, 3e-4):
   `python scripts/adapt.py --stage target --dataset goes --data goes_smoke.npz --cfg mbv3_baseline --seed 42 --lr 1e-4 --out runs/target`;
   `python scripts/select_target_lr.py runs/target --dataset goes` prints the selected rate or the next rate to run.
   Then run seeds 1 and 7 on GOES, and seeds 42, 1 and 7 on IIITDMJ, at the rate selected on GOES.
4. **Inference-time normalizations of Table 3** (MBv3, IIITDMJ; saves the model outputs):
   `python scripts/input_normalization.py --ckpt-dir runs/source --iiitdmj <iiitdmj_cache> --ustc <USTC dir> --out runs/input_normalization`
5. **Tables 2, 4 and 5 and Fig. 2**: `python tables/make_tables.py --runs runs --out tables_out`

## Notes

- `make_tables.py` writes the rows of Tables 2, 4 and 5 and Fig. 2 for the methods in this repository.

## Citation

Please cite the paper. All results are in the paper.
