# Do Not Cross the Boundary: Within-Class Whitening for Test-Time Adaptation

This is the official repository for **Within-Class Whitening (WCW)**, a plug-in for test-time
adaptation (TTA) that whitens the penultimate features with the class-averaged within-class
covariance estimated online from the model's own predictions. WCW needs neither backpropagation
nor source statistics, and it is attached to parameter-updating TTA methods (SAR, DeYO, ReCAP) or
to a frozen backbone.

## Overview

Domain shift elongates the covariance of each class, and existing TTA methods leave it elongated
even after adaptation, so a portion of the features of a class crosses a decision boundary and is
misclassified. WCW makes the class-averaged within-class covariance isotropic, which lowers the
probability of crossing the boundary.

<p align="center">
<img src="./figures/schematic.png" alt="Feature variation under domain shift, existing TTA and WCW" width="100%" />
</p>

WCW accumulates the global and class-wise counts and moment sums of the test features, estimates
the global mean and the class-averaged within-class covariance from them in closed form, and
transforms the penultimate feature before the fixed linear head:

<p align="center">
<img src="./figures/method_overview.png" alt="Overview of WCW" width="90%" />
</p>

The implementation is `method/WCW.py` (class `WCW`, a forward pre-hook on the classifier head).
The hyperparameters of Table 4 of the paper are the defaults of `main.py`: warm-up of 24 batches and
`N < 2D` (`--wcw_warmup_batches`, `--wcw_min_samples_per_dim`), refresh every 10 batches
(`--wcw_refresh_period`), and the regularizer 0.01 times the mean eigenvalue (`--wcw_shrinkage`).

## Getting Started

### Requirements

```bash
conda create -n wcw python=3.9 -y
conda activate wcw
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu118
pip install timm==1.0.25 einops
```

### Data

| Dataset | Path given to the runner | Layout |
|:--|:--|:--|
| [ImageNet-C](https://zenodo.org/record/2235448) | `IMAGENET_C_DIR` (`--data_corruption`) | `<root>/<corruption>/<severity>/<class>/*.JPEG` |
| [ImageNet-R](https://github.com/hendrycks/imagenet-r), [ImageNet-Sketch](https://github.com/HaohanWang/ImageNet-Sketch) | `IMAGENET_VARIANTS_ROOT` (`--imagenet_variants_root`) | `<root>/ImageNet_R/`, `<root>/ImageNet_Sketch/` |
| ImageNet validation set | `IMAGENET_VAL_DIR` (`--data`) | standard class folders; used only by EATA (Fisher matrix) |

The sample orders of the label-shift scenario are included in `dataset/` for seeds 2023, 2024 and 2025.

### Model weights

- **ViT-B/16** (`vit_base_patch16_224.augreg_in21k_ft_in1k`) is downloaded by `timm` on the first run.
- **ResNet-50 GN** is expected at `models/resnet50_gn_a1h2-8fe6c4d0.pth`. Save it once:

  ```python
  import timm, torch
  m = timm.create_model('resnet50_gn.a1h_in1k', pretrained=True)
  torch.save(m.state_dict(), 'models/resnet50_gn_a1h2-8fe6c4d0.pth')
  ```

- The source-feature variance files of ReCAP (`utils/cov_vitbase_timm.npy`, `utils/cov_resnet50_gn_timm.npy`) are included.

## Usage

All experiments of the main tables (Tables 1 and 6 of the paper) are launched through **`exp_run.sh`**.
It enumerates backbones × scenarios × methods × seeds, keeps a work queue, and runs one job per entry of
`GPUS`. Each job writes a log to `logs/main_table/<Backbone>.<Scenario>.<Method>.<seed>.log`
(for example `ViT-B16.Mild.SAR+WCW.2023.log`) and one JSON per corruption to `output/main_table/`.

```bash
export PYTHON=/path/to/env/bin/python
export IMAGENET_C_DIR=/path/to/ImageNet-C IMAGENET_VARIANTS_ROOT=/path/to/imagenet_variants IMAGENET_VAL_DIR=/path/to/imagenet/val

# Default: every method of Tables 1 and 6, both backbones, six scenarios, three seeds
GPUS="0 1 2 3" bash exp_run.sh run

# Any subset: DeYO and DeYO+WCW on ResNet-50 GN, label shifts, seed 2023
MODELS="resnet50_gn_timm" SCENARIOS="label_shifts" ARMS="deyo deyo+wcw" SEEDS="2023" GPUS="0" bash exp_run.sh run

bash exp_run.sh list      # print the job grid
bash exp_run.sh plan      # pending jobs and an estimate of the GPU-hours
```

| Variable | Values | Paper |
|:--|:--|:--|
| `MODELS` | `vitbase_timm`, `resnet50_gn_timm` | ViT-B/16, ResNet-50 GN |
| `SCENARIOS` | `normal`, `label_shifts`, `batch_size_1`, `mixed_shifts`, `imagenet_r`, `imagenet_sketch` | Mild, Label shifts, Batch size 1, Mixed shifts, IN-R, IN-Sketch |
| `ARMS` | `source`, `sar`, `deyo`, `recap`, each optionally with `+tca`, `+neo`, `+mixtta`, `+wcw` | Source, SAR, DeYO, ReCAP; +TCA, +NEO, +MixTTA, +WCW |
| `SEEDS` | `2023 2024 2025` | the three seeds of every reported mean ± std |
| `GPUS` | one worker per entry, e.g. `"0 1 2 3"` | — |

A batch-size-1 job takes several hours; up to four of them fit on one GPU (`GPUS="0 0 0 0"`).

A single run without the runner:

```bash
python main.py --model vitbase_timm --method deyo --plugin_wcw 1 --exp_type normal --seed 2023 \
  --data_corruption /path/to/ImageNet-C --imagenet_variants_root /path/to/imagenet_variants --data /path/to/imagenet/val
```

`--method {deyo, sar, recap}` selects the TTA method (`--method deyo --lr_multiplier 0` is the frozen backbone, i.e. Source),
`--plugin_wcw 1` adds WCW, `--plugin_tca 1` adds TCA, `--plugin_mixtta 1` adds MixTTA, and
`--plugin_wcw 1 --wcw_transform center_only --wcw_warmup_batches 0 --wcw_refresh_period 1` is NEO.
`--exp_type {normal, label_shifts, bs1, mix_shifts}` and `--target_dataset {imagenet_r, imagenet_sketch}` select the scenario.

## Results

`results/main_table/` holds the numbers of Tables 1, 6 and 8–10 (`results_full.md`, `_results.json`), the logs they were
generated from (`logs_main_table.tar.gz`) and the generator script. The hyperparameters of every method are listed in
Table 4 of the paper and are the defaults of `main.py`.

## Acknowledgment

This repository is built upon [SAR](https://github.com/mr-eggplant/SAR), [DeYO](https://github.com/Jhyun17/DeYO),
[ReCAP](https://github.com/hzcar/ReCAP), [TCA](https://github.com/youlj109/TCA) and
[MixTTA](https://github.com/delta6189/MixTTA). Thanks for their excellent projects.
