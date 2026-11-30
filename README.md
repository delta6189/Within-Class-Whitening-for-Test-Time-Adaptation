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

Every experiment is launched through **`exp_run.sh`**. One call runs one experiment, selected by environment
variables, and ends in a single `python main.py` command. Set the paths at the top of the script (or export them) first.

```bash
# DeYO + WCW on ViT-B/16, mild scenario (the defaults)
GPU=0 bash exp_run.sh

# DeYO and DeYO + WCW on ResNet-50 GN under label shifts
MODEL=resnet50_gn_timm METHOD=deyo PLUGIN=none SCENARIO=label_shifts SEED=2023 GPU=0 bash exp_run.sh
MODEL=resnet50_gn_timm METHOD=deyo PLUGIN=wcw  SCENARIO=label_shifts SEED=2023 GPU=0 bash exp_run.sh

# DomainNet-126, real -> clipart
SCENARIO=domainnet DOMAINNET_SOURCE=real DOMAINNET_TARGET=clipart GPU=0 bash exp_run.sh

# One row of the main tables over the three seeds
for seed in 2023 2024 2025; do METHOD=sar PLUGIN=wcw SEED=$seed GPU=0 bash exp_run.sh; done
```

| Variable | Values | Paper |
|:--|:--|:--|
| `MODEL` | `vitbase_timm`, `resnet50_gn_timm` | ViT-B/16, ResNet-50 GN |
| `METHOD` | `source`, `sar`, `deyo`, `recap` (also `no_adapt`, `tent`, `eata`, `cotta`) | Source, SAR, DeYO, ReCAP |
| `PLUGIN` | `none`, `wcw`, `neo`, `tca`, `mixtta` (continual: `wcw_continual`, `neo_continual`) | —, +WCW, +NEO, +TCA, +MixTTA |
| `SCENARIO` | `normal`, `label_shifts`, `batch_size_1`, `mixed_shifts`, `imagenet_r`, `imagenet_sketch` (also `continual`, `domainnet`) | Mild, Label shifts, Batch size 1, Mixed shifts, IN-R, IN-Sketch |
| `SEED` | `2023`, `2024`, `2025` | the three seeds of every reported mean ± std |

The log and one JSON per corruption are written to `output/<MODEL>.<SCENARIO>.<METHOD>+<PLUGIN>.<SEED>/`;
a rerun skips the corruptions whose JSON already exists. A batch-size-1 run takes several hours.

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

Top-1 accuracy (%), mean and standard deviation over three seeds. Bold values denote the best result within each block.
Since MixTTA requires parameter updates, the Source+MixTTA row is left blank.

**ResNet-50 GN** (Table 1 of the paper)

<p align="center">
<img src="./figures/main_results_resnet50_gn.png" alt="Main results on ResNet-50 GN" width="80%" />
</p>

**ViT-B/16** (Table 6 of the paper)

<p align="center">
<img src="./figures/main_results_vit_b16.png" alt="Main results on ViT-B/16" width="80%" />
</p>

The hyperparameters of every method are listed in Table 4 of the paper and are the defaults of `main.py`.

## Acknowledgment

This repository is built upon [SAR](https://github.com/mr-eggplant/SAR), [DeYO](https://github.com/Jhyun17/DeYO),
[ReCAP](https://github.com/hzcar/ReCAP), [TCA](https://github.com/youlj109/TCA) and
[MixTTA](https://github.com/delta6189/MixTTA). Thanks for their excellent projects.
