# [ICLR 2027] Do Not Cross the Boundary: Within-Class Whitening for Test-Time Adaptation [![openreview](https://myhits.vercel.app/api/hit/https%3A%2F%2Fopenreview.net%2Fforum%3Fid%3DRRmA0m7gUL?color=red&label=openreview&size=small)](https://openreview.net/forum?id=RRmA0m7gUL) [![visitors](https://myhits.vercel.app/api/hit/https%3A%2F%2Fgithub.com%2Fdelta6189%2FWithin-Class-Whitening-for-Test-Time-Adaptation%2F?color=blue&label=visitors&size=small)](https://myhits.vercel.app)

This is the official repository for **Within-Class Whitening (WCW)**, a plug-in for test-time
adaptation (TTA) that whitens the penultimate features with the class-averaged within-class
covariance estimated online from the model's own predictions. WCW needs neither backpropagation
nor source statistics, and it can be integrated into parameter-updating TTA methods (SAR, DeYO, ReCAP) or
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
The hyperparameters of Table 12 of the paper are the defaults of `main.py`:

| Hyperparameter | Default | Argument |
|:--|:--|:--|
| Warm-up | identity for the first 24 batches | `--wcw_warmup_batches 24` |
| Warm-up | identity while `N < 2D` | `--wcw_min_samples_per_dim 2` |
| Refresh of the whitening operator | every 10 batches | `--wcw_refresh_period 10` |
| Regularizer ε | 0.01 times the mean eigenvalue | `--wcw_shrinkage 0.01` |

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
| [DomainNet](http://ai.bu.edu/M3SDA/) (126-class subset) | `DOMAINNET_ROOT` (`--domainnet_root`) | `<root>/<domain>/<class>/*.jpg`; the image lists are in `dataset/domainnet126/` |

The sample orders of the label-shift scenario are included in `dataset/` for seeds 2023, 2024 and 2025.

### Model weights

- **ViT-B/16** (`vit_base_patch16_224.augreg_in21k_ft_in1k`) is downloaded by `timm` on the first run.
- **ResNet-50 GN** is expected at `models/resnet50_gn_a1h2-8fe6c4d0.pth`. Save it once:

  ```python
  import timm, torch
  m = timm.create_model('resnet50_gn.a1h_in1k', pretrained=True)
  torch.save(m.state_dict(), 'models/resnet50_gn_a1h2-8fe6c4d0.pth')
  ```

- **DomainNet-126 source models** (126 classes, one per source domain) are available as a single archive,
  [`domainnet126_source_models.tar.gz`](https://drive.google.com/file/d/1y63q-XdJv8m1GuCeDGEWBYtUCLQgy_vd/view) (1.5 GB).
  Besides the checkpoints, it contains the training code, the training logs and the train/test splits of the source models.
  Extract it and pass its `ckpt/` directory as `DOMAINNET_CHECKPOINT_DIR` (`--domainnet_checkpoint_dir`):

  ```bash
  tar xzf domainnet126_source_models.tar.gz      # creates domainnet126_source_models/
  export DOMAINNET_CHECKPOINT_DIR=$PWD/domainnet126_source_models/ckpt
  ```

  | Path in the archive | Content |
  |:--|:--|
  | `ckpt/best_domainnet126_<source>_2020_resnet50_gn_timm_pretrained_bottleneck256.pth` | ResNet-50 GN with a 256-dimensional bottleneck, 92 MB each |
  | `ckpt/best_domainnet126_<source>_2020_vitbase_timm_in21k.pth` | ViT-B/16, 328 MB each |
  | `train/` | training script, launchers and training logs |
  | `splits/` | train/test splits of the four domains (`<source>` = `real`, `sketch`, `clipart`, `painting`) |

  Both follow the DomainNet-126 protocol of [AdaContrast](https://github.com/DianCh/AdaContrast) (the same 126-class
  image lists). As in AdaContrast, the ResNet-50 GN source models have a 256-dimensional bottleneck between the pooled
  feature and the classifier; here it is a single linear layer without batch normalization, and the plug-ins act on
  the 256-dimensional bottleneck feature. ViT-B/16 keeps its plain linear head.

- The source-feature variance files of ReCAP (`utils/cov_*.npy`) are included for ImageNet and for every DomainNet-126 source model.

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

| Variable | Values | Paper | `main.py` argument |
|:--|:--|:--|:--|
| `MODEL` | `vitbase_timm`, `resnet50_gn_timm` | ViT-B/16, ResNet-50 GN | `--model` |
| `METHOD` | `source`, `sar`, `deyo`, `recap` (also `no_adapt`, `tent`, `eata`, `cotta`) | Source, SAR, DeYO, ReCAP | `--method` |
| `PLUGIN` | `none`, `wcw`, `neo`, `tca`, `mixtta` (continual: `wcw_continual`, `neo_continual`) | —, +WCW, +NEO, +TCA, +MixTTA | `--plugin_wcw`, `--plugin_tca`, `--plugin_mixtta` |
| `SCENARIO` | `normal`, `label_shifts`, `batch_size_1`, `mixed_shifts` (also `continual`) | Mild, Label shifts, Batch size 1, Mixed shifts | `--exp_type` |
| `SCENARIO` | `imagenet_r`, `imagenet_sketch` (also `domainnet`) | IN-R, IN-Sketch | `--target_dataset` |
| `SEED` | `2023`, `2024`, `2025` | the three seeds of every reported mean ± std | `--seed` |

The log and one JSON per corruption are written to `output/<MODEL>.<SCENARIO>.<METHOD>+<PLUGIN>.<SEED>/`;
a rerun skips the corruptions whose JSON already exists. A batch-size-1 run takes several hours.

A single run without the runner:

```bash
python main.py --model vitbase_timm --method deyo --plugin_wcw 1 --exp_type normal --seed 2023 \
  --data_corruption /path/to/ImageNet-C --imagenet_variants_root /path/to/imagenet_variants --data /path/to/imagenet/val
```

## Results

Top-1 accuracy (%), mean and standard deviation over three seeds. Bold values denote the best result within each block.
Since MixTTA requires parameter updates, the Source+MixTTA row is left blank.

**ResNet-50 GN** (Table 1 of the paper)

<p align="center">
<img src="./figures/main_results_resnet50_gn.png" alt="Main results on ResNet-50 GN" width="80%" />
</p>

**ViT-B/16** (Table 1 of the paper)

<p align="center">
<img src="./figures/main_results_vit_b16.png" alt="Main results on ViT-B/16" width="80%" />
</p>

The hyperparameters of every method are listed in Table 12 of the paper and are the defaults of `main.py`.

## Acknowledgment

This repository is built upon [SAR](https://github.com/mr-eggplant/SAR), [DeYO](https://github.com/Jhyun17/DeYO),
[ReCAP](https://github.com/hzcar/ReCAP), [TCA](https://github.com/youlj109/TCA) and
[MixTTA](https://github.com/delta6189/MixTTA). Thanks for their excellent projects.
