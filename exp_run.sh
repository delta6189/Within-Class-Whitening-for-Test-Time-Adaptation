#!/usr/bin/env bash
### ─── WCW: single entry point for all experiments ────────────────────────────
# One call runs one experiment: (MODEL, METHOD, PLUGIN, SCENARIO, SEED).
#   METHOD=deyo PLUGIN=wcw SCENARIO=label_shifts GPU=0 bash exp_run.sh
### ───────────────────────────────────────────────────────────────────────────

### Core configuration ###
GPU=${GPU:-0}
MODEL=${MODEL:-vitbase_timm}            # vitbase_timm | resnet50_gn_timm
METHOD=${METHOD:-deyo}                  # source | no_adapt | tent | eata | sar | deyo | recap | cotta
PLUGIN=${PLUGIN:-wcw}                   # none | wcw | wcw_continual | neo | neo_continual | tca | mixtta
SCENARIO=${SCENARIO:-normal}            # normal | label_shifts | batch_size_1 | mixed_shifts | continual
                                        # | imagenet_r | imagenet_sketch | domainnet
SEED=${SEED:-2023}
DOMAINNET_SOURCE=${DOMAINNET_SOURCE:-real}       # SCENARIO=domainnet: real | sketch | clipart | painting
DOMAINNET_TARGET=${DOMAINNET_TARGET:-clipart}    # SCENARIO=domainnet: real | sketch | clipart | painting

### Paths ###
PYTHON=${PYTHON:-/home1/irteam/conda_envs/mytta/bin/python}
IMAGENET_C_DIR=${IMAGENET_C_DIR:-/data/tta/ImageNet_Family/ImageNet_C}            # <root>/<corruption>/<severity>/
IMAGENET_VARIANTS_ROOT=${IMAGENET_VARIANTS_ROOT:-/data/tta/ImageNet_Family}       # parent of ImageNet_R / ImageNet_Sketch
IMAGENET_VAL_DIR=${IMAGENET_VAL_DIR:-/data/tta/ImageNet_Family/ImageNet_v1}       # ImageNet validation set (EATA Fisher matrix)
DOMAINNET_ROOT=${DOMAINNET_ROOT:-/data/tta/domainnet126}                          # <root>/<domain>/<class>/*.jpg
DOMAINNET_CHECKPOINT_DIR=${DOMAINNET_CHECKPOINT_DIR:-/home1/irteam/TTA/domainnet126_source_models/ckpt}   # DomainNet-126 source models
OUTPUT_DIR=${OUTPUT_DIR:-./output/$MODEL.$SCENARIO.$METHOD+$PLUGIN.$SEED}         # log and one result json per corruption

### Method (source = frozen backbone) ###
case "$METHOD" in
    source) METHOD_FLAGS="--method deyo --lr_multiplier 0" ;;
    *)      METHOD_FLAGS="--method $METHOD" ;;
esac

### Plug-in ###
NEO_FLAGS="--plugin_wcw 1 --wcw_transform center_only --wcw_warmup_batches 0 --wcw_refresh_period 1 --wcw_gamma 0"
case "$PLUGIN" in
    none)          PLUGIN_FLAGS="--plugin_wcw 0" ;;
    wcw)           PLUGIN_FLAGS="--plugin_wcw 1" ;;
    wcw_continual) PLUGIN_FLAGS="--plugin_wcw 1 --wcw_decay 0.99" ;;
    neo)           PLUGIN_FLAGS="$NEO_FLAGS" ;;
    neo_continual) PLUGIN_FLAGS="$NEO_FLAGS --wcw_decay 0.9 --wcw_official_neo_continual 1" ;;
    tca)           PLUGIN_FLAGS="--plugin_tca 1" ;;
    mixtta)        PLUGIN_FLAGS="--plugin_wcw 0 --plugin_mixtta 1" ;;
    *) echo "unknown PLUGIN=$PLUGIN"; exit 2 ;;
esac

### Scenario ###
case "$SCENARIO" in
    normal)          SCENARIO_FLAGS="--exp_type normal" ;;                                  # Mild
    label_shifts)    SCENARIO_FLAGS="--exp_type label_shifts --imbalance_ratio 500000" ;;   # Label shifts
    batch_size_1)    SCENARIO_FLAGS="--exp_type bs1" ;;                                     # Batch size 1
    mixed_shifts)    SCENARIO_FLAGS="--exp_type mix_shifts" ;;                              # Mixed shifts
    continual)       SCENARIO_FLAGS="--exp_type normal --continual 1" ;;                    # 15 corruptions in order, no reset
    imagenet_r)      SCENARIO_FLAGS="--exp_type normal --target_dataset imagenet_r" ;;
    imagenet_sketch) SCENARIO_FLAGS="--exp_type normal --target_dataset imagenet_sketch" ;;
    domainnet)       SCENARIO_FLAGS="--exp_type normal --domainnet_source $DOMAINNET_SOURCE --target_dataset domainnet_$DOMAINNET_TARGET" ;;
    *) echo "unknown SCENARIO=$SCENARIO"; exit 2 ;;
esac

echo "GPU=$GPU  Model=$MODEL  Method=$METHOD  Plugin=$PLUGIN  Scenario=$SCENARIO  Seed=$SEED"

CUDA_VISIBLE_DEVICES=$GPU $PYTHON -u main.py \
    --gpu $GPU --model $MODEL --seed $SEED \
    $METHOD_FLAGS \
    $PLUGIN_FLAGS \
    $SCENARIO_FLAGS \
    --data "$IMAGENET_VAL_DIR" --data_corruption "$IMAGENET_C_DIR" --imagenet_variants_root "$IMAGENET_VARIANTS_ROOT" \
    --domainnet_root "$DOMAINNET_ROOT" --domainnet_checkpoint_dir "$DOMAINNET_CHECKPOINT_DIR" \
    --output "$OUTPUT_DIR" --results_dir "$OUTPUT_DIR"
