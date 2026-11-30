#!/bin/bash
# =============================================================================
# exp_run.sh — experiment runner (one worker per GPUS entry, work queue, resume)
#
#   One job = (model, scenario, arm, seed), executed through main.py.
#
#   bash exp_run.sh list      # print the job list
#   bash exp_run.sh plan      # pending / total per scenario and a GPU-hour estimate
#   bash exp_run.sh run       # run everything that is pending

#   MODELS     vitbase_timm resnet50_gn_timm
#   ARMS       <baseline> or <baseline>+<plugin>
#              baseline: source | no_adapt | tent | eata | sar | deyo | recap | cotta
#              plugin  : tca | neo | neo_continual | mixtta | wcw | wcw_continual
#   SCENARIOS  normal label_shifts batch_size_1 mixed_shifts continual imagenet_r imagenet_sketch 
#              <source>_to_<target> (DomainNet-126; real, sketch, clipart, painting)
#   Job name   <Backbone>.<Scenario>.<Method>.<seed>, e.g. ViT-B16.Mild.SAR+WCW.2023
#
#   Method hyper-parameters are the main.py defaults (paper Table 4).
# =============================================================================
set -u

# ── paths and job space (environment variables) ────────────────────────────
REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
PYTHON=${PYTHON:-/home1/irteam/conda_envs/mytta/bin/python}   # python of the environment
IMAGENET_C_DIR=${IMAGENET_C_DIR:-/data/tta/ImageNet_Family/ImageNet_C}   # <root>/<corruption>/<severity>/
IMAGENET_VARIANTS_ROOT=${IMAGENET_VARIANTS_ROOT:-/data/tta/ImageNet_Family}   # parent of ImageNet_R / ImageNet_Sketch
IMAGENET_VAL_DIR=${IMAGENET_VAL_DIR:-/data/tta/ImageNet_Family/ImageNet_v1}   # ImageNet validation set (EATA Fisher matrix)
export DOMAINNET_ROOT=${DOMAINNET_ROOT:-/data/tta/domainnet126}   # <root>/<domain>/<class>/*.jpg
DOMAINNET_CHECKPOINT_DIR=${DOMAINNET_CHECKPOINT_DIR:-$REPO_ROOT/models/domainnet126}   # DomainNet-126 source models
GPUS=${GPUS:-"0"}   # one worker per entry; "0 0 0 0" = 4 workers on GPU 0
SEEDS=${SEEDS:-"2023 2024 2025"}
MODELS=${MODELS:-"vitbase_timm resnet50_gn_timm"}
SCENARIOS=${SCENARIOS:-"normal label_shifts batch_size_1 mixed_shifts imagenet_r imagenet_sketch"}
ARMS=${ARMS:-"source source+tca source+neo source+wcw  sar sar+tca sar+neo sar+wcw  deyo deyo+tca deyo+neo deyo+wcw  recap recap+tca recap+neo recap+wcw"}
DATALOADER_WORKERS=${DATALOADER_WORKERS:-8}   # per job
EXTRA_FLAGS=${EXTRA_FLAGS:-""}   # appended to every job

OUTPUT_DIR=${OUTPUT_DIR:-$REPO_ROOT/output/main_table}   # result json per corruption, DONE flags
LOG_DIR=${LOG_DIR:-$REPO_ROOT/logs/main_table}   # one log per job
QUEUE_DIR=$OUTPUT_DIR/queue
mkdir -p "$OUTPUT_DIR" "$LOG_DIR" "$QUEUE_DIR"

# ── arm flags ──────────────────────────────────────────────────────────────
baseline_flags() {
  case "$1" in
    source)   echo "--method deyo --lr_multiplier 0" ;;   # frozen backbone
    no_adapt) echo "--method no_adapt" ;;   # source model without a method wrapper
    tent)     echo "--method tent" ;;
    eata)     echo "--method eata" ;;
    sar)      echo "--method sar" ;;
    deyo)     echo "--method deyo" ;;
    recap)    echo "--method recap" ;;
    cotta)    echo "--method cotta" ;;
    *) echo "UNKNOWN_BASELINE_$1" >&2; return 1 ;;
  esac
}
plugin_flags() {
  case "$1" in
    "")     echo "--plugin_wcw 0" ;;   # baseline alone
    tca)    echo "--plugin_tca 1" ;;
    neo)    echo "--plugin_wcw 1 --wcw_transform center_only --wcw_warmup_batches 0 --wcw_refresh_period 1" ;;
    neo_continual) echo "--plugin_wcw 1 --wcw_transform center_only --wcw_warmup_batches 0 --wcw_refresh_period 1 --wcw_decay 0.9" ;;   # NEO-Continual: rho 0.9
    mixtta) echo "--plugin_wcw 0 --plugin_mixtta 1" ;;
    wcw)    echo "--plugin_wcw 1" ;;
    wcw_continual) echo "--plugin_wcw 1 --wcw_decay 0.99" ;;   # WCW-Continual: rho 0.99
    *) echo "UNKNOWN_PLUGIN_$1" >&2; return 1 ;;
  esac
}
arm_flags() {
  local baseline=${1%%+*} plugin="" baseline_flag_string plugin_flag_string
  [ "$1" != "$baseline" ] && plugin=${1#*+}
  baseline_flag_string=$(baseline_flags "$baseline") || return 1
  plugin_flag_string=$(plugin_flags "$plugin") || return 1
  echo "$baseline_flag_string $plugin_flag_string"
}

# ── scenario flags ─────────────────────────────────────────────────────────
scenario_flags() {
  local domainnet_source domainnet_target domainnet_domain
  case "$1" in
    normal)          echo "--exp_type normal" ;;   # Mild
    label_shifts)    echo "--exp_type label_shifts --imbalance_ratio 500000" ;;   # Label shifts
    batch_size_1)    echo "--exp_type bs1" ;;   # Batch size 1
    mixed_shifts)    echo "--exp_type mix_shifts" ;;   # Mixed shifts
    imagenet_r)      echo "--exp_type normal --target_dataset imagenet_r" ;;
    imagenet_sketch) echo "--exp_type normal --target_dataset imagenet_sketch" ;;
    continual)       echo "--exp_type normal --continual 1" ;;   # 15 corruptions in order, no reset
    # DomainNet-126: <source>_to_<target>
    *_to_*)          domainnet_source=${1%%_to_*}; domainnet_target=${1##*_to_}
                     for domainnet_domain in "$domainnet_source" "$domainnet_target"; do
                       case "$domainnet_domain" in real|sketch|clipart|painting) ;; *) echo "UNKNOWN_SCENARIO_$1" >&2; return 1 ;; esac
                     done
                     echo "--exp_type normal --domainnet_source $domainnet_source --target_dataset domainnet_$domainnet_target --domainnet_checkpoint_dir $DOMAINNET_CHECKPOINT_DIR" ;;
    *) echo "UNKNOWN_SCENARIO_$1" >&2; return 1 ;;
  esac
}
# ── job names in the paper's terms ─────────────────────────────────────────
paper_model()    { case "$1" in vitbase_timm) echo "ViT-B16" ;; resnet50_gn_timm) echo "ResNet-50-GN" ;; *) echo "$1" ;; esac; }
paper_scenario() { case "$1" in normal) echo "Mild" ;; label_shifts) echo "Label-shifts" ;; batch_size_1) echo "Batch-size-1" ;; mixed_shifts) echo "Mixed-shifts" ;;
                               imagenet_r) echo "IN-R" ;; imagenet_sketch) echo "IN-Sketch" ;; continual) echo "Continual" ;; *) echo "$1" ;; esac; }
paper_method()   { local baseline=${1%%+*} plugin="" b p; [ "$1" != "$baseline" ] && plugin=${1#*+}
                   case "$baseline" in source) b="Source" ;; sar) b="SAR" ;; deyo) b="DeYO" ;; recap) b="ReCAP" ;; tent) b="Tent" ;; eata) b="EATA" ;; cotta) b="CoTTA" ;; *) b="$baseline" ;; esac
                   case "$plugin" in "") p="" ;; tca) p="+TCA" ;; neo) p="+NEO" ;; neo_continual) p="+NEO-C" ;; mixtta) p="+MixTTA" ;; wcw) p="+WCW" ;; wcw_continual) p="+WCW-C" ;; *) p="+$plugin" ;; esac
                   echo "$b$p"; }
paper_job_name() { echo "$(paper_model "$2").$(paper_scenario "$3").$(paper_method "$1").$4"; }

known_model() {
  case "$1" in
    vitbase_timm|resnet50_gn_timm) return 0 ;;
    *) echo "UNKNOWN_MODEL_$1" >&2; return 1 ;;
  esac
}

# ── job list: scenario, job name, model, main.py flags (tab-separated) ─────
emit_jobs() {
  local model scenario arm seed scenario_flag_string arm_flag_string
  for model in $MODELS; do
    known_model "$model" || continue
    for scenario in $SCENARIOS; do
      scenario_flag_string=$(scenario_flags "$scenario") || continue
      for arm in $ARMS; do
        arm_flag_string=$(arm_flags "$arm") || continue
        for seed in $SEEDS; do
          printf '%s\t%s\t%s\t%s %s --seed %s%s\n' "$scenario" "$(paper_job_name "$arm" "$model" "$scenario" "$seed")" "$model" \
                 "$scenario_flag_string" "$arm_flag_string" "$seed" "${EXTRA_FLAGS:+ $EXTRA_FLAGS}"
        done
      done
    done
  done
}

# done = DONE flag, or a log whose last `acc1s are [...]` has 1 or 15 entries
already_done() {
  local job_name=$1
  [ -f "$OUTPUT_DIR/DONE_$job_name" ] && return 0
  [ -f "$LOG_DIR/$job_name.log" ] || return 1
  awk -F'acc1s are \\[' '/acc1s are \[/{vector=$2} END{
        if (vector=="") exit 1; count=split(vector, values, ","); exit (count==1 || count==15) ? 0 : 1 }' "$LOG_DIR/$job_name.log"
}
pending_jobs() {
  local scenario job_name model flags
  emit_jobs | while IFS=$'\t' read -r scenario job_name model flags; do
    already_done "$job_name" && continue
    printf '%s\t%s\t%s\t%s\n' "$scenario" "$job_name" "$model" "$flags"
  done
}

# ── one job ────────────────────────────────────────────────────────────────
run_one() {
  local gpu=$1 job_name=$2 model=$3 flags=$4
  already_done "$job_name" && return 0
  cd "$REPO_ROOT" || return 1
  { echo "=== $(date '+%Y-%m-%d %H:%M:%S') job $job_name | backbone $(paper_model "$model") (--model $model) | main.py flags: $flags"; } >> "$LOG_DIR/$job_name.log"
  CUDA_VISIBLE_DEVICES=$gpu $PYTHON main.py --gpu "$gpu" \
    --model "$model" \
    --data_corruption "$IMAGENET_C_DIR" --imagenet_variants_root "$IMAGENET_VARIANTS_ROOT" --data "$IMAGENET_VAL_DIR" \
    --workers "$DATALOADER_WORKERS" \
    --results_dir "$OUTPUT_DIR/res_$job_name" \
    --output "$OUTPUT_DIR/$job_name" \
    $flags >> "$LOG_DIR/$job_name.log" 2>&1 && touch "$OUTPUT_DIR/DONE_$job_name"
}

# ── work queue: the first idle worker takes the next job ───────────────────
worker() {
  local gpu=$1 line scenario job_name model flags
  while :; do
    line=$(flock "$QUEUE_DIR/lock" -c "head -1 '$QUEUE_DIR/todo' 2>/dev/null; sed -i '1d' '$QUEUE_DIR/todo' 2>/dev/null")
    [ -z "${line:-}" ] && break
    IFS=$'\t' read -r scenario job_name model flags <<< "$line"
    echo "[gpu$gpu][$scenario] START $job_name  $(date +%H:%M:%S)"
    run_one "$gpu" "$job_name" "$model" "$flags"
    if [ -f "$OUTPUT_DIR/DONE_$job_name" ]; then
      echo "[gpu$gpu][$scenario] DONE  $job_name  $(grep -h 'acc1s are' "$LOG_DIR/$job_name.log" | tail -1)"
    else
      echo "[gpu$gpu][$scenario] FAIL  $job_name  -> $LOG_DIR/$job_name.log"
    fi
  done
}

# GPU-hours per job (RTX A6000, four concurrent jobs)
gpu_hours_per_job() { case "$1" in
  vitbase_timm:normal|vitbase_timm:mixed_shifts|vitbase_timm:continual) echo 1.5 ;;
  vitbase_timm:label_shifts) echo 3.0 ;;
  vitbase_timm:batch_size_1) echo 6.3 ;;
  vitbase_timm:imagenet_r|vitbase_timm:imagenet_sketch) echo 0.4 ;;
  resnet50_*:normal|resnet50_*:mixed_shifts|resnet50_*:continual) echo 0.6 ;;
  resnet50_*:label_shifts) echo 1.15 ;;
  resnet50_*:batch_size_1) echo 2.9 ;;
  resnet50_*:imagenet_r|resnet50_*:imagenet_sketch) echo 0.2 ;;
  *) echo 1.0 ;; esac; }

case "${1:-plan}" in
  list) emit_jobs | awk -F'\t' '{printf "%-16s %-58s %-22s %s\n", $1, $2, $3, $4}'
        echo "---"; echo "total jobs: $(emit_jobs | wc -l)" ;;

  plan) echo "scenario           pending / total   est.GPU-h(pending)"; total_hours=0
        for scenario in $SCENARIOS; do
          total_jobs=$(SCENARIOS=$scenario emit_jobs | wc -l); pending=$(SCENARIOS=$scenario pending_jobs | wc -l)
          hours=$(SCENARIOS=$scenario pending_jobs | awk -F'\t' '{print $3":"$1}' \
              | while read -r key; do gpu_hours_per_job "$key"; done | awk '{sum+=$1} END{printf "%.1f", sum+0}')
          total_hours=$(awk -v a="$total_hours" -v b="$hours" 'BEGIN{printf "%.1f", a+b}')
          printf "  %-16s %4d / %4d          %6s\n" "$scenario" "$pending" "$total_jobs" "$hours"
        done
        worker_count=$(echo $GPUS | wc -w); echo "---"
        echo "pending total: $(pending_jobs | wc -l)  |  workers: $GPUS ($worker_count)"
        echo "est. total   : ${total_hours} GPU-h  ->  $(awk -v t="$total_hours" -v g="$worker_count" 'BEGIN{printf "%.1f", t/g}') h wall-clock" ;;

  run)  touch "$QUEUE_DIR/lock"
        pending_jobs > "$QUEUE_DIR/todo"
        pending=$(wc -l < "$QUEUE_DIR/todo")
        [ "$pending" -eq 0 ] && { echo "nothing pending"; exit 0; }
        echo "exp_run: $pending jobs over workers [$GPUS] $(date)"
        nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
        for gpu in $GPUS; do worker "$gpu" & done
        wait
        wanted=$(emit_jobs | wc -l)
        finished=$(emit_jobs | cut -f2 | while read -r job_name; do already_done "$job_name" && echo x; done | wc -l)
        echo "exp_run finished $(date) — DONE $finished / $wanted"
        [ "$finished" -lt "$wanted" ] && { echo "MISSING:"; emit_jobs | cut -f2 | while read -r job_name; do already_done "$job_name" || echo "  $job_name"; done; }
        exit 0 ;;

  *) echo "usage: bash exp_run.sh {list|plan|run}"; exit 2 ;;
esac
