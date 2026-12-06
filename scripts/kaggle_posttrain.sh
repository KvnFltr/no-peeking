#!/usr/bin/env bash
# Post-training on a Kaggle 2x T4 session (launched by scripts/kaggle_job.py): one pipeline per GPU.
#
#   bash scripts/kaggle_posttrain.sh sft sft-eval seeds     # session 1 (needs the teacher rationales)
#   bash scripts/kaggle_posttrain.sh rl rl-eval             # session 2 (needs outputs/sft_hindsight-qwen0.5b)
#
# A failed step is reported and the pipeline goes on, so one crash does not cost the rest of the session.
set -u
C=configs/train
EVAL="nopeeking -v eval-adapter --batch-size 32 --config"

step() { echo "+ $1"; bash -c "$1" || echo "FAILED: $1"; }
on() {  # on <gpu> <command>...: run the commands one after another on one GPU, output prefixed with [gpuN]
  local gpu=$1; shift
  (export CUDA_VISIBLE_DEVICES=$gpu; for cmd in "$@"; do step "$cmd"; done) 2>&1 | sed -u "s/^/[gpu$gpu] /"
}

for phase in "$@"; do
  echo "=== phase $phase $(date -u +%H:%M:%S)"
  case $phase in
    sft)  # direct-label SFT is short (one-token targets): it shares GPU 1 with the control run
      on 0 "nopeeking -v train sft --config $C/sft_hindsight.yaml" &
      on 1 "nopeeking -v train sft --config $C/sft_control.yaml" "nopeeking -v train sft --config $C/sft_direct.yaml" &
      ;;
    sft-eval)  # reasoning students generate (slow); the direct student is one forward pass per filing
      on 0 "$EVAL $C/sft_hindsight.yaml" &
      on 1 "$EVAL $C/sft_control.yaml" "$EVAL $C/sft_direct.yaml" &
      ;;
    seeds)  # pre-registered: 3 seeds for the RQ2 runs (seed 0 above; seeds 1 and 2 here, one per GPU)
      for s in 1 2; do
        on $((s - 1)) \
          "nopeeking -v train sft --config $C/sft_hindsight.yaml --seed $s" "$EVAL $C/sft_hindsight.yaml --seed $s" \
          "nopeeking -v train sft --config $C/sft_control.yaml --seed $s" "$EVAL $C/sft_control.yaml --seed $s" \
          "nopeeking -v train sft --config $C/sft_direct.yaml --seed $s" "$EVAL $C/sft_direct.yaml --seed $s" &
      done
      ;;
    rl)
      on 0 "nopeeking -v train grpo --config $C/grpo_outcome.yaml" "nopeeking -v train grpo --config $C/grpo_grounded.yaml" &
      on 1 "nopeeking -v train dpo --config $C/dpo.yaml" "nopeeking -v train grpo --config $C/grpo_full.yaml" &
      ;;
    rl-eval)
      on 0 "$EVAL $C/grpo_outcome.yaml" "$EVAL $C/grpo_grounded.yaml" &
      on 1 "$EVAL $C/dpo.yaml" "$EVAL $C/grpo_full.yaml" &
      ;;
    *) echo "unknown phase $phase" ;;
  esac
  wait
done
echo "=== done $(date -u +%H:%M:%S)"
