#!/bin/bash
set -u
cd /home/liruixiang/ilvad/official || exit 1
PY=/data/liruixiang/ilvad_repro/envs/ilvad/bin/python
MODEL=/data/liruixiang/ilvad_repro/models/llava-1.5-7b-hf
PLUS=/home/liruixiang/ilvad/ilvad_plus/ilvad_plus.py
EVAL=/home/liruixiang/ilvad/ilvad_plus/eval_overnight_anchor.py
OUT=/data/liruixiang/ilvad_repro/outputs_ilvad_plus
LOG=/data/liruixiang/ilvad_repro/logs
export HF_HOME=/data/liruixiang/ilvad_repro/hf
export TRANSFORMERS_OFFLINE=1
export DISABLE_TORCH_COMPILE=1
export PYTHONUNBUFFERED=1

GPU="${1:-8}"
export CUDA_VISIBLE_DEVICES="$GPU"

CHAIR_L=$(seq -s ' ' 5 25)
POPE_L=$(seq -s ' ' 0 30)

# Single unified ILVAD-Anchor hyperparameters (IDENTICAL across CHAIR, POPE, Wild!)
U1_FLAGS="--tilting_mode official --sink_filter 0 --candidate_gate 1 --gate_mode adaptive_anchor --entropy_thresh 0.40 --anchor_href 0.60 --kv_mix 0.50 --step0_clean_kv 1 --repeat_guard_n 4"
U2_FLAGS="--tilting_mode official --sink_filter 0 --candidate_gate 1 --gate_mode adaptive_anchor --entropy_thresh 0.20 --anchor_href 0.45 --kv_mix 0.50 --step0_clean_kv 1 --repeat_guard_n 4"

run_eval() {
    echo ">>> [$(date '+%F %T')] Refreshing $LOG/overnight_anchor_eval.txt"
    "$PY" "$EVAL" > "$LOG/overnight_anchor_eval.txt" 2>&1
}

echo "=== OVERNIGHT UNIFIED ILVAD-ANCHOR QUEUE START [$(date '+%F %T')] GPU=$GPU ==="

echo ">>> [1/12] CHAIR n=100: U1 ILVAD-Anchor (H>=0.40, Href=0.60, RG=4)"
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u1_anchor_h04 \
    --dataset chair --seed 0 --max_samples 100 --max_new_tokens 512 \
    --alpha 5.0 --beta 0.3 --tau 5 --T 10 --layer_to_enhance $CHAIR_L $U1_FLAGS
run_eval

echo ">>> [2/12] CHAIR n=100: U2 ILVAD-Anchor (H>=0.20, Href=0.45, RG=4)"
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u2_anchor_h02 \
    --dataset chair --seed 0 --max_samples 100 --max_new_tokens 512 \
    --alpha 5.0 --beta 0.3 --tau 5 --T 10 --layer_to_enhance $CHAIR_L $U2_FLAGS
run_eval

echo ">>> [3/12] CHAIR n=100 Ablation: U3 All+KVMix0.5 + RepeatGuard4"
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u3_all05_rg4 \
    --dataset chair --seed 0 --max_samples 100 --max_new_tokens 512 \
    --alpha 5.0 --beta 0.3 --tau 5 --T 10 --layer_to_enhance $CHAIR_L \
    --tilting_mode official --sink_filter 0 --candidate_gate 1 --gate_mode all --kv_mix 0.50 --step0_clean_kv 1 --repeat_guard_n 4
run_eval

echo ">>> [4/12] LLaVA-Wild n=60: U1 & U2 ILVAD-Anchor"
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u1_anchor_h04 \
    --dataset llava_wild --seed 0 --max_samples 0 --max_new_tokens 512 \
    --alpha 4.0 --beta 0.2 --tau 5 --T 10 --layer_to_enhance $CHAIR_L $U1_FLAGS
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u2_anchor_h02 \
    --dataset llava_wild --seed 0 --max_samples 0 --max_new_tokens 512 \
    --alpha 4.0 --beta 0.2 --tau 5 --T 10 --layer_to_enhance $CHAIR_L $U2_FLAGS
run_eval

echo ">>> [5/12] POPE Adversarial n=500: U1 & U2 ILVAD-Anchor"
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u1_anchor_h04 \
    --dataset pope_adversarial --seed 0 --max_samples 500 --max_new_tokens 512 \
    --alpha 5.0 --beta 1.0 --tau 5 --T 10 --layer_to_enhance $POPE_L $U1_FLAGS
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u2_anchor_h02 \
    --dataset pope_adversarial --seed 0 --max_samples 500 --max_new_tokens 512 \
    --alpha 5.0 --beta 1.0 --tau 5 --T 10 --layer_to_enhance $POPE_L $U2_FLAGS
run_eval

echo ">>> [6/12] POPE Popular & Random n=500: U1 ILVAD-Anchor"
for split in pope_popular pope_random; do
    "$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u1_anchor_h04 \
        --dataset "$split" --seed 0 --max_samples 500 --max_new_tokens 512 \
        --alpha 5.0 --beta 1.0 --tau 5 --T 10 --layer_to_enhance $POPE_L $U1_FLAGS
done
run_eval

echo ">>> [7/12] FULL CHAIR Seed 0 (n=500): U1 ILVAD-Anchor (H>=0.40)"
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u1_anchor_h04 \
    --dataset chair --seed 0 --max_samples 0 --max_new_tokens 512 \
    --alpha 5.0 --beta 0.3 --tau 5 --T 10 --layer_to_enhance $CHAIR_L $U1_FLAGS
run_eval

echo ">>> [8/12] FULL CHAIR Seed 0 (n=500): U2 ILVAD-Anchor (H>=0.20)"
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u2_anchor_h02 \
    --dataset chair --seed 0 --max_samples 0 --max_new_tokens 512 \
    --alpha 5.0 --beta 0.3 --tau 5 --T 10 --layer_to_enhance $CHAIR_L $U2_FLAGS
run_eval

echo ">>> [9/12] POPE Popular & Random n=500: U2 ILVAD-Anchor"
for split in pope_popular pope_random; do
    "$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u2_anchor_h02 \
        --dataset "$split" --seed 0 --max_samples 500 --max_new_tokens 512 \
        --alpha 5.0 --beta 1.0 --tau 5 --T 10 --layer_to_enhance $POPE_L $U2_FLAGS
done
run_eval

echo ">>> [10/12] Safe-Cap Check on POPE Adv n=500: U1 + Cap55 + Sink (a=5 & a=10)"
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u1_anchor_cap55_a5 \
    --dataset pope_adversarial --seed 0 --max_samples 500 --max_new_tokens 512 \
    --alpha 5.0 --beta 1.0 --tau 5 --T 10 --layer_to_enhance $POPE_L \
    --tilting_mode bounded_cap --vis_mass_cap 0.55 --sink_filter 1 --candidate_gate 1 \
    --gate_mode adaptive_anchor --entropy_thresh 0.40 --anchor_href 0.60 --kv_mix 0.50 --step0_clean_kv 1 --repeat_guard_n 4
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u1_anchor_cap55_a10 \
    --dataset pope_adversarial --seed 0 --max_samples 500 --max_new_tokens 512 \
    --alpha 10.0 --beta 1.0 --tau 5 --T 10 --layer_to_enhance $POPE_L \
    --tilting_mode bounded_cap --vis_mass_cap 0.55 --sink_filter 1 --candidate_gate 1 \
    --gate_mode adaptive_anchor --entropy_thresh 0.40 --anchor_href 0.60 --kv_mix 0.50 --step0_clean_kv 1 --repeat_guard_n 4
run_eval

echo "=== OVERNIGHT UNIFIED ILVAD-ANCHOR QUEUE COMPLETE [$(date '+%F %T')] ==="
