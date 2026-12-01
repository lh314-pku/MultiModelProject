#!/bin/bash
set -u
cd /home/liruixiang/ilvad/official || exit 1
PY=/data/liruixiang/ilvad_repro/envs/ilvad/bin/python
MODEL=/data/liruixiang/ilvad_repro/models/llava-1.5-7b-hf
PLUS=/home/liruixiang/ilvad/ilvad_plus/ilvad_plus.py
EVAL=/home/liruixiang/ilvad/ilvad_plus/eval_u3_star_server.py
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

# Final Unified ILVAD-Anchor* (U3*): ZERO vocab dependency, ONLY 2 hyperparams (kv_mix=0.50, repeat_guard_n=4) + step0_clean_kv=1
U3S_FLAGS="--tilting_mode official --sink_filter 0 --candidate_gate 1 --gate_mode ilvad_anchor --kv_mix 0.50 --step0_clean_kv 1 --repeat_guard_n 4"

run_eval() {
    echo ">>> [$(date '+%F %T')] Refreshing $LOG/u3_star_eval.txt"
    "$PY" "$EVAL" > "$LOG/u3_star_eval.txt" 2>&1
}

echo "=== FINAL UNIFIED ILVAD-ANCHOR* (U3*) QUEUE START [$(date '+%F %T')] GPU=$GPU ==="

echo ">>> [1/5] FULL CHAIR Seed 0 (n=500): ILVAD-Anchor* (U3*)"
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u3_star_anchor \
    --dataset chair --seed 0 --max_samples 0 --max_new_tokens 512 \
    --alpha 5.0 --beta 0.3 --tau 5 --T 10 --layer_to_enhance $CHAIR_L $U3S_FLAGS
run_eval

echo ">>> [2/5] LLaVA-Wild (n=60): ILVAD-Anchor* (U3*)"
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u3_star_anchor \
    --dataset llava_wild --seed 0 --max_samples 0 --max_new_tokens 512 \
    --alpha 4.0 --beta 0.2 --tau 5 --T 10 --layer_to_enhance $CHAIR_L $U3S_FLAGS
run_eval

echo ">>> [3/5] POPE Adversarial (n=500): ILVAD-Anchor* (U3*)"
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u3_star_anchor \
    --dataset pope_adversarial --seed 0 --max_samples 500 --max_new_tokens 512 \
    --alpha 5.0 --beta 1.0 --tau 5 --T 10 --layer_to_enhance $POPE_L $U3S_FLAGS
run_eval

echo ">>> [4/5] POPE Popular (n=500): ILVAD-Anchor* (U3*)"
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u3_star_anchor \
    --dataset pope_popular --seed 0 --max_samples 500 --max_new_tokens 512 \
    --alpha 5.0 --beta 1.0 --tau 5 --T 10 --layer_to_enhance $POPE_L $U3S_FLAGS
run_eval

echo ">>> [5/5] POPE Random (n=500): ILVAD-Anchor* (U3*)"
"$PY" "$PLUS" --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag u3_star_anchor \
    --dataset pope_random --seed 0 --max_samples 500 --max_new_tokens 512 \
    --alpha 5.0 --beta 1.0 --tau 5 --T 10 --layer_to_enhance $POPE_L $U3S_FLAGS
run_eval

echo "=== FINAL UNIFIED ILVAD-ANCHOR* (U3*) QUEUE COMPLETE [$(date '+%F %T')] ==="
