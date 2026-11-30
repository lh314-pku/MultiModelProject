#!/bin/bash
set -u
cd /home/liruixiang/ilvad/official || exit 1
PY=/data/liruixiang/ilvad_repro/envs/ilvad/bin/python
MODEL=/data/liruixiang/ilvad_repro/models/llava-1.5-7b-hf
PLUS=/home/liruixiang/ilvad/ilvad_plus/ilvad_plus.py
ASCD=/home/liruixiang/ilvad/ilvad_plus/ascd_runner.py
HMAP=/home/liruixiang/ilvad/ilvad_plus/hallucination-heads-score-map-top32-llava1.5.pt
EVAL=/home/liruixiang/ilvad/ilvad_plus/eval_v4_server.py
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

run_eval() {
    echo ">>> [$(date '+%F %T')] Running eval_v4_server.py"
    "$PY" "$EVAL" > "$LOG/wave4_eval.log" 2>&1
    echo ">>> [$(date '+%F %T')] Eval updated -> $LOG/wave4_eval.log"
}

echo "=== WAVE4+ASCD QUEUE START [$(date '+%F %T')] GPU=$GPU ==="

echo ">>> [1/10] v4_chair_vocab_kvmix05 (CHAIR n=100, vocab gate, kv_mix=0.5)"
"$PY" "$PLUS" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag v4_chair_vocab_kvmix05 \
    --dataset chair --seed 0 --max_samples 100 --max_new_tokens 512 \
    --alpha 5.0 --beta 0.3 --tau 5 --T 10 --layer_to_enhance $CHAIR_L \
    --tilting_mode official --sink_filter 0 --candidate_gate 1 --kv_mix 0.5 --gate_mode vocab
run_eval

echo ">>> [2/10] v4_chair_vocab_dirtykv (CHAIR n=100, vocab gate, kv_mix=1.0, post-fix)"
"$PY" "$PLUS" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag v4_chair_vocab_dirtykv \
    --dataset chair --seed 0 --max_samples 100 --max_new_tokens 512 \
    --alpha 5.0 --beta 0.3 --tau 5 --T 10 --layer_to_enhance $CHAIR_L \
    --tilting_mode official --sink_filter 0 --candidate_gate 1 --kv_mix 1.0 --gate_mode vocab
run_eval

echo ">>> [3/10] v4_chair_all_kvmix05 (CHAIR n=100, all steps, kv_mix=0.5)"
"$PY" "$PLUS" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag v4_chair_all_kvmix05 \
    --dataset chair --seed 0 --max_samples 100 --max_new_tokens 512 \
    --alpha 5.0 --beta 0.3 --tau 5 --T 10 --layer_to_enhance $CHAIR_L \
    --tilting_mode official --sink_filter 0 --candidate_gate 1 --kv_mix 0.5 --gate_mode all
run_eval

echo ">>> [4/10] v4_pope_cap55_a5 (POPE Adv n=500, bounded_cap=0.55, sink=1, clean_kv=1, a=5)"
"$PY" "$PLUS" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag v4_pope_cap55_a5 \
    --dataset pope_adversarial --seed 0 --max_samples 500 --max_new_tokens 512 \
    --alpha 5.0 --beta 1.0 --tau 5 --T 10 --layer_to_enhance $POPE_L \
    --tilting_mode bounded_cap --vis_mass_cap 0.55 --sink_filter 1 --candidate_gate 1 --clean_kv 1 --gate_mode vocab
run_eval

echo ">>> [5/10] v4_pope_cap55_a10 (POPE Adv n=500, bounded_cap=0.55, sink=1, clean_kv=1, a=10)"
"$PY" "$PLUS" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag v4_pope_cap55_a10 \
    --dataset pope_adversarial --seed 0 --max_samples 500 --max_new_tokens 512 \
    --alpha 10.0 --beta 1.0 --tau 5 --T 10 --layer_to_enhance $POPE_L \
    --tilting_mode bounded_cap --vis_mass_cap 0.55 --sink_filter 1 --candidate_gate 1 --clean_kv 1 --gate_mode vocab
run_eval

echo ">>> [6/10] ASCD Exact on CHAIR n=100"
"$PY" "$ASCD" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag ascd \
    --dataset chair --seed 0 --max_samples 100 --max_new_tokens 512 \
    --head_map "$HMAP" --pos_alpha 0.5 --neg_alpha 1.0 --neg_topk_ratio 0.1 --cd_alpha 1.0 --cd_beta 0.1
run_eval

echo ">>> [7/10] ASCD Exact on POPE Adv n=500"
"$PY" "$ASCD" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag ascd \
    --dataset pope_adversarial --seed 0 --max_samples 500 --max_new_tokens 512 \
    --head_map "$HMAP" --pos_alpha 0.5 --neg_alpha 1.0 --neg_topk_ratio 0.1 --cd_alpha 1.0 --cd_beta 0.1
run_eval

echo ">>> [8/10] ASCD Exact on LLaVA-Wild n=60"
"$PY" "$ASCD" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag ascd \
    --dataset llava_wild --seed 0 --max_samples 0 --max_new_tokens 512 \
    --head_map "$HMAP" --pos_alpha 0.5 --neg_alpha 1.0 --neg_topk_ratio 0.1 --cd_alpha 1.0 --cd_beta 0.1
run_eval

echo ">>> [9/10] ASCD Neg-Only (pos_alpha=0) on CHAIR n=100"
"$PY" "$ASCD" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag ascd_negonly \
    --dataset chair --seed 0 --max_samples 100 --max_new_tokens 512 \
    --head_map "$HMAP" --pos_alpha 0.0 --neg_alpha 1.0 --neg_topk_ratio 0.1 --cd_alpha 1.0 --cd_beta 0.1
run_eval

echo ">>> [10/10] ASCD Neg-Only (pos_alpha=0) on POPE Adv n=500"
"$PY" "$ASCD" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag ascd_negonly \
    --dataset pope_adversarial --seed 0 --max_samples 500 --max_new_tokens 512 \
    --head_map "$HMAP" --pos_alpha 0.0 --neg_alpha 1.0 --neg_topk_ratio 0.1 --cd_alpha 1.0 --cd_beta 0.1
run_eval

echo "=== WAVE4+ASCD QUEUE COMPLETE [$(date '+%F %T')] ==="
