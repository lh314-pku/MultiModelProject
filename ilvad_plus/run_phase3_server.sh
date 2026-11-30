#!/bin/bash
set -u
cd /home/liruixiang/ilvad/official || exit 1
PY=/data/liruixiang/ilvad_repro/envs/ilvad/bin/python
MODEL=/data/liruixiang/ilvad_repro/models/llava-1.5-7b-hf
PLUS=/home/liruixiang/ilvad/ilvad_plus/ilvad_plus.py
ASCD=/home/liruixiang/ilvad/ilvad_plus/ascd_runner.py
HMAP=/home/liruixiang/ilvad/ilvad_plus/hallucination-heads-score-map-top32-llava1.5.pt
BENCH=/home/liruixiang/ilvad/ilvad_plus/bench_latency_server.py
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

echo "=== PHASE 3 QUEUE START [$(date '+%F %T')] GPU=$GPU ==="

echo ">>> [1/9] Clean Idle-GPU Latency & VRAM Benchmark (CHAIR n=20)"
"$PY" "$BENCH"

echo ">>> [2/9] CHAIR n=100 Pareto refinement: Ent04 + KVMix=0.5"
"$PY" "$PLUS" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag v4_chair_ent04_kvmix05 \
    --dataset chair --seed 0 --max_samples 100 --max_new_tokens 512 \
    --alpha 5.0 --beta 0.3 --tau 5 --T 10 --layer_to_enhance $CHAIR_L \
    --tilting_mode official --sink_filter 0 --candidate_gate 1 --kv_mix 0.5 --gate_mode entropy --entropy_thresh 0.4

echo ">>> [3/9] CHAIR n=100 Pareto refinement: All + KVMix=0.25"
"$PY" "$PLUS" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag v4_chair_all_kvmix025 \
    --dataset chair --seed 0 --max_samples 100 --max_new_tokens 512 \
    --alpha 5.0 --beta 0.3 --tau 5 --T 10 --layer_to_enhance $CHAIR_L \
    --tilting_mode official --sink_filter 0 --candidate_gate 1 --kv_mix 0.25 --gate_mode all

echo ">>> [4/9] LLaVA-Wild n=60: ILVAD++ Vocab+CleanKV (a=4, b=0.2, layers=5..25)"
"$PY" "$PLUS" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag p3_wild_vocab_cleankv \
    --dataset llava_wild --seed 0 --max_samples 0 --max_new_tokens 512 \
    --alpha 4.0 --beta 0.2 --tau 5 --T 10 --layer_to_enhance $CHAIR_L \
    --tilting_mode official --sink_filter 0 --candidate_gate 1 --clean_kv 1 --gate_mode vocab

echo ">>> [5/9] LLaVA-Wild n=60: ILVAD++ All+KVMix0.5 (a=4, b=0.2, layers=5..25)"
"$PY" "$PLUS" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag p3_wild_all_kvmix05 \
    --dataset llava_wild --seed 0 --max_samples 0 --max_new_tokens 512 \
    --alpha 4.0 --beta 0.2 --tau 5 --T 10 --layer_to_enhance $CHAIR_L \
    --tilting_mode official --sink_filter 0 --candidate_gate 1 --kv_mix 0.5 --gate_mode all

echo ">>> [6/9] FULL CHAIR Seed 0 (n=500): ILVAD++ All+KVMix0.5 (Damped KV)"
"$PY" "$PLUS" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag p3_chair_all_kvmix05 \
    --dataset chair --seed 0 --max_samples 0 --max_new_tokens 512 \
    --alpha 5.0 --beta 0.3 --tau 5 --T 10 --layer_to_enhance $CHAIR_L \
    --tilting_mode official --sink_filter 0 --candidate_gate 1 --kv_mix 0.5 --gate_mode all

echo ">>> [7/9] FULL CHAIR Seed 0 (n=500): ILVAD++ Vocab+DirtyKV (Low-Rep)"
"$PY" "$PLUS" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag p3_chair_vocab_dirtykv \
    --dataset chair --seed 0 --max_samples 0 --max_new_tokens 512 \
    --alpha 5.0 --beta 0.3 --tau 5 --T 10 --layer_to_enhance $CHAIR_L \
    --tilting_mode official --sink_filter 0 --candidate_gate 1 --kv_mix 1.0 --gate_mode vocab

echo ">>> [8/9] FULL CHAIR Seed 0 (n=500): ASCD Exact (AAAI 2026)"
"$PY" "$ASCD" \
    --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag p3_ascd \
    --dataset chair --seed 0 --max_samples 0 --max_new_tokens 512 \
    --head_map "$HMAP" --pos_alpha 0.5 --neg_alpha 1.0 --neg_topk_ratio 0.1 --cd_alpha 1.0 --cd_beta 0.1

echo ">>> [9/9] POPE Random & Popular (n=500 each): ILVAD++ Vocab+CleanKV & ASCD"
for split in pope_random pope_popular; do
    "$PY" "$PLUS" \
        --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag p3_vocab_cleankv_a5 \
        --dataset "$split" --seed 0 --max_samples 500 --max_new_tokens 512 \
        --alpha 5.0 --beta 1.0 --tau 5 --T 10 --layer_to_enhance $POPE_L \
        --tilting_mode official --sink_filter 0 --candidate_gate 1 --clean_kv 1 --gate_mode vocab
    "$PY" "$ASCD" \
        --model_path "$MODEL" --device cuda:0 --output_dir "$OUT" --tag p3_ascd \
        --dataset "$split" --seed 0 --max_samples 500 --max_new_tokens 512 \
        --head_map "$HMAP" --pos_alpha 0.5 --neg_alpha 1.0 --neg_topk_ratio 0.1 --cd_alpha 1.0 --cd_beta 0.1
done

echo "=== PHASE 3 QUEUE COMPLETE [$(date '+%F %T')] ==="
