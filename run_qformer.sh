#!/usr/bin/env bash
# ==============================================================================
# Full Option 4 Paper Pipeline on Google Cloud G4 (RTX PRO 6000 Blackwell 48/96GB)
#   Privileged Cross-Modal & Cross-Scale Offline Top-K Knowledge Distillation:
#     32B Privileged Teacher (sees explicit textual KG triplets)
#       --> Compact 8B/14B DTA-GraphQFormer Student (sees ONLY 32 graph soft tokens)
#
# Usage:
#   bash run_qformer.sh qwen3_32b qwen3_14b 0     # Flagship: Qwen3-32B -> Qwen3-14B
#   bash run_qformer.sh qwen3_32b qwen3_8b 0      # Compact Edge: Qwen3-32B -> Qwen3-8B
#   bash run_qformer.sh qwen2.5_32b qwen2.5_14b 0 # Qwen2.5 Family: 32B -> 14B
#   bash run_qformer.sh qwen2.5_32b qwen2.5_7b 0  # Qwen2.5 Family: 32B -> 7B
# ==============================================================================
set -euo pipefail

TEACHER="${1:-qwen3_32b}"
STUDENT="${2:-qwen3_14b}"
SEED="${3:-0}"
S1_BS="${4:-128}"
S2_BS="${5:-8}"
S2_GRAD="${6:-2}"
KD_TOPK="${7:-64}"
TEACHER_CACHE="output/teacher_cache/teacher_topk_${TEACHER}_k${KD_TOPK}.pt"

echo "=== [0/4] Preprocess WebNLG (Multi-Ref + Batched SBERT node/edge/target embeddings) ==="
python -m src.dataset.preprocess.web_nlg

echo "=== [1/4] Privileged Teacher ($TEACHER): Fine-tune LoRA + Upper-Bound Test Eval + Extract Top-$KD_TOPK Cache ==="
if [ ! -f "$TEACHER_CACHE" ]; then
  python extract_teacher_logits.py \
    --teacher_model_name "$TEACHER" \
    --quantization auto \
    --attn_implementation auto \
    --finetune_epochs 1 \
    --finetune_batch_size 8 \
    --finetune_grad_steps 2 \
    --teacher_lr 2e-5 \
    --kd_top_k "$KD_TOPK" \
    --batch_size 16 \
    --eval_teacher \
    --eval_batch_size 16 \
    --num_beams 4 \
    --seed "$SEED"
else
  echo "⏩ Found existing Teacher Top-K cache: $TEACHER_CACHE"
fi

echo "=== [2/4] Student ($STUDENT) Stage 1: Multi-Positive BLIP-2 Contrastive Alignment Pre-training (B=$S1_BS) ==="
python train.py \
  --dataset web_nlg \
  --model_name qformer_graph_llm \
  --llm_model_name "$STUDENT" \
  --llm_frozen True \
  --quantization auto \
  --attn_implementation auto \
  --stage 1 \
  --batch_size "$S1_BS" \
  --grad_steps 1 \
  --lr 1e-4 \
  --num_epochs 5 \
  --warmup_epochs 0.5 \
  --qformer_hidden_dim 768 \
  --qformer_num_layers 3 \
  --num_query_tokens 32 \
  --seed "$SEED"

echo "=== [3/4] Student ($STUDENT) Stage 2: Full DTA-GraphQFormer + Privileged Top-$KD_TOPK JSD KD ==="
python train.py \
  --dataset web_nlg \
  --model_name qformer_graph_llm \
  --llm_model_name "$STUDENT" \
  --llm_frozen False \
  --quantization auto \
  --attn_implementation auto \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_target_modules all \
  --stage 2 \
  --teacher_cache "$TEACHER_CACHE" \
  --lambda_kd 0.5 \
  --kd_temp 2.0 \
  --kd_loss_type jsd \
  --batch_size "$S2_BS" \
  --grad_steps "$S2_GRAD" \
  --eval_batch_size 16 \
  --lr 3e-5 \
  --num_epochs 5 \
  --warmup_epochs 0.5 \
  --max_txt_len 256 \
  --max_new_tokens 128 \
  --num_beams 4 \
  --length_penalty 1.0 \
  --qformer_hidden_dim 768 \
  --qformer_num_layers 3 \
  --num_query_tokens 32 \
  --seed "$SEED"

echo "=== [4/4] Controlled Paper Ablation Suite (Component + KD Divergence Ablations) ==="
for ABL in no_kd no_gnn no_triplets no_role_emb no_itc no_div no_graph; do
  echo "--- Running Ablation: $ABL ---"
  python train.py \
    --dataset web_nlg \
    --model_name qformer_graph_llm \
    --llm_model_name "$STUDENT" \
    --llm_frozen False \
    --quantization auto \
    --attn_implementation auto \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_target_modules all \
    --stage 2 \
    --teacher_cache "$TEACHER_CACHE" \
    --lambda_kd 0.5 \
    --kd_temp 2.0 \
    --kd_loss_type jsd \
    --ablation_mode "$ABL" \
    --batch_size "$S2_BS" \
    --grad_steps "$S2_GRAD" \
    --eval_batch_size 16 \
    --lr 3e-5 \
    --num_epochs 5 \
    --warmup_epochs 0.5 \
    --max_txt_len 256 \
    --max_new_tokens 128 \
    --num_beams 4 \
    --qformer_hidden_dim 768 \
    --qformer_num_layers 3 \
    --num_query_tokens 32 \
    --seed "$SEED"
done

echo "--- Running Ablation: Pure Graph Soft-Tokens + Privileged KD (without Entity Names in Prompt) ---"
python train.py \
  --dataset web_nlg \
  --model_name qformer_graph_llm \
  --llm_model_name "$STUDENT" \
  --llm_frozen False \
  --quantization auto \
  --attn_implementation auto \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_target_modules all \
  --stage 2 \
  --teacher_cache "$TEACHER_CACHE" \
  --lambda_kd 0.5 \
  --kd_temp 2.0 \
  --kd_loss_type jsd \
  --no_entity_hint \
  --batch_size "$S2_BS" \
  --grad_steps "$S2_GRAD" \
  --eval_batch_size 16 \
  --lr 3e-5 \
  --num_epochs 5 \
  --warmup_epochs 0.5 \
  --max_txt_len 256 \
  --max_new_tokens 128 \
  --num_beams 4 \
  --qformer_hidden_dim 768 \
  --qformer_num_layers 3 \
  --num_query_tokens 32 \
  --seed "$SEED"
