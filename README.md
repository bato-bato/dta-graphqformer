# DTA-GraphQFormer & G-Retriever

This repository extends [**G-Retriever** (He et al., NeurIPS 2024)](https://arxiv.org/abs/2402.07630) with **DTA-GraphQFormer** (*Directional Triplet-Aware Graph Q-Former with Two-Stage Multi-Positive Alignment*) for Knowledge Graph-to-Text Generation (**WebNLG**), alongside a multi-source **Tourism Knowledge Base Enrichment Pipeline**.

---

## Core Research Method: DTA-GraphQFormer (`src/model/qformer_graph_llm.py`)

To overcome the **single-token pooling bottleneck** and **directional symmetry loss** of standard Graph-to-LLM adapters (such as G-Retriever's single mean-pooled graph token), DTA-GraphQFormer introduces four tightly integrated components:

1. **Gated Residual Node Fusion**: Combines raw local SBERT entity embeddings $X$ with multi-hop structural node representations $H^{\text{gnn}}$ from a residual `LayerNorm`-stabilized Graph Transformer (`src/model/gnn.py`) via a learned per-dimension gate $\tilde{H} = \text{LN}(W_{\text{raw}} X + \sigma(g) \odot W_{\text{gnn}} H^{\text{gnn}})$.
2. **Asymmetric Directional Triplet Fusion**: Models directed knowledge graph relations $(s, r, o)$ explicitly with learned source/target role embeddings $[h_s + r_{\text{src}} ; e_r ; h_o + r_{\text{dst}}]$, preventing subject–object relation flipping.
3. **Compact Multi-Layer Bottleneck Q-Former with Scale-Matched Projection**: Runs $L$ Pre-Norm Self-/Cross-Attention blocks over hierarchical memory $[\text{Nodes} ; \text{Directed Triplets} ; \text{Global Graph}]$ in a compact bottleneck dimension ($d_q = 768$, cutting adapter parameters by ~10× vs. operating directly in $D_{\text{llm}} = 4096$), followed by an LLM projection initialized to match the LLM's real word embedding standard deviation.
4. **Two-Stage Multi-Positive Alignment Training**:
   - **Stage 1 (Alignment Pre-training)**: Bypasses the LLM decoder and aligns the $K$ Q-Former query tokens with contextual SBERT target sentence embeddings using **BLIP-2 Max-Similarity InfoNCE**, **Graph-Aware False-Negative Masking** (handling multi-lexicalization duplicate graphs in WebNLG), and **Query Orthogonality Diversity Regularization**.
   - **Stage 2 (Instruction Fine-tuning + Privileged Offline Top-K KD)**: Jointly optimizes Causal Language Modeling + **Privileged Cross-Modal & Cross-Scale Top-K Knowledge Distillation** (`src/utils/kd_loss.py`, `extract_teacher_logits.py`) from a large Teacher (e.g., `Qwen3-32B` seeing explicit textual KG triplets) into the compact `DTA-GraphQFormer` Student (seeing only 32 graph soft tokens) via an exact **$(K+1)$-bucket Jensen-Shannon Divergence** (with full-vocabulary tail hallucination penalty) + auxiliary ITC + Query Diversity.

---

## Environment Setup

```bash
conda create --name graph_qformer python=3.10 -y
conda activate graph_qformer

# Install PyTorch & PyG matching your CUDA version, then:
pip install -r requirements.txt
```

---

## Running DTA-GraphQFormer on WebNLG

### 1. Preprocess WebNLG (Multi-Reference Targets + Batched SBERT Graph & Target Embeddings)
```bash
python -m src.dataset.preprocess.web_nlg
```

### 2. [Option 4 — Recommended] Extract Privileged 32B Teacher Top-K Logits Cache (Once, ~350 MB)
*Teacher and Student must share the same tokenizer family (`qwen3_32b -> qwen3_8b/14b` or `qwen2.5_32b -> qwen2.5_3b/7b/14b`).*
```bash
python extract_teacher_logits.py \
  --teacher_model_name qwen3_32b \
  --quantization auto \
  --finetune_epochs 1 \
  --kd_top_k 64 \
  --batch_size 16 \
  --eval_teacher \
  --num_beams 4
```

### 3. Stage 1 — Contrastive Alignment Pre-training (`batch_size >= 2` required; `B=128` recommended on G4)
```bash
python train.py \
  --dataset web_nlg \
  --model_name qformer_graph_llm \
  --llm_model_name qwen3_14b \
  --llm_frozen True \
  --quantization auto \
  --attn_implementation auto \
  --stage 1 \
  --batch_size 128 \
  --grad_steps 1 \
  --lr 1e-4 \
  --num_epochs 5
```

### 4. Stage 2 — Instruction Fine-tuning + Privileged Top-K JSD Distillation (Full BF16 + LoRA all-linear `r=16`)
```bash
python train.py \
  --dataset web_nlg \
  --model_name qformer_graph_llm \
  --llm_model_name qwen3_14b \
  --llm_frozen False \
  --quantization auto \
  --attn_implementation auto \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_target_modules all \
  --stage 2 \
  --teacher_cache output/teacher_cache/teacher_topk_qwen3_32b_k64.pt \
  --lambda_kd 0.5 \
  --kd_temp 2.0 \
  --kd_loss_type jsd \
  --batch_size 8 \
  --grad_steps 2 \
  --eval_batch_size 16 \
  --lr 3e-5 \
  --num_epochs 5 \
  --num_beams 4
```

### 5. Evaluation & Controlled Ablations
All WebNLG evaluations report standardized **Corpus-level Multi-Reference BLEU-4** (plus official **SacreBLEU** when installed), **Multi-Ref ROUGE-L**, and **Multi-Ref chrF**:
```bash
# Evaluate a trained KD checkpoint on the test split
python inference.py --dataset web_nlg --model_name qformer_graph_llm --llm_model_name qwen3_14b --llm_frozen False --teacher_cache output/teacher_cache/teacher_topk_qwen3_32b_k64.pt --num_beams 4

# Re-score an existing prediction file
python fast_eval.py --pred_file output/web_nlg/<predictions>.csv

# Run full Option 4 benchmark + paper ablation suite (Teacher 32B -> Student 14B/8B + all 8 ablations)
bash run_qformer.sh qwen3_32b qwen3_14b 0
```

---

## Tourism Knowledge Base Enrichment Pipeline

Enriches hierarchical entity nodes from `kb_full_export_2026-08-23.json` into fact-dense English prose for downstream KG construction:

```bash
# 1. Intrinsic LLM knowledge synthesis
python extract_node_knowledge.py --llm_model qwen2.5_14b --load_in_4bit

# 2. Parent-aware Wikipedia retrieval + LLM verification + synthesis
export WIKI_USER_AGENT="MyResearchBot/1.0 (https://example.org)"
python extract_wiki_knowledge.py --llm_model qwen2.5_14b --load_in_4bit

# 3. Multi-source tourism web retrieval + LLM verification + synthesis
export SERPAPI_KEY="your_serpapi_key_here"   # never hardcode API keys in source files
python extract_web_knowledge.py --llm_model qwen2.5_14b --load_in_4bit
```

---

## Running Unit & Regression Tests

```bash
python -m unittest discover -s tests -v
```

---

## Original G-Retriever Baselines & Citation

To reproduce the original G-Retriever baselines on `expla_graphs`, `scene_graphs`, and `webqsp`, see `run.sh`.

```bibtex
@inproceedings{
  he2024gretriever,
  title={G-Retriever: Retrieval-Augmented Generation for Textual Graph Understanding and Question Answering},
  author={Xiaoxin He and Yijun Tian and Yifei Sun and Nitesh V Chawla and Thomas Laurent and Yann LeCun and Xavier Bresson and Bryan Hooi},
  booktitle={The Thirty-eighth Annual Conference on Neural Information Processing Systems},
  year={2024},
  url={https://openreview.net/forum?id=MPJ3oXtTZl}
}
```
