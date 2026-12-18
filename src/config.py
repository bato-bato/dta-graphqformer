import argparse
import os


def csv_list(string):
    if string is None or string == "":
        return None
    return string.split(',')


def parse_args_llama():
    parser = argparse.ArgumentParser(description="G-Retriever & DTA-GraphQFormer")

    parser.add_argument("--model_name", type=str, default='graph_llm')
    parser.add_argument("--project", type=str, default="project_g_retriever")
    parser.add_argument("--wandb_mode", type=str, default=os.environ.get("WANDB_MODE", "online"), choices=["online", "offline", "disabled"])
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--dataset", type=str, default='expla_graphs')
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--graph_lr", type=float, default=0.0, help="Optional separate LR for GNN/Q-Former/projector (0 = same as --lr)")
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--patience", type=float, default=2)
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping norm")
    parser.add_argument("--lora_warmup_ratio", type=float, default=0.0, help="Fraction of Stage 2 steps to keep LoRA frozen while warm-starting graph adapter (e.g. 0.25)")
    parser.add_argument("--hint_dropout", type=float, default=0.0, help="Training-only probability of dropping WebNLG entity hint to prevent text-shortcut collapse (e.g. 0.3)")
    parser.add_argument("--run_tag", type=str, default="", help="Optional suffix tag for checkpoint and prediction filenames (e.g. 'v3')")

    # Model Training
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_steps", type=int, default=2)

    # Learning Rate Scheduler
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--warmup_epochs", type=float, default=1)

    # Inference & Validation
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--val_eval_samples", type=int, default=200, help="Max validation samples for BLEU during Stage 2 (0 = all)")
    parser.add_argument("--max_train_samples", type=int, default=0, help="Optional cap on train samples for fast smoke tests (0 = all)")
    parser.add_argument("--max_val_samples", type=int, default=0, help="Optional cap on val samples for fast smoke tests (0 = all)")
    parser.add_argument("--max_test_samples", type=int, default=0, help="Optional cap on test samples for fast smoke tests (0 = all)")
    parser.add_argument("--preview_every", type=int, default=1000, help="Log qualitative greedy preview every N train steps (0 = disable)")
    parser.add_argument("--num_beams", type=int, default=1, help="Beam search width for final test inference (e.g. 4)")
    parser.add_argument("--length_penalty", type=float, default=1.0, help="Length penalty for beam search (e.g. 1.2)")
    parser.add_argument("--no_repeat_ngram_size", type=int, default=0, help="Optional n-gram repeat ban (default 0 so valid entity mentions are never blocked)")

    # LLM / Precision / LoRA / Hardware
    parser.add_argument("--llm_model_name", type=str, default='7b')
    parser.add_argument("--llm_model_path", type=str, default='')
    parser.add_argument("--llm_frozen", type=str, default='True')
    parser.add_argument(
        "--quantization",
        type=str,
        default="auto",
        choices=["auto", "bf16", "fp16", "4bit"],
        help="auto: uses full BF16 when GPU VRAM fits (e.g. G4 48/96GB, A100), else 4-bit NF4 QLoRA",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="auto",
        choices=["auto", "sdpa", "flash_attention_2", "eager"],
        help="Attention backend (auto selects fast PyTorch SDPA on modern GPUs like Blackwell G4)",
    )
    parser.add_argument("--grad_ckpt", action="store_true", help="Enable gradient checkpointing on LLM backbone (helpful for 32B BF16)")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank (default 16 for strong KG-to-text adaptation)")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha scaling")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="all",
        choices=["all", "qv"],
        help="'all': all 7 attention+MLP linear projections; 'qv': q_proj & v_proj only",
    )
    parser.add_argument("--llm_num_virtual_tokens", type=int, default=10)
    parser.add_argument("--stage", type=int, default=2, choices=[1, 2], help="Stage 1: Contrastive Pre-training, Stage 2: Instruction Fine-tuning")
    parser.add_argument("--stage1_ckpt", type=str, default="", help="Path to Stage 1 pretrained checkpoint")
    parser.add_argument("--resume", action="store_true", help="Resume training from best saved checkpoint")
    parser.add_argument("--ckpt_path", type=str, default="", help="Specific checkpoint file path to resume or evaluate from")
    parser.add_argument("--output_dir", type=str, default='output')
    parser.add_argument("--max_txt_len", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument(
        "--max_memory",
        type=csv_list,
        default=None,
        help="Optional per-GPU memory cap in GiB (e.g. '90,90'). Default None uses full detected VRAM (e.g. 96GB G4).",
    )

    # Q-Former & Alignment related (DTA-GraphQFormer)
    parser.add_argument("--num_query_tokens", type=int, default=32)
    parser.add_argument("--qformer_hidden_dim", type=int, default=768, help="Compact bottleneck dim inside Q-Former (BLIP-2 style)")
    parser.add_argument("--qformer_num_layers", type=int, default=3, help="Number of stacked Q-Former Transformer blocks")
    parser.add_argument("--qformer_num_heads", type=int, default=8, help="Attention heads in Q-Former")
    parser.add_argument("--qformer_dropout", type=float, default=0.1, help="Dropout in Q-Former")
    parser.add_argument("--itc_dim", type=int, default=512, help="Shared contrastive projection dimension")
    parser.add_argument("--lambda_itc", type=float, default=0.1, help="Weight of auxiliary ITC contrastive loss in Stage 2")
    parser.add_argument("--lambda_div", type=float, default=0.01, help="Weight of query orthogonality diversity loss")

    # Option 4: Privileged Cross-Modal & Cross-Scale Offline Top-K Knowledge Distillation
    parser.add_argument("--teacher_cache", type=str, default="", help="Path to offline Privileged Teacher Top-K cache (.pt) from extract_teacher_logits.py")
    parser.add_argument("--lambda_kd", type=float, default=0.5, help="Weight of Privileged Top-K KD loss in Stage 2")
    parser.add_argument("--kd_temp", type=float, default=2.0, help="Distillation softmax temperature tau")
    parser.add_argument(
        "--kd_loss_type",
        type=str,
        default="jsd",
        choices=["jsd", "forward_kl", "reverse_kl"],
        help="Divergence for (K+1)-bucket Top-K KD (jsd recommended for generative NLG)",
    )

    # Ablation switches for paper experiments
    parser.add_argument(
        "--ablation_mode",
        type=str,
        default="full",
        choices=["full", "no_graph", "no_gnn", "no_triplets", "no_role_emb", "no_itc", "no_div", "no_kd", "no_native_res", "no_bidir"],
        help="Controlled ablation study mode for QFormerGraphLLM",
    )
    parser.add_argument(
        "--no_entity_hint",
        action="store_true",
        help="For WebNLG ablation: omit entity names from text prompt (pure soft-token graph-to-text)",
    )
    parser.add_argument(
        "--include_desc",
        action="store_true",
        help="Include textual retrieved subgraph (`desc`) in QFormerGraphLLM prompt (recommended for Graph QA: expla_graphs, webqsp, scene_graphs)",
    )

    # GNN related
    parser.add_argument("--gnn_model_name", type=str, default='gt')
    parser.add_argument("--gnn_num_layers", type=int, default=4)
    parser.add_argument("--gnn_in_dim", type=int, default=1024)
    parser.add_argument("--gnn_hidden_dim", type=int, default=1024)
    parser.add_argument("--gnn_num_heads", type=int, default=4)
    parser.add_argument("--gnn_dropout", type=float, default=0.1)

    args = parser.parse_args()
    return args
