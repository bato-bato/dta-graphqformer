import contextlib
import math
import random
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
try:
    from torch_scatter import scatter
except ImportError:
    from torch_geometric.utils import scatter
from src.model.gnn import load_gnn_model
from src.utils.kd_loss import compute_topk_kd_loss_torch
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

IGNORE_INDEX = -100

LORA_ALL_LINEAR_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
LORA_QV_MODULES = ["q_proj", "v_proj"]


def resolve_quantization_mode(requested_mode, model_name, model_path, total_vram_gb=None, bf16_supported=True):
    """
    Automatically selects Full BF16 on high-VRAM GPUs (e.g., G4 48GB/96GB, A100 80GB)
    for 2-3x faster training and zero quantization loss, falling back to 4-bit NF4 QLoRA
    when VRAM is limited relative to model scale.
    """
    if requested_mode in ("bf16", "fp16", "4bit"):
        return requested_mode

    if total_vram_gb is None:
        return "4bit"

    combined = f"{model_name} {model_path}".lower()
    if any(tag in combined for tag in ("32b", "34b", "30b")):
        min_vram_for_bf16 = 82.0  # Fits smoothly on single 96GB G4 Blackwell (with grad_ckpt)
    elif any(tag in combined for tag in ("14b", "13b", "12b")):
        min_vram_for_bf16 = 42.0  # Fits smoothly on 48GB / 96GB G4
    else:
        min_vram_for_bf16 = 22.0  # 3B-8B fits smoothly in BF16 on 24GB / 48GB / 96GB

    if total_vram_gb >= min_vram_for_bf16:
        return "bf16" if bf16_supported else "fp16"
    return "4bit"


def strip_thinking_blocks(text):
    """Removes any residual <think>...</think> reasoning tags (e.g. from Qwen3 dense backbones)."""
    cleaned = re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>")[0]
    return cleaned.strip()


class GraphQFormerLayer(nn.Module):
    """Single Pre-Norm Q-Former Transformer block: Self-Attn -> Cross-Attn -> FFN."""

    def __init__(self, hidden_dim, num_heads=8, dropout=0.1, ffn_mult=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * ffn_mult, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, queries, kv_tensor, key_padding_mask):
        q_norm = self.norm1(queries)
        q_self, _ = self.self_attn(query=q_norm, key=q_norm, value=q_norm, need_weights=False)
        queries = queries + self.drop1(q_self)

        q_norm2 = self.norm2(queries)
        q_cross, _ = self.cross_attn(
            query=q_norm2,
            key=kv_tensor,
            value=kv_tensor,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        queries = queries + self.drop2(q_cross)

        queries = queries + self.ffn(self.norm3(queries))
        return queries


class GraphQFormerModule(nn.Module):
    """
    Directional Triplet-Aware Graph Q-Former (DTA-GraphQFormer).

    Operates in a compact bottleneck dimension `hidden_dim` (following BLIP-2) across
    `num_layers` Pre-Norm Transformer blocks, then projects the K refined query tokens
    into `llm_dim` matched to the LLM input embedding variance.
    """

    def __init__(
        self,
        gnn_in_dim,
        gnn_hidden_dim,
        llm_dim=4096,
        hidden_dim=768,
        num_query_tokens=32,
        num_layers=3,
        num_heads=8,
        dropout=0.1,
        target_embed_std=0.02,
        ablation_mode='full',
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"qformer_hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads}).")

        self.hidden_dim = hidden_dim
        self.llm_dim = llm_dim
        self.num_query_tokens = num_query_tokens
        self.ablation_mode = ablation_mode

        # 1. Learnable Query Tokens in compact bottleneck space
        self.query_tokens = nn.Parameter(torch.empty(1, num_query_tokens, hidden_dim))
        nn.init.normal_(self.query_tokens, std=0.02)

        # 2. Directional Role Embeddings for Asymmetric Edge Modeling (Source vs Target)
        self.source_role_emb = nn.Parameter(torch.empty(1, hidden_dim))
        self.target_role_emb = nn.Parameter(torch.empty(1, hidden_dim))
        nn.init.normal_(self.source_role_emb, std=0.02)
        nn.init.normal_(self.target_role_emb, std=0.02)

        # 3. Structural Token-Type Embeddings: 0=Node, 1=Directed Triplet, 2=Global Graph
        self.token_type_emb = nn.Embedding(3, hidden_dim)
        nn.init.normal_(self.token_type_emb.weight, std=0.02)

        # 4. Gated Residual Node Fusion (Local Raw SBERT + Multi-hop GNN Node Features)
        self.raw_node_proj = nn.Linear(gnn_in_dim, hidden_dim)
        self.gnn_node_proj = nn.Linear(gnn_hidden_dim, hidden_dim)
        self.node_gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.node_norm = nn.LayerNorm(hidden_dim)

        # 5. Edge & Asymmetric Triplet Fusion: [Node_src + r_src ; Edge ; Node_dst + r_dst] -> hidden_dim
        self.raw_edge_proj = nn.Linear(gnn_in_dim, hidden_dim)
        self.triplet_proj = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 6. Global Graph Feature Projection (GELU + LayerNorm instead of saturating Sigmoid)
        global_in_dim = gnn_in_dim if ablation_mode == 'no_gnn' else gnn_hidden_dim
        self.gnn_graph_proj = nn.Sequential(
            nn.Linear(global_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.norm_kv = nn.LayerNorm(hidden_dim)

        # 7. Stacked Pre-Norm Q-Former Transformer Layers
        self.layers = nn.ModuleList([
            GraphQFormerLayer(hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(hidden_dim)

        # 8. Embedding-Scale-Matched Projection to LLM Hidden Space
        self.llm_proj = nn.Linear(hidden_dim, llm_dim)
        proj_init_std = max(1e-4, float(target_embed_std) / math.sqrt(hidden_dim))
        nn.init.normal_(self.llm_proj.weight, mean=0.0, std=proj_init_std)
        nn.init.zeros_(self.llm_proj.bias)

        # 9. Native-Space Residual Cross-Attention (NS-RCA): routes native LLM word embeddings
        # directly into the K soft-token slots without a 4096->768->4096 zero-shot bottleneck.
        self.use_native_res = ablation_mode not in ('no_native_res', 'no_graph')
        self.route_q = nn.Linear(hidden_dim, hidden_dim)
        self.route_k = nn.Linear(hidden_dim, hidden_dim)
        self.native_triplet_edge_logit = nn.Parameter(torch.tensor(1.4))  # sigmoid(1.4) ~= 0.80 edge weight
        self.native_res_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, graphs, n_embeds, g_embeds, native_node_embeds=None, native_edge_embeds=None):
        device = g_embeds.device
        batch_size = g_embeds.shape[0]
        dtype = self.raw_node_proj.weight.dtype

        x_raw = graphs.x.to(device=device, dtype=dtype)
        n_embeds = n_embeds.to(device=device, dtype=dtype)
        g_embeds = g_embeds.to(device=device, dtype=dtype)

        global_type = self.token_type_emb.weight[2].unsqueeze(0)
        proj_g_embeds = self.gnn_graph_proj(g_embeds) + global_type  # [B, hidden_dim]

        raw_n = self.raw_node_proj(x_raw)
        if self.ablation_mode == 'no_gnn':
            fused_nodes = self.node_norm(raw_n)
        else:
            gnn_n = self.gnn_node_proj(n_embeds)
            gate = torch.sigmoid(self.node_gate(torch.cat([raw_n, gnn_n], dim=-1)))
            fused_nodes = self.node_norm(raw_n + gate * gnn_n)

        node_type = self.token_type_emb.weight[0].unsqueeze(0)
        node_tokens = fused_nodes + node_type

        has_edges = (
            self.ablation_mode != 'no_triplets'
            and hasattr(graphs, 'edge_attr')
            and graphs.edge_attr is not None
            and graphs.edge_attr.numel() > 0
            and hasattr(graphs, 'edge_index')
            and graphs.edge_index is not None
            and graphs.edge_index.numel() > 0
        )
        if has_edges:
            edge_attr = graphs.edge_attr.to(device=device, dtype=dtype)
            proj_edges = self.raw_edge_proj(edge_attr)
            src_idx = graphs.edge_index[0].long()
            dst_idx = graphs.edge_index[1].long()

            if self.ablation_mode == 'no_role_emb':
                src_feats = fused_nodes[src_idx]
                dst_feats = fused_nodes[dst_idx]
            else:
                src_feats = fused_nodes[src_idx] + self.source_role_emb
                dst_feats = fused_nodes[dst_idx] + self.target_role_emb

            triplets = torch.cat([src_feats, proj_edges, dst_feats], dim=-1)
            triplet_type = self.token_type_emb.weight[1].unsqueeze(0)
            proj_triplets = self.triplet_proj(triplets) + triplet_type
            edge_batch = graphs.batch[src_idx]
        else:
            proj_triplets = None
            edge_batch = None

        native_active = (
            self.use_native_res
            and native_node_embeds is not None
            and native_node_embeds.shape[0] == graphs.x.shape[0]
            and native_node_embeds.shape[-1] == self.llm_dim
            and (
                (not has_edges)
                or (
                    native_edge_embeds is not None
                    and native_edge_embeds.shape[0] == graphs.edge_attr.shape[0]
                    and native_edge_embeds.shape[-1] == self.llm_dim
                )
            )
        )
        if native_active:
            nat_nodes = native_node_embeds.to(device=device, dtype=dtype)
            nat_global = scatter(nat_nodes, graphs.batch, dim=0, reduce='mean', dim_size=batch_size)
            if has_edges:
                nat_edges = native_edge_embeds.to(device=device, dtype=dtype)
                w_e = torch.sigmoid(self.native_triplet_edge_logit)
                w_n = 0.5 * (1.0 - w_e)
                nat_triplets = w_e * nat_edges + w_n * (nat_nodes[src_idx] + nat_nodes[dst_idx])
            else:
                nat_triplets = None
        else:
            nat_nodes = None
            nat_global = None
            nat_triplets = None

        # Fast vectorized bincount+split avoids per-sample GPU boolean mask syncs
        node_counts = torch.bincount(graphs.batch, minlength=batch_size).tolist()
        node_splits = torch.split(node_tokens, node_counts, dim=0)
        if proj_triplets is not None:
            edge_counts = torch.bincount(edge_batch, minlength=batch_size).tolist()
            edge_splits = torch.split(proj_triplets, edge_counts, dim=0)
        else:
            edge_counts = [0] * batch_size
            edge_splits = None

        if native_active:
            nat_node_splits = torch.split(nat_nodes, node_counts, dim=0)
            nat_edge_splits = torch.split(nat_triplets, edge_counts, dim=0) if nat_triplets is not None else None
        else:
            nat_node_splits = None
            nat_edge_splits = None

        sample_kv_seqs = []
        sample_nat_seqs = []
        for i in range(batch_size):
            g_i = proj_g_embeds[i].unsqueeze(0)
            if edge_splits is not None:
                sample_kv_seqs.append(torch.cat([node_splits[i], edge_splits[i], g_i], dim=0))
            else:
                sample_kv_seqs.append(torch.cat([node_splits[i], g_i], dim=0))

            if native_active:
                ng_i = nat_global[i].unsqueeze(0)
                if nat_edge_splits is not None:
                    sample_nat_seqs.append(torch.cat([nat_node_splits[i], nat_edge_splits[i], ng_i], dim=0))
                else:
                    sample_nat_seqs.append(torch.cat([nat_node_splits[i], ng_i], dim=0))

        max_len = max(seq.shape[0] for seq in sample_kv_seqs)
        key_value_tensor = torch.zeros(batch_size, max_len, self.hidden_dim, device=device, dtype=dtype)
        key_padding_mask = torch.ones(batch_size, max_len, device=device, dtype=torch.bool)
        native_kv_tensor = (
            torch.zeros(batch_size, max_len, self.llm_dim, device=device, dtype=dtype)
            if native_active else None
        )

        for i, seq in enumerate(sample_kv_seqs):
            seq_len = seq.shape[0]
            key_value_tensor[i, :seq_len] = seq
            key_padding_mask[i, :seq_len] = False
            if native_kv_tensor is not None:
                native_kv_tensor[i, :seq_len] = sample_nat_seqs[i]

        key_value_tensor = self.norm_kv(key_value_tensor)
        queries = self.query_tokens.expand(batch_size, -1, -1).contiguous()

        for layer in self.layers:
            queries = layer(queries, key_value_tensor, key_padding_mask)

        q_latent = self.final_norm(queries)           # [B, K, hidden_dim]
        graph_soft_tokens = self.llm_proj(q_latent)   # [B, K, llm_dim]

        if native_kv_tensor is not None:
            rq = self.route_q(q_latent)                                              # [B, K, hidden_dim]
            rk = self.route_k(key_value_tensor)                                      # [B, M, hidden_dim]
            route_scores = torch.bmm(rq, rk.transpose(1, 2)) / math.sqrt(self.hidden_dim)
            route_scores = route_scores.masked_fill(key_padding_mask.unsqueeze(1), float('-inf'))
            route_attn = torch.softmax(route_scores, dim=-1)                         # [B, K, M]
            native_routed = torch.bmm(route_attn, native_kv_tensor)                  # [B, K, llm_dim]
            graph_soft_tokens = graph_soft_tokens + self.native_res_scale * native_routed

        return graph_soft_tokens, q_latent


class QFormerGraphLLM(torch.nn.Module):
    """
    Two-Stage Directional Triplet-Aware Graph Q-Former LLM/VLM.

    Supports automatic Full BF16 + SDPA on high-VRAM GPUs (e.g., Google Cloud G4
    RTX PRO 6000 Blackwell 48/96GB, A100 80GB) and 4-bit NF4 QLoRA on smaller GPUs,
    across Qwen2.5, Qwen3 (non-thinking mode), Qwen-VL, Llama-3/3.1, and Llama-2.
    """

    def __init__(self, args, **kwargs):
        super().__init__()
        self.args = args
        self.max_txt_len = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens
        self.num_query_tokens = getattr(args, 'num_query_tokens', 32)
        self.qformer_hidden_dim = getattr(args, 'qformer_hidden_dim', 768)
        self.qformer_num_layers = getattr(args, 'qformer_num_layers', 3)
        self.qformer_num_heads = getattr(args, 'qformer_num_heads', 8)
        self.qformer_dropout = getattr(args, 'qformer_dropout', 0.1)
        self.itc_dim = getattr(args, 'itc_dim', 512)
        self.lambda_itc = getattr(args, 'lambda_itc', 0.1)
        self.lambda_div = getattr(args, 'lambda_div', 0.01)
        self.lambda_kd = getattr(args, 'lambda_kd', 0.5)
        self.kd_temp = getattr(args, 'kd_temp', 2.0)
        self.kd_loss_type = getattr(args, 'kd_loss_type', 'jsd')
        self.include_desc = getattr(args, 'include_desc', False)
        self.ablation_mode = getattr(args, 'ablation_mode', 'full')
        self.hint_dropout = float(getattr(args, 'hint_dropout', 0.0) or 0.0)
        self.use_bidirectional_gnn = self.ablation_mode not in ('no_bidir', 'no_gnn', 'no_graph')
        self._text_id_cache = {}
        self._warned_mrope_fallback = False
        self._kd_alignment_logged = False

        # Enable TF32 for ~2x faster FP32 GNN/Q-Former matmuls on Ampere/Ada/Blackwell GPUs
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        total_vram_gb = None
        if torch.cuda.is_available():
            total_vram_gb = sum(
                torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
                for i in range(torch.cuda.device_count())
            )

        req_quant = getattr(args, 'quantization', 'auto')
        self.quant_mode = resolve_quantization_mode(
            req_quant, args.llm_model_name, args.llm_model_path, total_vram_gb, bf16_supported
        )
        if self.quant_mode == 'bf16':
            self.compute_dtype = torch.bfloat16
        elif self.quant_mode == 'fp16':
            self.compute_dtype = torch.float16
        else:
            self.compute_dtype = torch.bfloat16 if bf16_supported else torch.float16

        req_attn = getattr(args, 'attn_implementation', 'auto')
        attn_impl = 'sdpa' if (req_attn == 'auto' and torch.cuda.is_available()) else ('eager' if req_attn == 'auto' else req_attn)

        gpu_count = torch.cuda.device_count()
        load_kwargs = {
            "device_map": "auto",
            "revision": "main",
        }
        # Only set max_memory when explicitly requested (never artificially cap 96GB G4 at 80GB!)
        if gpu_count > 0 and getattr(args, 'max_memory', None):
            load_kwargs["max_memory"] = {i: f'{size}GiB' for i, size in enumerate(args.max_memory[:gpu_count])}

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                args.llm_model_path,
                use_fast=True,
                revision=load_kwargs["revision"],
                trust_remote_code=True,
            )
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(
                args.llm_model_path,
                use_fast=False,
                revision=load_kwargs["revision"],
                trust_remote_code=True,
            )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = (
                self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
            )
        self.tokenizer.padding_side = 'left'

        if self.quant_mode == '4bit':
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.compute_dtype,
                bnb_4bit_use_double_quant=True,
            )

        combined_name = f"{args.llm_model_name} {args.llm_model_path}".lower()
        self.is_qwen = 'qwen' in combined_name
        self.is_vlm = 'vl' in combined_name
        self.is_qwen3_thinking = ('qwen3' in combined_name) and (not self.is_vlm)
        self.is_llama3 = ('llama-3' in combined_name) or ('llama3' in combined_name)

        print(
            f"Loading Backbone: {args.llm_model_path} | quant={self.quant_mode} | "
            f"dtype={self.compute_dtype} | attn={attn_impl} | detected_vram={f'{total_vram_gb:.1f}GB' if total_vram_gb else 'CPU'}"
        )

        model = self._load_backbone_model(args.llm_model_path, attn_impl, load_kwargs)

        use_grad_ckpt = getattr(args, 'grad_ckpt', False)
        # Auto-enable grad checkpointing for 32B BF16 on single 96GB GPU to preserve safe headroom
        if self.quant_mode in ('bf16', 'fp16') and any(t in combined_name for t in ('32b', '34b', '30b')) and (total_vram_gb or 0) < 120:
            use_grad_ckpt = True

        if args.llm_frozen == 'True':
            print("Freezing Base Model!")
            for _, param in model.named_parameters():
                param.requires_grad = False
            if use_grad_ckpt and hasattr(model, 'gradient_checkpointing_enable'):
                model.gradient_checkpointing_enable()
                if hasattr(model, 'enable_input_require_grads'):
                    model.enable_input_require_grads()
        else:
            lora_r = getattr(args, 'lora_r', 16)
            lora_alpha = getattr(args, 'lora_alpha', 32)
            lora_dropout = getattr(args, 'lora_dropout', 0.05)
            target_mode = getattr(args, 'lora_target_modules', 'all')
            target_modules = LORA_ALL_LINEAR_MODULES if target_mode == 'all' else LORA_QV_MODULES
            print(f"Training Base Model with LoRA (r={lora_r}, alpha={lora_alpha}, targets={target_mode})!")

            if self.quant_mode == '4bit':
                model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
                use_grad_ckpt = True
            elif use_grad_ckpt and hasattr(model, 'gradient_checkpointing_enable'):
                model.gradient_checkpointing_enable()
                if hasattr(model, 'enable_input_require_grads'):
                    model.enable_input_require_grads()

            config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=target_modules,
                lora_dropout=lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, config)

        if use_grad_ckpt and hasattr(model.config, 'use_cache'):
            model.config.use_cache = False

        self.model = model
        self.is_vlm = self.is_vlm and hasattr(self.model.config, 'vision_config')
        print('Finish loading Base Model!')

        self.word_embedding = self._resolve_input_embeddings(self.model)
        embed_device = self.word_embedding.weight.device

        if hasattr(self.word_embedding, 'embedding_dim'):
            llm_dim = self.word_embedding.embedding_dim
        elif hasattr(model.config, 'hidden_size'):
            llm_dim = model.config.hidden_size
        elif hasattr(model.config, 'text_config') and hasattr(model.config.text_config, 'hidden_size'):
            llm_dim = model.config.text_config.hidden_size
        else:
            llm_dim = 4096
        self.llm_dim = llm_dim

        with torch.no_grad():
            target_embed_std = float(self.word_embedding.weight.detach().float().std().item())
            if not math.isfinite(target_embed_std) or target_embed_std <= 0:
                target_embed_std = 0.02
        print(
            f"Detected Model Hidden Dim: {llm_dim} | Word Emb Std: {target_embed_std:.5f} | "
            f"Q-Former: d={self.qformer_hidden_dim}, L={self.qformer_num_layers}, K={self.num_query_tokens} | Ablation: {self.ablation_mode}"
        )
        if self.ablation_mode == 'no_graph' and args.llm_frozen == 'True':
            print("⚠️ Notice: ablation_mode='no_graph' with llm_frozen='True' has no trainable CLM parameters (use --llm_frozen False for LoRA-only training).")

        self._init_prompt_templates()

        # 1. GNN Structural Encoder + Learned Reverse-Edge Embedding for Bidirectional Message Passing
        self.graph_encoder = load_gnn_model[args.gnn_model_name](
            in_channels=args.gnn_in_dim,
            out_channels=args.gnn_hidden_dim,
            hidden_channels=args.gnn_hidden_dim,
            num_layers=args.gnn_num_layers,
            dropout=args.gnn_dropout,
            num_heads=args.gnn_num_heads,
        ).to(embed_device)
        self.reverse_edge_emb = nn.Parameter(torch.empty(1, args.gnn_in_dim, device=embed_device))
        nn.init.normal_(self.reverse_edge_emb, std=0.02)

        # 2. Compact Multi-Layer Directional Triplet-Aware Graph Q-Former
        self.qformer = GraphQFormerModule(
            gnn_in_dim=args.gnn_in_dim,
            gnn_hidden_dim=args.gnn_hidden_dim,
            llm_dim=llm_dim,
            hidden_dim=self.qformer_hidden_dim,
            num_query_tokens=self.num_query_tokens,
            num_layers=self.qformer_num_layers,
            num_heads=self.qformer_num_heads,
            dropout=self.qformer_dropout,
            target_embed_std=target_embed_std,
            ablation_mode=self.ablation_mode,
        ).to(embed_device)

        # 3. Contrastive Alignment (ITC) Heads
        self.graph_itc_proj = nn.Linear(self.qformer_hidden_dim, self.itc_dim).to(embed_device)
        self.sbert_text_itc_proj = nn.Linear(args.gnn_in_dim, self.itc_dim).to(embed_device)
        self.text_attn_scorer = nn.Sequential(
            nn.Linear(llm_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        ).to(embed_device)
        self.llm_text_itc_proj = nn.Linear(llm_dim, self.itc_dim).to(embed_device)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), device=embed_device))

    def _load_backbone_model(self, model_path, attn_impl, load_kwargs):
        common = {
            "torch_dtype": self.compute_dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
            **load_kwargs,
        }

        if self.is_vlm:
            import transformers
            for loader_name in ('Qwen3VLForConditionalGeneration', 'AutoModelForImageTextToText', 'AutoModelForVision2Seq'):
                loader_cls = getattr(transformers, loader_name, None)
                if loader_cls is None:
                    continue
                for attempt_attn in ([attn_impl, None] if attn_impl != 'eager' else [None]):
                    try:
                        kw = dict(common)
                        if attempt_attn:
                            kw["attn_implementation"] = attempt_attn
                        m = loader_cls.from_pretrained(model_path, **kw)
                        print(f"Loaded VLM with {loader_name} (attn={attempt_attn or 'default'}).")
                        return m
                    except Exception as e_vlm:
                        print(f"Loader {loader_name} (attn={attempt_attn}) skipped: {e_vlm}")

        for attempt_attn in ([attn_impl, "eager"] if attn_impl != "eager" else ["eager"]):
            try:
                return AutoModelForCausalLM.from_pretrained(
                    model_path,
                    attn_implementation=attempt_attn,
                    **common,
                )
            except Exception as e_causal:
                if attempt_attn == "eager":
                    raise
                print(f"Attention '{attempt_attn}' unavailable ({e_causal}); falling back to 'eager'.")

    @staticmethod
    def _resolve_input_embeddings(model):
        if hasattr(model, 'get_input_embeddings') and model.get_input_embeddings() is not None:
            return model.get_input_embeddings()
        if hasattr(model, 'model') and hasattr(model.model, 'get_input_embeddings'):
            emb = model.model.get_input_embeddings()
            if emb is not None:
                return emb
        raise RuntimeError("Could not locate input embeddings layer on base model.")

    def _init_prompt_templates(self):
        """Constructs model-native chat prefix, suffix, and real EOS stop token IDs."""
        tok = self.tokenizer
        if self.is_qwen:
            self.prefix_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
            if self.is_qwen3_thinking:
                # Explicitly disable Qwen3 <think> reasoning trace so outputs are crisp target sentences
                self.suffix_ids = tok.encode(
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
                    add_special_tokens=False,
                )
            else:
                self.suffix_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)

            im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
            valid_im_end = isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != tok.unk_token_id
            self.eos_ids = [im_end_id] if valid_im_end else ([tok.eos_token_id] if tok.eos_token_id is not None else [0])
            stop_ids = [
                tid for tid in (im_end_id if valid_im_end else None, tok.eos_token_id)
                if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id
            ]
            self.stop_eos_ids = list(dict.fromkeys(stop_ids)) or self.eos_ids
        elif self.is_llama3:
            bos_ids = [tok.bos_token_id] if tok.bos_token_id is not None else []
            self.prefix_ids = bos_ids + tok.encode("<|start_header_id|>user<|end_header_id|>\n\n", add_special_tokens=False)
            self.suffix_ids = tok.encode("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False)
            eot_id = tok.convert_tokens_to_ids("<|eot_id|>")
            valid_eot = isinstance(eot_id, int) and eot_id >= 0 and eot_id != tok.unk_token_id
            self.eos_ids = [eot_id] if valid_eot else ([tok.eos_token_id] if tok.eos_token_id is not None else [0])
            stop_ids = [
                tid for tid in (eot_id if valid_eot else None, tok.eos_token_id)
                if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id
            ]
            self.stop_eos_ids = list(dict.fromkeys(stop_ids)) or self.eos_ids
        else:
            bos_ids = [tok.bos_token_id] if tok.bos_token_id is not None else []
            self.prefix_ids = bos_ids + tok.encode("[INST] ", add_special_tokens=False)
            self.suffix_ids = tok.encode(" [/INST] ", add_special_tokens=False)
            self.eos_ids = [tok.eos_token_id] if tok.eos_token_id is not None else tok.encode("</s>", add_special_tokens=False)
            self.stop_eos_ids = list(self.eos_ids)

    @property
    def device(self):
        return self.word_embedding.weight.device

    @property
    def _embed_device(self):
        return self.word_embedding.weight.device

    def maybe_autocast(self, dtype=None):
        dtype = dtype or self.compute_dtype
        if self._embed_device.type == 'cuda':
            if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
                return torch.amp.autocast('cuda', dtype=dtype)
            return torch.cuda.amp.autocast(dtype=dtype)
        return contextlib.nullcontext()

    def _embed_text_list_native(self, texts, device):
        """
        Maps a list of short node/edge strings to mean-pooled frozen LLM input word embeddings
        using an in-RAM token-ID cache and a single vectorized embedding lookup (<0.15ms/batch).
        """
        if not texts:
            return torch.zeros((0, self.llm_dim), device=device, dtype=torch.float32)

        uniq = list(dict.fromkeys(texts))
        u_to_idx = {s: idx for idx, s in enumerate(uniq)}
        flat_ids = []
        seg_ids = []
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        for u_idx, s in enumerate(uniq):
            tids = self._text_id_cache.get(s)
            if tids is None:
                tids = self.tokenizer.encode(s, add_special_tokens=False)[:24] if s else [pad_id]
                if not tids:
                    tids = [pad_id]
                self._text_id_cache[s] = tids
            flat_ids.extend(tids)
            seg_ids.extend([u_idx] * len(tids))

        with torch.no_grad():
            ids_t = torch.tensor(flat_ids, dtype=torch.long, device=device)
            seg_t = torch.tensor(seg_ids, dtype=torch.long, device=device)
            tok_embs = self.word_embedding(ids_t).detach().float()
            uniq_embs = scatter(tok_embs, seg_t, dim=0, reduce='mean', dim_size=len(uniq))
            gather_idx = torch.tensor([u_to_idx[s] for s in texts], dtype=torch.long, device=device)
            return uniq_embs.index_select(0, gather_idx)

    def _compute_native_graph_embeds(self, samples, graphs):
        if not self.qformer.use_native_res or 'node_texts' not in samples:
            return None, None
        node_lists = samples.get('node_texts')
        edge_lists = samples.get('edge_texts')
        if not node_lists:
            return None, None
        flat_nodes = [str(t) for sub in node_lists for t in sub]
        if len(flat_nodes) != int(graphs.x.shape[0]):
            return None, None
        device = self._embed_device
        nat_nodes = self._embed_text_list_native(flat_nodes, device)

        num_edges = int(graphs.edge_attr.shape[0]) if (hasattr(graphs, 'edge_attr') and graphs.edge_attr is not None) else 0
        if num_edges > 0 and edge_lists:
            flat_edges = [str(t) for sub in edge_lists for t in sub]
            if len(flat_edges) == num_edges:
                nat_edges = self._embed_text_list_native(flat_edges, device)
            else:
                nat_edges = None
        else:
            nat_edges = torch.zeros((0, self.llm_dim), device=device, dtype=torch.float32) if num_edges == 0 else None
        return nat_nodes, nat_edges

    def encode_graphs(self, samples):
        batch_size = len(samples['id'])
        graphs = samples['graph'].to(self._embed_device)
        if self.ablation_mode == 'no_gnn':
            n_embeds = graphs.x
        elif (
            self.use_bidirectional_gnn
            and hasattr(graphs, 'edge_index')
            and graphs.edge_index is not None
            and graphs.edge_index.numel() > 0
            and hasattr(graphs, 'edge_attr')
            and graphs.edge_attr is not None
            and graphs.edge_attr.numel() > 0
        ):
            # Bidirectional Relation-Aware GNN: fixes 0-in-degree hub blindness (82.7% of WebNLG graphs)
            # while distinguishing outgoing vs incoming direction via learned `reverse_edge_emb`.
            ei = graphs.edge_index.long()
            rev_ei = torch.stack([ei[1], ei[0]], dim=0)
            bidir_ei = torch.cat([ei, rev_ei], dim=1)
            ea = graphs.edge_attr
            rev_ea = ea + self.reverse_edge_emb.to(device=ea.device, dtype=ea.dtype)
            bidir_ea = torch.cat([ea, rev_ea], dim=0)
            n_embeds, _ = self.graph_encoder(graphs.x, bidir_ei, bidir_ea)
        else:
            n_embeds, _ = self.graph_encoder(graphs.x, graphs.edge_index.long(), graphs.edge_attr)
        g_embeds = scatter(n_embeds, graphs.batch, dim=0, reduce='mean', dim_size=batch_size)
        return graphs, n_embeds, g_embeds

    def compute_diversity_loss(self, q_latent):
        B, K, _ = q_latent.shape
        if K <= 1:
            return q_latent.new_zeros(())
        # Regularize q_latent directly (not graph_itc_proj) so diversity works even under ablation=no_itc
        q_norm = F.normalize(q_latent.float(), p=2, dim=-1)
        gram = torch.bmm(q_norm, q_norm.transpose(1, 2))
        eye = torch.eye(K, device=gram.device, dtype=torch.bool).unsqueeze(0)
        off_diag = gram.masked_select(~eye)
        return (off_diag ** 2).mean()

    def _encode_target_text_itc(self, graphs, labels_input_ids_list, batch_size, device):
        if hasattr(graphs, 'y_emb') and graphs.y_emb is not None and graphs.y_emb.numel() > 0:
            y_emb = graphs.y_emb.to(device=device, dtype=torch.float32)
            if y_emb.dim() == 1:
                y_emb = y_emb.view(batch_size, -1)
            elif y_emb.dim() == 3:
                y_emb = y_emb.squeeze(1)
            if y_emb.shape[0] == batch_size and y_emb.shape[-1] == self.sbert_text_itc_proj.in_features:
                return F.normalize(self.sbert_text_itc_proj(y_emb), p=2, dim=-1)

        pooled_list = []
        for label_ids in labels_input_ids_list:
            if len(label_ids) > 0:
                tok_ids = torch.tensor(label_ids, dtype=torch.long, device=device)
                tok_emb = self.word_embedding(tok_ids).detach().float()
                attn_weights = torch.softmax(self.text_attn_scorer(tok_emb), dim=0)
                pooled = (attn_weights * tok_emb).sum(dim=0)
            else:
                pooled = torch.zeros(self.llm_dim, device=device, dtype=torch.float32)
            pooled_list.append(pooled)
        pooled_batch = torch.stack(pooled_list, dim=0)
        return F.normalize(self.llm_text_itc_proj(pooled_batch), p=2, dim=-1)

    def compute_contrastive_loss(self, q_latent, graphs, samples, labels_input_ids_list):
        device = q_latent.device
        batch_size = q_latent.shape[0]
        if batch_size < 2:
            return q_latent.new_zeros(())

        q_proj = F.normalize(self.graph_itc_proj(q_latent.float()), p=2, dim=-1)
        t_proj = self._encode_target_text_itc(graphs, labels_input_ids_list, batch_size, device)

        sim_all = torch.einsum('bkd,cd->bkc', q_proj, t_proj)
        sim_g2t, _ = sim_all.max(dim=1)

        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = sim_g2t * scale

        pos_mask = torch.eye(batch_size, device=device, dtype=torch.bool)
        graph_sigs = samples.get('graph_sig', None)
        if graph_sigs is not None and len(graph_sigs) == batch_size:
            for i in range(batch_size):
                sig_i = graph_sigs[i]
                if not sig_i:
                    continue
                for j in range(i + 1, batch_size):
                    if graph_sigs[j] == sig_i:
                        pos_mask[i, j] = True
                        pos_mask[j, i] = True
        # Also prevent false-negative collisions when two samples share identical targets (e.g. ExplaGraphs/WebQSP)
        raw_labels = samples.get('label', None)
        if raw_labels is not None and len(raw_labels) == batch_size:
            norm_lbls = [str(x).strip().lower() for x in raw_labels]
            for i in range(batch_size):
                li = norm_lbls[i]
                if not li:
                    continue
                for j in range(i + 1, batch_size):
                    if norm_lbls[j] == li:
                        pos_mask[i, j] = True
                        pos_mask[j, i] = True

        pos_mask_f = pos_mask.float()
        log_prob_g2t = F.log_softmax(logits, dim=1)
        loss_g2t = -(log_prob_g2t * pos_mask_f).sum(dim=1) / pos_mask_f.sum(dim=1).clamp(min=1.0)

        log_prob_t2g = F.log_softmax(logits.T, dim=1)
        loss_t2g = -(log_prob_t2g * pos_mask_f.T).sum(dim=1) / pos_mask_f.T.sum(dim=1).clamp(min=1.0)

        return 0.5 * (loss_g2t.mean() + loss_t2g.mean())

    def _build_position_ids(self, attention_mask):
        pos_ids = attention_mask.long().cumsum(-1) - 1
        pos_ids.masked_fill_(attention_mask == 0, 0)
        if self.is_vlm:
            return pos_ids.unsqueeze(0).expand(3, -1, -1).contiguous()
        return pos_ids

    def forward_stage1(self, samples):
        batch_size = len(samples['id'])
        if batch_size < 2:
            raise ValueError(
                "Stage 1 contrastive alignment requires --batch_size >= 2 "
                "(got batch_size=1, which produces trivial zero contrastive loss)."
            )

        graphs, n_embeds, g_embeds = self.encode_graphs(samples)
        _, q_latent = self.qformer(graphs, n_embeds, g_embeds)

        labels = self.tokenizer(samples["label"], add_special_tokens=False)
        labels_ids_list = [labels.input_ids[i][:self.max_new_tokens] for i in range(batch_size)]

        itc_loss = self.compute_contrastive_loss(q_latent, graphs, samples, labels_ids_list)
        if self.ablation_mode == 'no_div' or self.lambda_div <= 0:
            return itc_loss
        div_loss = self.compute_diversity_loss(q_latent)
        return itc_loss + self.lambda_div * div_loss

    def _tokenize_user_inputs(self, samples):
        """
        Tokenizes prompt inputs while preserving the FULL question when --include_desc
        is enabled (truncating ONLY `desc` to `max_txt_len`, matching G-Retriever so long
        WebQSP subgraphs never chop off the question). Applies training-only hint dropout
        when `--hint_dropout > 0` to eliminate entity-hint shortcut collapse.
        """
        q_texts = samples["question"]
        if self.training and self.hint_dropout > 0.0 and "question_no_hint" in samples:
            no_hints = samples["question_no_hint"]
            q_texts = [
                no_hints[i] if random.random() < self.hint_dropout else q_texts[i]
                for i in range(len(q_texts))
            ]

        questions = self.tokenizer(q_texts, add_special_tokens=False)
        if not self.include_desc or "desc" not in samples:
            return [q_ids[:self.max_txt_len] for q_ids in questions.input_ids]

        descs = self.tokenizer(samples["desc"], add_special_tokens=False)
        sep_ids = self.tokenizer.encode("\n\n", add_special_tokens=False)
        merged = []
        for d_ids, q_ids in zip(descs.input_ids, questions.input_ids):
            if d_ids:
                merged.append(d_ids[:self.max_txt_len] + sep_ids + q_ids)
            else:
                merged.append(q_ids)
        return merged

    def forward(self, samples):
        device = self._embed_device
        emb_dtype = self.word_embedding.weight.dtype
        batch_size = len(samples['id'])

        user_input_ids_list = self._tokenize_user_inputs(samples)
        labels = self.tokenizer(samples["label"], add_special_tokens=False)

        prefix_embeds = self.word_embedding(torch.tensor(self.prefix_ids, dtype=torch.long, device=device))
        suffix_embeds = self.word_embedding(torch.tensor(self.suffix_ids, dtype=torch.long, device=device))
        eos_embeds = self.word_embedding(torch.tensor(self.eos_ids, dtype=torch.long, device=device))
        pad_embeds = self.word_embedding(torch.tensor([self.tokenizer.pad_token_id], dtype=torch.long, device=device))

        if self.ablation_mode == 'no_graph':
            graphs, q_latent, graph_soft_tokens = None, None, None
        else:
            graphs, n_embeds, g_embeds = self.encode_graphs(samples)
            nat_n, nat_e = self._compute_native_graph_embeds(samples, graphs)
            graph_soft_tokens, q_latent = self.qformer(graphs, n_embeds, g_embeds, nat_n, nat_e)
            graph_soft_tokens = graph_soft_tokens.to(dtype=emb_dtype)

        # Single vectorized H2D embedding lookup across all prompts and labels in batch
        truncated_label_ids = [labels.input_ids[i][:self.max_new_tokens] for i in range(batch_size)]
        q_lens = [len(ids) for ids in user_input_ids_list]
        l_lens = [len(ids) for ids in truncated_label_ids]
        flat_all_ids = [tid for ids in user_input_ids_list for tid in ids] + [tid for ids in truncated_label_ids for tid in ids]
        if flat_all_ids:
            flat_all_embeds = self.word_embedding(torch.tensor(flat_all_ids, dtype=torch.long, device=device))
            all_splits = torch.split(flat_all_embeds, q_lens + l_lens, dim=0)
            q_embeds_list = all_splits[:batch_size]
            lbl_embeds_list = all_splits[batch_size:]
        else:
            empty_e = torch.zeros((0, self.llm_dim), device=device, dtype=emb_dtype)
            q_embeds_list = [empty_e] * batch_size
            lbl_embeds_list = [empty_e] * batch_size

        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        sample_prompt_lens = []
        sample_target_full_ids = []
        sample_pad_lens = []

        for i in range(batch_size):
            q_ids = user_input_ids_list[i]
            lbl_ids = truncated_label_ids[i]

            parts = [prefix_embeds]
            num_graph_toks = 0
            if graph_soft_tokens is not None:
                parts.append(graph_soft_tokens[i])
                num_graph_toks = graph_soft_tokens[i].shape[0]
            parts.extend([q_embeds_list[i], suffix_embeds, lbl_embeds_list[i], eos_embeds])

            inputs_embeds = torch.cat(parts, dim=0)
            prompt_len = len(self.prefix_ids) + num_graph_toks + len(q_ids) + len(self.suffix_ids)
            target_full_ids = lbl_ids + self.eos_ids
            label_input_ids = [IGNORE_INDEX] * prompt_len + target_full_ids

            sample_prompt_lens.append(prompt_len)
            sample_target_full_ids.append(target_full_ids)
            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])
            batch_label_input_ids.append(label_input_ids)

        max_length = max(x.shape[0] for x in batch_inputs_embeds)
        for i in range(batch_size):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            sample_pad_lens.append(pad_length)
            if pad_length > 0:
                batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]], dim=0)
                batch_attention_mask[i] = [0] * pad_length + batch_attention_mask[i]
                batch_label_input_ids[i] = [IGNORE_INDEX] * pad_length + batch_label_input_ids[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(device=device, dtype=emb_dtype)
        attention_mask = torch.tensor(batch_attention_mask, dtype=torch.long, device=device)
        label_input_ids = torch.tensor(batch_label_input_ids, dtype=torch.long, device=device)

        with self.maybe_autocast():
            kwargs_forward = {
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "position_ids": self._build_position_ids(attention_mask),
                "return_dict": True,
                "labels": label_input_ids,
            }

            try:
                outputs = self.model(**kwargs_forward)
            except Exception as e_fwd:
                if "position_ids" in kwargs_forward:
                    if not self._warned_mrope_fallback:
                        print(f"⚠️ Notice: custom position_ids fallback triggered ({e_fwd}); using default position_ids.")
                        self._warned_mrope_fallback = True
                    kwargs_forward.pop("position_ids", None)
                    outputs = self.model(**kwargs_forward)
                else:
                    raise

            clm_loss = outputs.loss

        total_loss = clm_loss

        # Option 4: Vectorized Privileged Cross-Modal & Cross-Scale Offline Top-K KD
        # Batches all B target slices into ONE fused (Sum_L, V) log_softmax call for maximum GPU speed!
        teacher_topk_list = samples.get('teacher_topk', None)
        if (
            self.training
            and self.ablation_mode != 'no_kd'
            and self.lambda_kd > 0
            and teacher_topk_list is not None
        ):
            student_logits = outputs.logits  # [B, max_length, V]
            flat_pred_logits = []
            flat_indices = []
            flat_values = []
            for i in range(batch_size):
                tk = teacher_topk_list[i]
                if tk is None:
                    continue
                tgt_ids = sample_target_full_ids[i]
                cached_tgt = tk["target_ids"]
                if len(tgt_ids) != int(cached_tgt.shape[0]) or not torch.equal(
                    torch.tensor(tgt_ids, dtype=torch.int32), cached_tgt
                ):
                    raise ValueError(
                        f"Tokenizer mismatch between Privileged Teacher cache and Student (sample id={samples['id'][i]}): "
                        f"Student target len={len(tgt_ids)} vs Teacher cached len={int(cached_tgt.shape[0])}. "
                        f"Ensure Teacher and Student share the exact same tokenizer family (e.g., Qwen3-32B -> Qwen3-8B/14B) "
                        f"and identical --max_new_tokens."
                    )

                pos_start = sample_pad_lens[i] + sample_prompt_lens[i] - 1
                pos_end = pos_start + len(tgt_ids)
                flat_pred_logits.append(student_logits[i, pos_start:pos_end, :])
                flat_indices.append(tk["indices"])
                flat_values.append(tk["values"])

            if flat_pred_logits:
                if not self._kd_alignment_logged:
                    print(
                        f"✅ Vectorized Privileged Top-K KD active & token-aligned "
                        f"(loss={self.kd_loss_type}, tau={self.kd_temp}, lambda_kd={self.lambda_kd})!"
                    )
                    self._kd_alignment_logged = True
                kd_loss = compute_topk_kd_loss_torch(
                    torch.cat(flat_pred_logits, dim=0),
                    torch.cat(flat_indices, dim=0),
                    torch.cat(flat_values, dim=0),
                    temperature=self.kd_temp,
                    loss_type=self.kd_loss_type,
                )
                total_loss = total_loss + self.lambda_kd * kd_loss

        # Keep validation loss strictly pure CLM loss for clean, batch-size-invariant checkpoint selection
        if self.training and q_latent is not None:
            if batch_size > 1 and self.ablation_mode != 'no_itc' and self.lambda_itc > 0:
                itc_loss = self.compute_contrastive_loss(q_latent, graphs, samples, truncated_label_ids)
                total_loss = total_loss + self.lambda_itc * itc_loss

            if self.ablation_mode != 'no_div' and self.lambda_div > 0:
                div_loss = self.compute_diversity_loss(q_latent)
                total_loss = total_loss + self.lambda_div * div_loss

        return total_loss

    @torch.no_grad()
    def inference(self, samples, force_greedy=False):
        device = self._embed_device
        emb_dtype = self.word_embedding.weight.dtype
        batch_size = len(samples['id'])

        user_input_ids_list = self._tokenize_user_inputs(samples)

        prefix_embeds = self.word_embedding(torch.tensor(self.prefix_ids, dtype=torch.long, device=device))
        suffix_embeds = self.word_embedding(torch.tensor(self.suffix_ids, dtype=torch.long, device=device))
        pad_embeds = self.word_embedding(torch.tensor([self.tokenizer.pad_token_id], dtype=torch.long, device=device))

        if self.ablation_mode == 'no_graph':
            graph_soft_tokens = None
        else:
            graphs, n_embeds, g_embeds = self.encode_graphs(samples)
            nat_n, nat_e = self._compute_native_graph_embeds(samples, graphs)
            graph_soft_tokens, _ = self.qformer(graphs, n_embeds, g_embeds, nat_n, nat_e)
            graph_soft_tokens = graph_soft_tokens.to(dtype=emb_dtype)

        q_lens = [len(ids) for ids in user_input_ids_list]
        flat_q_ids = [tid for ids in user_input_ids_list for tid in ids]
        if flat_q_ids:
            q_embeds_list = torch.split(self.word_embedding(torch.tensor(flat_q_ids, dtype=torch.long, device=device)), q_lens, dim=0)
        else:
            q_embeds_list = [torch.zeros((0, self.llm_dim), device=device, dtype=emb_dtype)] * batch_size

        batch_inputs_embeds = []
        batch_attention_mask = []
        for i in range(batch_size):
            parts = [prefix_embeds]
            if graph_soft_tokens is not None:
                parts.append(graph_soft_tokens[i])
            parts.extend([q_embeds_list[i], suffix_embeds])

            inputs_embeds = torch.cat(parts, dim=0)
            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])

        max_length = max(x.shape[0] for x in batch_inputs_embeds)
        for i in range(batch_size):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            if pad_length > 0:
                batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]], dim=0)
                batch_attention_mask[i] = [0] * pad_length + batch_attention_mask[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(device=device, dtype=emb_dtype)
        attention_mask = torch.tensor(batch_attention_mask, dtype=torch.long, device=device)

        num_beams = 1 if force_greedy else getattr(self.args, 'num_beams', 1)
        length_penalty = getattr(self.args, 'length_penalty', 1.0)
        no_rep = getattr(self.args, 'no_repeat_ngram_size', 0)
        eos_id_arg = self.stop_eos_ids if len(self.stop_eos_ids) > 1 else self.stop_eos_ids[0]

        gen_kwargs = {
            "inputs_embeds": inputs_embeds,
            "max_new_tokens": self.max_new_tokens,
            "min_new_tokens": 1,
            "attention_mask": attention_mask,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": eos_id_arg,
            "use_cache": True,
            "do_sample": False,
        }

        if num_beams > 1:
            gen_kwargs["num_beams"] = num_beams
            gen_kwargs["length_penalty"] = length_penalty
            gen_kwargs["early_stopping"] = True
        if no_rep > 0:
            gen_kwargs["no_repeat_ngram_size"] = no_rep

        with self.maybe_autocast():
            outputs = self.model.generate(**gen_kwargs)

        raw_preds = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        pred = []
        for p in raw_preds:
            p_clean = strip_thinking_blocks(p)
            p_clean = (
                p_clean.split('</s>')[0]
                .split('<|im_end|>')[0]
                .split('<|eot_id|>')[0]
                .split('<|endoftext|>')[0]
                .split('<tool_call>')[0]
                .strip()
            )
            while len(p_clean) >= 2 and p_clean[0] == p_clean[-1] and p_clean[0] in ('"', "'"):
                p_clean = p_clean[1:-1].strip()
            p_clean = p_clean.replace(" .", ".").replace(" ,", ",").replace(" 's", "'s")
            pred.append(p_clean)

        return {
            'id': samples['id'],
            'pred': pred,
            'label': samples['label'],
            'all_labels': samples.get('all_labels', samples['label']),
            'question': samples['question'],
            'desc': samples['desc'],
        }

    def print_trainable_params(self):
        trainable_params = 0
        all_param = 0
        for _, param in self.named_parameters():
            num_params = param.numel()
            all_param += num_params
            if param.requires_grad:
                trainable_params += num_params
        return trainable_params, all_param
