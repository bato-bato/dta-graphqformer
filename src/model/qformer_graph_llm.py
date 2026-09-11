import contextlib
import torch
import torch.nn as nn
from torch.cuda.amp import autocast as autocast
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from torch_scatter import scatter
from src.model.gnn import load_gnn_model
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

INST = '[INST]'
EOS_USER = '[/INST]'
EOS = '</s>'

IGNORE_INDEX = -100


class GraphQFormerModule(nn.Module):
    def __init__(self, gnn_in_dim, gnn_hidden_dim, llm_dim=4096, num_query_tokens=16, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_query_tokens = num_query_tokens
        self.llm_dim = llm_dim

        # 1. Learnable Query Tokens
        self.query_tokens = nn.Parameter(torch.zeros(1, num_query_tokens, llm_dim))
        nn.init.normal_(self.query_tokens, std=0.02)

        # Directional Role Embeddings for Neural Edge Asymmetry (Source vs Target Node)
        self.source_role_emb = nn.Parameter(torch.zeros(1, llm_dim))
        self.target_role_emb = nn.Parameter(torch.zeros(1, llm_dim))
        nn.init.normal_(self.source_role_emb, std=0.02)
        nn.init.normal_(self.target_role_emb, std=0.02)

        # 2. Linear projection for Local Features (Raw SBERT node embeddings)
        self.raw_node_proj = nn.Linear(gnn_in_dim, llm_dim)

        # 3. Projection for Edge/Relation Features (Raw SBERT edge embeddings)
        self.raw_edge_proj = nn.Linear(gnn_in_dim, llm_dim)

        # 4. Triplet Fusion: [Node_src + SourceRole ; Edge_attr ; Node_dst + TargetRole] -> llm_dim
        self.triplet_proj = nn.Sequential(
            nn.Linear(3 * llm_dim, llm_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(llm_dim, llm_dim)
        )

        # 5. Projection for Global Features (GNN mean-pooled graph embedding)
        self.gnn_graph_proj = nn.Sequential(
            nn.Linear(gnn_hidden_dim, 2048),
            nn.Sigmoid(),
            nn.Linear(2048, llm_dim),
        )

        # 6. Self-Attention between Queries
        self.self_attn = nn.MultiheadAttention(embed_dim=llm_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(llm_dim)

        # 7. Cross-Attention from Queries to [Nodes ; Triplets ; Graph]
        self.cross_attn = nn.MultiheadAttention(embed_dim=llm_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(llm_dim)
        self.norm_kv = nn.LayerNorm(llm_dim)

        # 8. Feed-Forward Network (FFN)
        self.ffn = nn.Sequential(
            nn.Linear(llm_dim, llm_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(llm_dim * 2, llm_dim),
            nn.Dropout(dropout)
        )
        self.norm3 = nn.LayerNorm(llm_dim)

    def forward(self, graphs, g_embeds):
        """
        graphs: PyG Batch containing graphs.x (raw SBERT node embeddings), graphs.edge_attr (edge embeddings), graphs.batch
        g_embeds: Mean-pooled GNN graph embeddings [batch_size, gnn_hidden_dim]
        """
        device = g_embeds.device
        batch_size = g_embeds.shape[0]

        # Project global graph embeddings
        proj_g_embeds = self.gnn_graph_proj(g_embeds)  # [batch_size, llm_dim]

        # Project raw SBERT node embeddings (Local Features)
        proj_raw_nodes = self.raw_node_proj(graphs.x)  # [total_nodes, llm_dim]

        # Project raw SBERT edge embeddings if available and build Triplet embeddings [src ; relation ; dst]
        if hasattr(graphs, 'edge_attr') and graphs.edge_attr is not None and len(graphs.edge_attr) > 0 and hasattr(graphs, 'edge_index'):
            proj_raw_edges = self.raw_edge_proj(graphs.edge_attr)  # [total_edges, llm_dim]
            src_nodes = graphs.edge_index[0]
            dst_nodes = graphs.edge_index[1]
            src_feats = proj_raw_nodes[src_nodes] + self.source_role_emb.to(proj_raw_nodes.dtype)
            dst_feats = proj_raw_nodes[dst_nodes] + self.target_role_emb.to(proj_raw_nodes.dtype)
            triplets = torch.cat([src_feats, proj_raw_edges, dst_feats], dim=-1)
            proj_triplets = self.triplet_proj(triplets)  # [total_edges, llm_dim]
        else:
            proj_triplets = None

        # Group nodes and edge triplets per graph sample
        sample_kv_seqs = []
        for i in range(batch_size):
            node_mask = (graphs.batch == i)
            nodes_i = proj_raw_nodes[node_mask]  # [N_i, llm_dim]
            g_i = proj_g_embeds[i].unsqueeze(0)  # [1, llm_dim]

            if proj_triplets is not None:
                edge_mask = (graphs.batch[graphs.edge_index[0]] == i)
                edges_i = proj_triplets[edge_mask]  # [E_i, llm_dim]
                kv_i = torch.cat([nodes_i, edges_i, g_i], dim=0)  # [N_i + E_i + 1, llm_dim]
            else:
                kv_i = torch.cat([nodes_i, g_i], dim=0)

            sample_kv_seqs.append(kv_i)

        # Pad sequences to max_len in current batch
        max_len = max([seq.shape[0] for seq in sample_kv_seqs])
        padded_kv = []
        padding_masks = []
        for seq in sample_kv_seqs:
            pad_len = max_len - seq.shape[0]
            if pad_len > 0:
                pad_tensor = torch.zeros(pad_len, self.llm_dim, device=device, dtype=seq.dtype)
                seq_padded = torch.cat([seq, pad_tensor], dim=0)
                mask = [False] * seq.shape[0] + [True] * pad_len
            else:
                seq_padded = seq
                mask = [False] * seq.shape[0]

            padded_kv.append(seq_padded)
            padding_masks.append(mask)

        key_value_tensor = torch.stack(padded_kv, dim=0)  # [batch_size, max_len, llm_dim]
        key_padding_mask = torch.tensor(padding_masks, device=device)  # [batch_size, max_len]
        key_value_tensor = self.norm_kv(key_value_tensor)

        # Expand query tokens across batch size
        queries = self.query_tokens.repeat(batch_size, 1, 1).to(device)  # [batch_size, num_query_tokens, llm_dim]

        # Prevent MultiheadAttention NaN when all elements in key_padding_mask are True for empty graphs
        for row in key_padding_mask:
            if row.all():
                row[0] = False

        # 1. Self-Attention among Query Tokens
        q_self, _ = self.self_attn(query=queries, key=queries, value=queries)
        queries = self.norm1(queries + q_self)

        # 2. Cross-Attention: Queries -> [Nodes ; Edge Triplets ; Global Graph]
        q_cross, _ = self.cross_attn(
            query=queries,
            key=key_value_tensor,
            value=key_value_tensor,
            key_padding_mask=key_padding_mask
        )
        queries = self.norm2(queries + torch.nan_to_num(q_cross, nan=0.0))

        # 3. Feed-Forward Network (FFN)
        q_ffn = self.ffn(queries)
        queries = self.norm3(queries + q_ffn)
        queries = torch.nan_to_num(queries, nan=0.0)

        return queries  # [batch_size, num_query_tokens, llm_dim]


class QFormerGraphLLM(torch.nn.Module):

    def __init__(
        self,
        args,
        **kwargs
    ):
        super().__init__()
        self.args = args
        self.max_txt_len = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens
        self.num_query_tokens = getattr(args, 'num_query_tokens', 16)

        gpu_count = torch.cuda.device_count()
        kwargs = {
            "device_map": "auto",
            "revision": "main",
        }
        if gpu_count > 0:
            kwargs["max_memory"] = {i: f'{size}GiB' for i, size in enumerate(args.max_memory[:gpu_count])}

        self.tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path, use_fast=False, revision=kwargs["revision"], trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
        self.tokenizer.padding_side = 'left'

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        is_vlm = 'vl' in args.llm_model_name.lower() or 'qwen' in args.llm_model_name.lower()

        if is_vlm:
            print(f"Loading Qwen3-VL Model: {args.llm_model_path}...")
            try:
                from transformers import Qwen3VLForConditionalGeneration
                model = Qwen3VLForConditionalGeneration.from_pretrained(
                    args.llm_model_path,
                    quantization_config=bnb_config,
                    torch_dtype=torch.float16,
                    low_cpu_mem_usage=True,
                    trust_remote_code=True,
                    **kwargs
                )
            except Exception as e_qwen3:
                try:
                    from transformers import AutoModelForVision2Seq
                    model = AutoModelForVision2Seq.from_pretrained(
                        args.llm_model_path,
                        quantization_config=bnb_config,
                        torch_dtype=torch.float16,
                        low_cpu_mem_usage=True,
                        trust_remote_code=True,
                        **kwargs
                    )
                except Exception as e_vlm1:
                    print(f"Fallback to AutoModelForCausalLM: {e_vlm1}")
                    model = AutoModelForCausalLM.from_pretrained(
                        args.llm_model_path,
                        quantization_config=bnb_config,
                        torch_dtype=torch.float16,
                        low_cpu_mem_usage=True,
                        trust_remote_code=True,
                        **kwargs
                    )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                args.llm_model_path,
                quantization_config=bnb_config,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                attn_implementation="eager",
                **kwargs
            )

        if args.llm_frozen == 'True':
            print("Freezing Base Model!")
            for name, param in model.named_parameters():
                param.requires_grad = False
        else:
            print("Training Base Model with LORA!")
            model = prepare_model_for_kbit_training(model)
            lora_r: int = 8
            lora_alpha: int = 16
            lora_dropout: float = 0.05
            lora_target_modules = [
                "q_proj",
                "v_proj",
            ]
            config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=lora_target_modules,
                lora_dropout=lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, config)

        self.model = model
        print('Finish loading Base Model!')

        # Extract LLM/VLM hidden dimension dynamically
        if hasattr(model.config, 'hidden_size'):
            llm_dim = model.config.hidden_size
        elif hasattr(model.config, 'text_config') and hasattr(model.config.text_config, 'hidden_size'):
            llm_dim = model.config.text_config.hidden_size
        else:
            llm_dim = 4096

        print(f"Detected Model Hidden Dimension (llm_dim): {llm_dim}")

        # 1. GNN Encoder for Topological Graph Features
        self.graph_encoder = load_gnn_model[args.gnn_model_name](
            in_channels=args.gnn_in_dim,
            out_channels=args.gnn_hidden_dim,
            hidden_channels=args.gnn_hidden_dim,
            num_layers=args.gnn_num_layers,
            dropout=args.gnn_dropout,
            num_heads=args.gnn_num_heads,
        ).to(self.model.device)

        # 2. Q-Former Module combining Raw Node Embeddings (Local) + GNN Graph Embeddings (Global)
        self.qformer = GraphQFormerModule(
            gnn_in_dim=args.gnn_in_dim,
            gnn_hidden_dim=args.gnn_hidden_dim,
            llm_dim=llm_dim,
            num_query_tokens=self.num_query_tokens,
            num_heads=8
        ).to(self.model.device)

        if hasattr(self.model, 'get_input_embeddings'):
            self.word_embedding = self.model.get_input_embeddings()
        elif hasattr(self.model, 'model') and hasattr(self.model.model, 'get_input_embeddings'):
            self.word_embedding = self.model.model.get_input_embeddings()
        else:
            self.word_embedding = self.model.get_input_embeddings()

    @property
    def device(self):
        return list(self.parameters())[0].device

    def maybe_autocast(self, dtype=torch.float16):
        enable_autocast = self.device != torch.device("cpu")
        if enable_autocast:
            return torch.cuda.amp.autocast(dtype=dtype)
        else:
            return contextlib.nullcontext()

    def encode_graphs(self, samples):
        graphs = samples['graph']
        graphs = graphs.to(self.model.device)
        n_embeds, _ = self.graph_encoder(graphs.x, graphs.edge_index.long(), graphs.edge_attr)
        g_embeds = scatter(n_embeds, graphs.batch, dim=0, reduce='mean')
        return g_embeds

    def forward(self, samples):

        questions = self.tokenizer(samples["question"], add_special_tokens=False)
        labels = self.tokenizer(samples["label"], add_special_tokens=False)

        eos_tokens = self.tokenizer(EOS, add_special_tokens=False)
        eos_user_tokens = self.tokenizer(EOS_USER, add_special_tokens=False)
        inst_tokens = self.tokenizer(INST, add_special_tokens=False)

        bos_id = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else (self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else (self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0)

        bos_embeds = self.word_embedding(torch.tensor([bos_id]).to(self.model.device))
        inst_embeds = self.word_embedding(torch.tensor(inst_tokens.input_ids).to(self.model.device))
        pad_embeds = self.word_embedding(torch.tensor(pad_id).to(self.model.device)).unsqueeze(0)

        # Encode Graphs via GNN & Q-Former (Local Raw Nodes + Global GNN Graph Embedding)
        g_embeds = self.encode_graphs(samples)
        graph_soft_tokens = self.qformer(samples['graph'], g_embeds).to(self.word_embedding.weight.dtype)

        batch_size = len(samples['id'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):
            # Format: BOS + [INST] + [Soft Tokens] + [Question] + [/INST] + [Label] + [EOS]
            q_embeds = self.word_embedding(torch.tensor(questions.input_ids[i]).to(self.model.device))
            eos_user_embeds = self.word_embedding(torch.tensor(eos_user_tokens.input_ids).to(self.model.device))
            label_embeds = self.word_embedding(torch.tensor(labels.input_ids[i]).to(self.model.device))
            eos_embeds = self.word_embedding(torch.tensor(eos_tokens.input_ids).to(self.model.device))

            inputs_embeds = torch.cat([bos_embeds, inst_embeds, graph_soft_tokens[i], q_embeds, eos_user_embeds, label_embeds, eos_embeds], dim=0)

            label_input_ids = [IGNORE_INDEX] * (1 + len(inst_tokens.input_ids) + self.num_query_tokens + len(questions.input_ids[i]) + len(eos_user_tokens.input_ids)) + labels.input_ids[i] + eos_tokens.input_ids

            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])
            batch_label_input_ids.append(label_input_ids)

        max_length = max([x.shape[0] for x in batch_inputs_embeds])
        for i in range(batch_size):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
            batch_attention_mask[i] = [0] * pad_length + batch_attention_mask[i]
            batch_label_input_ids[i] = [IGNORE_INDEX] * pad_length + batch_label_input_ids[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(self.model.device).to(self.word_embedding.weight.dtype)
        attention_mask = torch.tensor(batch_attention_mask).to(self.model.device)
        label_input_ids = torch.tensor(batch_label_input_ids).to(self.model.device)

        with self.maybe_autocast():
            kwargs_forward = {
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "return_dict": True,
                "labels": label_input_ids,
            }
            if hasattr(self, 'args') and ('vl' in self.args.llm_model_name.lower() or 'qwen' in self.args.llm_model_name.lower()):
                seq_len = inputs_embeds.shape[1]
                pos_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0).expand(batch_size, -1)
                pos_ids_3d = pos_ids.unsqueeze(0).repeat(3, 1, 1)  # [3, batch_size, seq_len] for Qwen3-VL MRoPE
                kwargs_forward["position_ids"] = pos_ids_3d

            try:
                outputs = self.model(**kwargs_forward)
            except Exception:
                kwargs_forward.pop("position_ids", None)
                outputs = self.model(**kwargs_forward)

            clm_loss = outputs.loss

        # Add InfoNCE Text-Graph Contrastive Alignment Loss if batch_size > 1
        if batch_size > 1:
            contrastive_loss = self.compute_contrastive_loss(graph_soft_tokens, [labels.input_ids[i] for i in range(batch_size)])
            total_loss = clm_loss + 0.1 * contrastive_loss
        else:
            total_loss = clm_loss

        return total_loss

    def compute_contrastive_loss(self, graph_soft_tokens, labels_input_ids_list):
        """
        Computes InfoNCE Graph-Text Contrastive Alignment Loss between 
        Q-Former Soft Tokens and Target Text Label Embeddings.
        """
        device = graph_soft_tokens.device
        batch_size = graph_soft_tokens.shape[0]

        # Pool graph soft tokens [batch_size, num_query_tokens, llm_dim] -> [batch_size, llm_dim]
        z_g = graph_soft_tokens.mean(dim=1)
        z_g = torch.nn.functional.normalize(z_g.float(), p=2, dim=-1)

        # Pool target text label embeddings
        z_t_list = []
        for label_ids in labels_input_ids_list:
            if len(label_ids) > 0:
                t_emb = self.word_embedding(torch.tensor(label_ids).to(device)).mean(dim=0)
            else:
                t_emb = torch.zeros(self.qformer.llm_dim, device=device)
            z_t_list.append(t_emb)
        z_t = torch.stack(z_t_list, dim=0)
        z_t = torch.nn.functional.normalize(z_t.float(), p=2, dim=-1)

        # Cosine Similarity Matrix with temperature = 0.07
        temp = 0.07
        sim = torch.matmul(z_g, z_t.T) / temp  # [batch_size, batch_size]
        targets = torch.arange(batch_size, device=device)

        loss_g2t = torch.nn.functional.cross_entropy(sim, targets)
        loss_t2g = torch.nn.functional.cross_entropy(sim.T, targets)
        contrastive_loss = (loss_g2t + loss_t2g) / 2.0
        return contrastive_loss

    def forward_stage1(self, samples):
        """
        Stage 1: Pure Contrastive Alignment Pre-training.
        Bypasses LLM decoder generation for ultra-fast training of Q-Former & GNN alignment.
        """
        g_embeds = self.encode_graphs(samples)
        graph_soft_tokens = self.qformer(samples['graph'], g_embeds).to(self.word_embedding.weight.dtype)

        labels = self.tokenizer(samples["label"], add_special_tokens=False)
        batch_size = len(samples['id'])

        contrastive_loss = self.compute_contrastive_loss(graph_soft_tokens, [labels.input_ids[i] for i in range(batch_size)])
        return contrastive_loss

    def inference(self, samples):

        questions = self.tokenizer(samples["question"], add_special_tokens=False)

        eos_user_tokens = self.tokenizer(EOS_USER, add_special_tokens=False)
        inst_tokens = self.tokenizer(INST, add_special_tokens=False)

        bos_id = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else (self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else (self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0)

        bos_embeds = self.word_embedding(torch.tensor([bos_id]).to(self.model.device))
        inst_embeds = self.word_embedding(torch.tensor(inst_tokens.input_ids).to(self.model.device))
        pad_embeds = self.word_embedding(torch.tensor(pad_id).to(self.model.device)).unsqueeze(0)

        # Encode Graphs via GNN & Q-Former (Local Raw Nodes + Global GNN Graph Embedding)
        g_embeds = self.encode_graphs(samples)
        graph_soft_tokens = self.qformer(samples['graph'], g_embeds).to(self.word_embedding.weight.dtype)

        batch_size = len(samples['id'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        for i in range(batch_size):
            q_embeds = self.word_embedding(torch.tensor(questions.input_ids[i]).to(self.model.device))
            eos_user_embeds = self.word_embedding(torch.tensor(eos_user_tokens.input_ids).to(self.model.device))

            inputs_embeds = torch.cat([bos_embeds, inst_embeds, graph_soft_tokens[i], q_embeds, eos_user_embeds], dim=0)
            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])

        max_length = max([x.shape[0] for x in batch_inputs_embeds])
        for i in range(batch_size):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
            batch_attention_mask[i] = [0] * pad_length + batch_attention_mask[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(self.model.device).to(self.word_embedding.weight.dtype)
        attention_mask = torch.tensor(batch_attention_mask).to(self.model.device)

        num_beams = getattr(self.args, 'num_beams', 1)
        length_penalty = getattr(self.args, 'length_penalty', 1.0)

        gen_kwargs = {
            "inputs_embeds": inputs_embeds,
            "max_new_tokens": self.max_new_tokens,
            "min_new_tokens": 5,
            "attention_mask": attention_mask,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }

        if num_beams > 1:
            gen_kwargs["num_beams"] = num_beams
            gen_kwargs["length_penalty"] = length_penalty
            gen_kwargs["no_repeat_ngram_size"] = 3
            gen_kwargs["early_stopping"] = True
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = False

        outputs = self.model.generate(**gen_kwargs)
        raw_preds = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        pred = []
        for p in raw_preds:
            p_clean = p.split('</s>')[0].split('<|im_end|>')[0].split('<|endoftext|>')[0].split('<tool_call>')[0].strip()
            p_clean = p_clean.strip('"\'').replace(" .", ".").replace(" ,", ",").replace(" 's", "'s")
            pred.append(p_clean)

        return {'id': samples['id'],
                'pred': pred,
                'label': samples['label'],
                'all_labels': samples.get('all_labels', samples['label']),
                'question': samples['question'],
                'desc': samples['desc'], }

    def print_trainable_params(self):
        trainable_params = 0
        all_param = 0

        for _, param in self.named_parameters():
            num_params = param.numel()

            all_param += num_params
            if param.requires_grad:
                trainable_params += num_params

        return trainable_params, all_param
