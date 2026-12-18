import contextlib
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
try:
    from torch_scatter import scatter
except ImportError:
    from torch_geometric.utils import scatter
from src.model.gnn import load_gnn_model
from src.model.qformer_graph_llm import (
    resolve_quantization_mode,
    strip_thinking_blocks,
    LORA_ALL_LINEAR_MODULES,
    LORA_QV_MODULES,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

IGNORE_INDEX = -100


class GraphLLM(torch.nn.Module):
    """
    Original G-Retriever Baseline (Single Mean-Pooled Graph Token + MLP Projector + Textual Graph `desc`).
    Upgraded with backbone-aware chat templates (Llama-2, Llama-3, Qwen2.5, Qwen3 non-thinking),
    auto BF16/4-bit precision, and SDPA so comparisons against DTA-GraphQFormer are 100% fair
    on identical LLM backbones.
    """

    def __init__(self, args, **kwargs):
        super().__init__()
        self.args = args
        self.max_txt_len = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens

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

        print(f"[G-Retriever Baseline] Loading {args.llm_model_path} | quant={self.quant_mode} | attn={attn_impl}")
        for attempt_attn in ([attn_impl, "eager"] if attn_impl != "eager" else ["eager"]):
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    args.llm_model_path,
                    torch_dtype=self.compute_dtype,
                    low_cpu_mem_usage=True,
                    trust_remote_code=True,
                    attn_implementation=attempt_attn,
                    **load_kwargs,
                )
                break
            except Exception as e_attn:
                if attempt_attn == "eager":
                    raise
                print(f"Attention '{attempt_attn}' unavailable ({e_attn}); falling back to 'eager'.")

        if args.llm_frozen == 'True':
            print("Freezing Base LLM!")
            for _, param in model.named_parameters():
                param.requires_grad = False
        else:
            lora_r = getattr(args, 'lora_r', 16)
            lora_alpha = getattr(args, 'lora_alpha', 32)
            lora_dropout = getattr(args, 'lora_dropout', 0.05)
            target_mode = getattr(args, 'lora_target_modules', 'all')
            target_modules = LORA_ALL_LINEAR_MODULES if target_mode == 'all' else LORA_QV_MODULES
            print(f"Training Base LLM with LoRA (r={lora_r}, alpha={lora_alpha}, targets={target_mode})!")
            if self.quant_mode == '4bit':
                model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
                if hasattr(model.config, 'use_cache'):
                    model.config.use_cache = False
            elif getattr(args, 'grad_ckpt', False) and hasattr(model, 'gradient_checkpointing_enable'):
                model.gradient_checkpointing_enable()
                if hasattr(model, 'enable_input_require_grads'):
                    model.enable_input_require_grads()
                if hasattr(model.config, 'use_cache'):
                    model.config.use_cache = False
            config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=target_modules,
                lora_dropout=lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, config)

        self.model = model
        self.word_embedding = self.model.get_input_embeddings()
        embed_device = self.word_embedding.weight.device
        llm_dim = self.word_embedding.embedding_dim if hasattr(self.word_embedding, 'embedding_dim') else 4096

        self._init_prompt_templates()

        self.graph_encoder = load_gnn_model[args.gnn_model_name](
            in_channels=args.gnn_in_dim,
            out_channels=args.gnn_hidden_dim,
            hidden_channels=args.gnn_hidden_dim,
            num_layers=args.gnn_num_layers,
            dropout=args.gnn_dropout,
            num_heads=args.gnn_num_heads,
        ).to(embed_device)

        self.projector = nn.Sequential(
            nn.Linear(args.gnn_hidden_dim, 2048),
            nn.GELU(),
            nn.Linear(2048, llm_dim),
        ).to(embed_device)

    def _init_prompt_templates(self):
        tok = self.tokenizer
        if self.is_qwen:
            self.prefix_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
            if self.is_qwen3_thinking:
                self.suffix_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n", add_special_tokens=False)
            else:
                self.suffix_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
            im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
            valid_im = isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != tok.unk_token_id
            self.eos_ids = [im_end_id] if valid_im else ([tok.eos_token_id] if tok.eos_token_id is not None else [0])
            self.stop_eos_ids = list(dict.fromkeys([
                tid for tid in (im_end_id if valid_im else None, tok.eos_token_id)
                if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id
            ])) or self.eos_ids
        elif self.is_llama3:
            bos_ids = [tok.bos_token_id] if tok.bos_token_id is not None else []
            self.prefix_ids = bos_ids + tok.encode("<|start_header_id|>user<|end_header_id|>\n\n", add_special_tokens=False)
            self.suffix_ids = tok.encode("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False)
            eot_id = tok.convert_tokens_to_ids("<|eot_id|>")
            valid_eot = isinstance(eot_id, int) and eot_id >= 0 and eot_id != tok.unk_token_id
            self.eos_ids = [eot_id] if valid_eot else ([tok.eos_token_id] if tok.eos_token_id is not None else [0])
            self.stop_eos_ids = list(dict.fromkeys([
                tid for tid in (eot_id if valid_eot else None, tok.eos_token_id)
                if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id
            ])) or self.eos_ids
        else:
            bos_ids = [tok.bos_token_id] if tok.bos_token_id is not None else []
            self.prefix_ids = bos_ids + tok.encode("[INST] ", add_special_tokens=False)
            self.suffix_ids = tok.encode(" [/INST] ", add_special_tokens=False)
            self.eos_ids = [tok.eos_token_id] if tok.eos_token_id is not None else tok.encode("</s>", add_special_tokens=False)
            self.stop_eos_ids = list(self.eos_ids)

    @property
    def device(self):
        return self.word_embedding.weight.device

    def maybe_autocast(self, dtype=None):
        dtype = dtype or self.compute_dtype
        if self.device.type == 'cuda':
            if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
                return torch.amp.autocast('cuda', dtype=dtype)
            return torch.cuda.amp.autocast(dtype=dtype)
        return contextlib.nullcontext()

    def encode_graphs(self, samples):
        batch_size = len(samples['id'])
        graphs = samples['graph'].to(self.device)
        n_embeds, _ = self.graph_encoder(graphs.x, graphs.edge_index.long(), graphs.edge_attr)
        g_embeds = scatter(n_embeds, graphs.batch, dim=0, reduce='mean', dim_size=batch_size)
        return g_embeds

    def forward(self, samples):
        device = self.device
        emb_dtype = self.word_embedding.weight.dtype

        questions = self.tokenizer(samples["question"], add_special_tokens=False)
        descriptions = self.tokenizer(samples["desc"], add_special_tokens=False)
        labels = self.tokenizer(samples["label"], add_special_tokens=False)

        prefix_embeds = self.word_embedding(torch.tensor(self.prefix_ids, dtype=torch.long, device=device))
        pad_embeds = self.word_embedding(torch.tensor([self.tokenizer.pad_token_id], dtype=torch.long, device=device))

        graph_embeds = self.projector(self.encode_graphs(samples)).to(dtype=emb_dtype)

        batch_size = len(samples['id'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):
            label_input_ids = labels.input_ids[i][:self.max_new_tokens] + self.eos_ids
            input_ids = descriptions.input_ids[i][:self.max_txt_len] + questions.input_ids[i] + self.suffix_ids + label_input_ids
            inputs_embeds = self.word_embedding(torch.tensor(input_ids, dtype=torch.long, device=device))
            inputs_embeds = torch.cat([prefix_embeds, graph_embeds[i].unsqueeze(0), inputs_embeds], dim=0)

            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])
            lbl_padded = [IGNORE_INDEX] * (inputs_embeds.shape[0] - len(label_input_ids)) + label_input_ids
            batch_label_input_ids.append(lbl_padded)

        max_length = max(x.shape[0] for x in batch_inputs_embeds)
        for i in range(batch_size):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            if pad_length > 0:
                batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]], dim=0)
                batch_attention_mask[i] = [0] * pad_length + batch_attention_mask[i]
                batch_label_input_ids[i] = [IGNORE_INDEX] * pad_length + batch_label_input_ids[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(device=device, dtype=emb_dtype)
        attention_mask = torch.tensor(batch_attention_mask, dtype=torch.long, device=device)
        label_input_ids = torch.tensor(batch_label_input_ids, dtype=torch.long, device=device)
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)

        with self.maybe_autocast():
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                return_dict=True,
                labels=label_input_ids,
            )

        return outputs.loss

    @torch.no_grad()
    def inference(self, samples, force_greedy=False):
        device = self.device
        emb_dtype = self.word_embedding.weight.dtype

        questions = self.tokenizer(samples["question"], add_special_tokens=False)
        descriptions = self.tokenizer(samples["desc"], add_special_tokens=False)

        prefix_embeds = self.word_embedding(torch.tensor(self.prefix_ids, dtype=torch.long, device=device))
        pad_embeds = self.word_embedding(torch.tensor([self.tokenizer.pad_token_id], dtype=torch.long, device=device))

        graph_embeds = self.projector(self.encode_graphs(samples)).to(dtype=emb_dtype)

        batch_size = len(samples['id'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        for i in range(batch_size):
            input_ids = descriptions.input_ids[i][:self.max_txt_len] + questions.input_ids[i] + self.suffix_ids
            inputs_embeds = self.word_embedding(torch.tensor(input_ids, dtype=torch.long, device=device))
            inputs_embeds = torch.cat([prefix_embeds, graph_embeds[i].unsqueeze(0), inputs_embeds], dim=0)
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
        eos_id_arg = self.stop_eos_ids if len(self.stop_eos_ids) > 1 else self.stop_eos_ids[0]

        gen_kwargs = {
            "inputs_embeds": inputs_embeds,
            "max_new_tokens": self.max_new_tokens,
            "attention_mask": attention_mask,
            "do_sample": False,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": eos_id_arg,
            "use_cache": True,
        }
        num_beams = 1 if force_greedy else getattr(self.args, 'num_beams', 1)
        if num_beams > 1:
            gen_kwargs["num_beams"] = num_beams
            gen_kwargs["length_penalty"] = getattr(self.args, 'length_penalty', 1.0)
            gen_kwargs["early_stopping"] = True

        with self.maybe_autocast():
            outputs = self.model.generate(**gen_kwargs)

        raw_preds = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        pred = [
            strip_thinking_blocks(p)
            .split('</s>')[0]
            .split('<|im_end|>')[0]
            .split('<|eot_id|>')[0]
            .split('<|endoftext|>')[0]
            .strip()
            for p in raw_preds
        ]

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
