"""
Option 4 — Privileged Cross-Modal & Cross-Scale Teacher Fine-Tuning & Offline Top-K Logits Extractor.

This script runs ONCE on a high-VRAM GPU (e.g., Google Cloud G4 96GB/48GB with Qwen3-32B
or Qwen2.5-32B in Full BF16) to:
  1. [Optional, Recommended] Fine-tune a Privileged Teacher LoRA adapter that sees the
     EXPLICIT linearized Knowledge Graph triplets (`Subject -> predicate -> Object`) in its prompt,
     and evaluate its Test BLEU-4 / ROUGE-L / chrF as the paper's Upper-Bound Privileged Teacher.
  2. Extract exact causal next-token Top-K logits (`indices: int32`, `values: float16`,
     `target_ids: int32`) for every WebNLG training sample into a single flat ~350 MB cache
     (`teacher_topk_cache.pt`) for ultra-fast, zero-Teacher-VRAM Student distillation.

Important:
  For Logit-Level KD, Teacher and Student MUST share the same tokenizer family:
    - Teacher `qwen3_32b`   -> Student `qwen3_8b` or `qwen3_14b`
    - Teacher `qwen2.5_32b` -> Student `qwen2.5_3b`, `qwen2.5_7b`, or `qwen2.5_14b`
"""

import argparse
import gc
import json
import math
import os
import re
import sys

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable


def _split_camel(text):
    s = str(text).strip().replace("_", " ")
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)
    return re.sub(r"\s+", " ", s).strip()


def format_explicit_triplets_text(triplets):
    """Formats raw WebNLG triplets into crisp, explicit human-readable Knowledge Graph lines."""
    lines = []
    for t in triplets or []:
        if isinstance(t, str):
            parts = [p.strip().replace("_", " ") for p in t.split("|")]
        elif isinstance(t, (list, tuple)):
            parts = [str(p).strip().replace("_", " ") for p in t]
        elif isinstance(t, dict):
            parts = [
                str(t.get("subject", t.get("src", ""))).strip().replace("_", " "),
                str(t.get("predicate", t.get("edge_attr", ""))).strip().replace("_", " "),
                str(t.get("object", t.get("dst", ""))).strip().replace("_", " "),
            ]
        else:
            continue
        if len(parts) >= 3:
            lines.append(f"- ({parts[0]}) --[{_split_camel(parts[1])}]--> ({parts[2]})")
    return "\n".join(lines) if lines else "- (empty)"


def build_privileged_teacher_prompt(triplets):
    """Builds the privileged prompt giving the Teacher FULL explicit graph structure."""
    graph_str = format_explicit_triplets_text(triplets)
    return (
        "Instruction: Write a fluent, accurate, concise natural language sentence that faithfully "
        "expresses ALL relationships in the following Knowledge Graph triplets without omitting or "
        "reversing any relation.\n"
        f"Knowledge Graph Triplets:\n{graph_str}\n"
        "Output: "
    )


def build_chat_template_ids(tokenizer, model_name, model_path):
    """Matches QFormerGraphLLM's exact chat prefix, suffix, and EOS token IDs for 1-to-1 alignment."""
    combined = f"{model_name} {model_path}".lower()
    is_qwen = "qwen" in combined
    is_vlm = "vl" in combined
    is_qwen3_thinking = ("qwen3" in combined) and (not is_vlm)
    is_llama3 = ("llama-3" in combined) or ("llama3" in combined)

    if is_qwen:
        prefix_ids = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
        if is_qwen3_thinking:
            suffix_ids = tokenizer.encode(
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
                add_special_tokens=False,
            )
        else:
            suffix_ids = tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        valid_im_end = isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != tokenizer.unk_token_id
        eos_ids = [im_end_id] if valid_im_end else ([tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else [0])
        stop_ids = list(dict.fromkeys([
            tid for tid in (im_end_id if valid_im_end else None, tokenizer.eos_token_id)
            if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id
        ])) or eos_ids
    elif is_llama3:
        bos_ids = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
        prefix_ids = bos_ids + tokenizer.encode("<|start_header_id|>user<|end_header_id|>\n\n", add_special_tokens=False)
        suffix_ids = tokenizer.encode("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False)
        eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
        valid_eot = isinstance(eot_id, int) and eot_id >= 0 and eot_id != tokenizer.unk_token_id
        eos_ids = [eot_id] if valid_eot else ([tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else [0])
        stop_ids = list(dict.fromkeys([
            tid for tid in (eot_id if valid_eot else None, tokenizer.eos_token_id)
            if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id
        ])) or eos_ids
    else:
        bos_ids = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
        prefix_ids = bos_ids + tokenizer.encode("[INST] ", add_special_tokens=False)
        suffix_ids = tokenizer.encode(" [/INST] ", add_special_tokens=False)
        eos_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else tokenizer.encode("</s>", add_special_tokens=False)
        stop_ids = list(eos_ids)

    return prefix_ids, suffix_ids, eos_ids, stop_ids


def load_webnlg_raw_and_splits(dataset_dir="dataset/web_nlg"):
    raw_path = os.path.join(dataset_dir, "raw_data.json")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"'{raw_path}' not found. Run `python -m src.dataset.preprocess.web_nlg` first."
        )
    with open(raw_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    splits = {}
    split_dir = os.path.join(dataset_dir, "split")
    if os.path.exists(os.path.join(split_dir, "train_indices.txt")):
        for name in ("train", "val", "test"):
            with open(os.path.join(split_dir, f"{name}_indices.txt"), "r", encoding="utf-8") as sf:
                splits[name] = [int(line.strip()) for line in sf if line.strip()]
    else:
        splits = {"train": [], "val": [], "test": []}
        for idx, item in enumerate(raw_data):
            sp = item.get("split", "train")
            if sp in splits:
                splits[sp].append(idx)
            else:
                splits["test"].append(idx)
    return raw_data, splits


def _extract_primary_target(sample):
    if "targets" in sample and isinstance(sample["targets"], list) and sample["targets"]:
        return str(sample["targets"][0]).strip()
    if "all_targets" in sample and sample["all_targets"]:
        raw = sample["all_targets"]
        if isinstance(raw, list) and raw:
            return str(raw[0]).strip()
        parts = [p.strip() for p in str(raw).split("|") if p.strip()]
        if parts:
            return parts[0]
    t = sample.get("target", "")
    if isinstance(t, list) and t:
        return str(t[0]).strip()
    return str(t).strip()


def _load_teacher_model(args, model_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from src.model.qformer_graph_llm import resolve_quantization_mode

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

    quant_mode = resolve_quantization_mode(
        args.quantization, args.teacher_model_name, model_path, total_vram_gb, bf16_supported
    )
    compute_dtype = torch.bfloat16 if (quant_mode == "bf16" or (quant_mode == "4bit" and bf16_supported)) else torch.float16
    attn_impl = "sdpa" if (args.attn_implementation == "auto" and torch.cuda.is_available()) else (
        "eager" if args.attn_implementation == "auto" else args.attn_implementation
    )

    print(
        f"🎓 Loading Privileged Teacher: {model_path} | quant={quant_mode} | "
        f"dtype={compute_dtype} | attn={attn_impl} | detected_vram={f'{total_vram_gb:.1f}GB' if total_vram_gb else 'CPU'}"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    tokenizer.padding_side = "left"

    load_kwargs = {
        "device_map": "auto",
        "torch_dtype": compute_dtype,
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    if quant_mode == "4bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    for attempt_attn in ([attn_impl, "eager"] if attn_impl != "eager" else ["eager"]):
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_path, attn_implementation=attempt_attn, **load_kwargs
            )
            break
        except Exception as e_attn:
            if attempt_attn == "eager":
                raise
            print(f"Attention '{attempt_attn}' unavailable ({e_attn}); falling back to 'eager'.")

    return model, tokenizer, quant_mode, compute_dtype


def finetune_privileged_teacher(model, tokenizer, raw_data, train_indices, val_indices, prefix_ids, suffix_ids, eos_ids, quant_mode, compute_dtype, args):
    """Optionally fine-tunes a lightweight LoRA adapter on the Privileged Teacher (explicit KG -> text)."""
    import random
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from src.model.qformer_graph_llm import LORA_ALL_LINEAR_MODULES

    print(f"\n🔥 --- Fine-tuning Privileged Teacher LoRA for {args.finetune_epochs} epoch(s) on explicit KG triplets ---")
    if quant_mode == "4bit":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=args.teacher_lora_r,
        lora_alpha=args.teacher_lora_r * 2,
        target_modules=LORA_ALL_LINEAR_MODULES,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.teacher_lr, weight_decay=0.01, betas=(0.9, 0.95))

    pad_id = tokenizer.pad_token_id
    device = model.get_input_embeddings().weight.device
    total_steps = math.ceil(len(train_indices) / args.finetune_batch_size) * args.finetune_epochs
    warmup_steps = max(1, int(0.05 * total_steps))
    global_step = 0

    for epoch in range(args.finetune_epochs):
        model.train()
        shuffled = list(train_indices)
        random.Random(args.seed + epoch).shuffle(shuffled)
        optimizer.zero_grad()
        epoch_loss = 0.0
        valid_steps = 0
        micro_count = 0

        pbar = tqdm(range(0, len(shuffled), args.finetune_batch_size), desc=f"Teacher FT Epoch {epoch + 1}/{args.finetune_epochs}")
        for start in pbar:
            batch_ids = shuffled[start:start + args.finetune_batch_size]
            seqs, lbls = [], []
            for sid in batch_ids:
                item = raw_data[sid]
                p_ids = tokenizer.encode(build_privileged_teacher_prompt(item.get("triplets", [])), add_special_tokens=False)[:args.max_txt_len]
                t_ids = tokenizer.encode(_extract_primary_target(item), add_special_tokens=False)[:args.max_new_tokens]
                prompt_full = prefix_ids + p_ids + suffix_ids
                target_full = t_ids + eos_ids
                seqs.append(prompt_full + target_full)
                lbls.append([-100] * len(prompt_full) + target_full)

            max_len = max(len(s) for s in seqs)
            input_ids = torch.tensor([[pad_id] * (max_len - len(s)) + s for s in seqs], dtype=torch.long, device=device)
            attn_mask = torch.tensor([[0] * (max_len - len(s)) + [1] * len(s) for s in seqs], dtype=torch.long, device=device)
            labels = torch.tensor([[-100] * (max_len - len(l)) + l for l in lbls], dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=compute_dtype) if device.type == "cuda" else _nullcontext():
                loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels).loss

            if not torch.isfinite(loss):
                continue

            (loss / args.finetune_grad_steps).backward()
            epoch_loss += float(loss.item())
            valid_steps += 1
            micro_count += 1
            global_step += 1

            is_last = (start + args.finetune_batch_size) >= len(shuffled)
            if micro_count == args.finetune_grad_steps or is_last:
                if micro_count != args.finetune_grad_steps:
                    scale_fix = float(args.finetune_grad_steps) / float(micro_count)
                    for p in params:
                        if p.grad is not None:
                            p.grad.mul_(scale_fix)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                if global_step < warmup_steps:
                    lr = args.teacher_lr * (global_step / warmup_steps)
                else:
                    prog = min(1.0, (global_step - warmup_steps) / max(1, total_steps - warmup_steps))
                    lr = args.teacher_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
                optimizer.param_groups[0]["lr"] = lr
                optimizer.step()
                optimizer.zero_grad()
                micro_count = 0

        print(f"📈 [Teacher FT Epoch {epoch + 1}] Mean Train Loss: {epoch_loss / max(1, valid_steps):.4f}")

    lora_save_dir = os.path.join(args.output_dir, f"teacher_lora_{args.teacher_model_name}_seed{args.seed}")
    os.makedirs(lora_save_dir, exist_ok=True)
    model.save_pretrained(lora_save_dir)
    print(f"💾 Saved Privileged Teacher LoRA adapter to: {lora_save_dir}")

    # Disable gradient checkpointing & release optimizer state before fast KV-cache eval/extraction
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    del optimizer, params
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model


def evaluate_privileged_teacher(model, tokenizer, raw_data, test_indices, prefix_ids, suffix_ids, stop_ids, compute_dtype, args):
    """Evaluates Privileged Teacher on WebNLG test set to obtain the paper's Upper-Bound reference row."""
    import torch
    from src.model.qformer_graph_llm import strip_thinking_blocks
    from src.utils.evaluate import get_accuracy_web_nlg

    print(f"\n🧪 Evaluating Privileged Teacher on WebNLG Test Split ({len(test_indices)} samples)...")
    os.makedirs(args.output_dir, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True

    device = model.get_input_embeddings().weight.device
    pad_id = tokenizer.pad_token_id
    eos_arg = stop_ids if len(stop_ids) > 1 else stop_ids[0]
    pred_path = os.path.join(args.output_dir, f"teacher_{args.teacher_model_name}_test_preds.csv")

    with open(pred_path, "w", encoding="utf-8") as fout:
        for start in tqdm(range(0, len(test_indices), args.eval_batch_size), desc="Teacher Test Eval"):
            batch_ids = test_indices[start:start + args.eval_batch_size]
            prompts = []
            for sid in batch_ids:
                p_ids = tokenizer.encode(build_privileged_teacher_prompt(raw_data[sid].get("triplets", [])), add_special_tokens=False)[:args.max_txt_len]
                prompts.append(prefix_ids + p_ids + suffix_ids)

            max_len = max(len(p) for p in prompts)
            input_ids = torch.tensor([[pad_id] * (max_len - len(p)) + p for p in prompts], dtype=torch.long, device=device)
            attn_mask = torch.tensor([[0] * (max_len - len(p)) + [1] * len(p) for p in prompts], dtype=torch.long, device=device)

            gen_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "max_new_tokens": args.max_new_tokens,
                "min_new_tokens": 3,
                "pad_token_id": pad_id,
                "eos_token_id": eos_arg,
                "do_sample": False,
                "use_cache": True,
            }
            if args.num_beams > 1:
                gen_kwargs["num_beams"] = args.num_beams
                gen_kwargs["early_stopping"] = True
            # Note: NEVER enable no_repeat_ngram_size=3 on input_ids prompts, as it bans
            # copying 3-digit numbers and multi-subword entity names from the prompt!
            if getattr(args, "no_repeat_ngram_size", 0) > 0:
                gen_kwargs["no_repeat_ngram_size"] = args.no_repeat_ngram_size

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=compute_dtype) if device.type == "cuda" else _nullcontext():
                    out_ids = model.generate(**gen_kwargs)

            gen_only = out_ids[:, input_ids.shape[1]:]
            decoded = tokenizer.batch_decode(gen_only, skip_special_tokens=True)
            for sid, raw_pred in zip(batch_ids, decoded):
                p_clean = strip_thinking_blocks(raw_pred)
                p_clean = (
                    p_clean.split("</s>")[0]
                    .split("<|im_end|>")[0]
                    .split("<|eot_id|>")[0]
                    .split("<|endoftext|>")[0]
                    .strip()
                    .strip('"\'')
                )
                targets_list = raw_data[sid].get("targets")
                if not isinstance(targets_list, list) or not targets_list:
                    targets_list = [_extract_primary_target(raw_data[sid])]
                fout.write(json.dumps({
                    "id": sid,
                    "pred": p_clean,
                    "label": _extract_primary_target(raw_data[sid]),
                    "all_labels": targets_list,
                }, ensure_ascii=False) + "\n")

    score = get_accuracy_web_nlg(pred_path, raw_data_path=os.path.join(args.dataset_dir, "raw_data.json"))
    print(f"🏆 Privileged Teacher Upper-Bound Test Corpus BLEU-4: {score:.2f}")
    return score


def extract_offline_topk_cache(model, tokenizer, raw_data, target_indices, prefix_ids, suffix_ids, eos_ids, compute_dtype, args, model_path):
    """
    Runs a single no_grad pass over `target_indices` and saves exact causal next-token
    Top-K logits into one compact flat tensor cache (`teacher_topk_cache.pt`).
    """
    import torch

    model.eval()
    device = model.get_input_embeddings().weight.device
    pad_id = tokenizer.pad_token_id
    top_k = args.kd_top_k

    all_indices_chunks = []
    all_values_chunks = []
    all_targets_chunks = []
    sample_spans = {}
    cursor = 0

    print(f"\n⚡ Extracting Top-{top_k} Privileged Teacher Logits for {len(target_indices):,} samples (batch_size={args.batch_size})...")

    with torch.no_grad():
        for start in tqdm(range(0, len(target_indices), args.batch_size), desc="Extracting Top-K Logits"):
            batch_sids = target_indices[start:start + args.batch_size]
            seqs = []
            prompt_lens = []
            target_id_lists = []

            for sid in batch_sids:
                item = raw_data[sid]
                p_ids = tokenizer.encode(build_privileged_teacher_prompt(item.get("triplets", [])), add_special_tokens=False)[:args.max_txt_len]
                t_ids = tokenizer.encode(_extract_primary_target(item), add_special_tokens=False)[:args.max_new_tokens]
                prompt_full = prefix_ids + p_ids + suffix_ids
                target_full = t_ids + eos_ids
                seqs.append(prompt_full + target_full)
                prompt_lens.append(len(prompt_full))
                target_id_lists.append(target_full)

            max_len = max(len(s) for s in seqs)
            pad_lens = [max_len - len(s) for s in seqs]
            input_ids = torch.tensor([[pad_id] * pl + s for pl, s in zip(pad_lens, seqs)], dtype=torch.long, device=device)
            attn_mask = torch.tensor([[0] * pl + [1] * len(s) for pl, s in zip(pad_lens, seqs)], dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=compute_dtype) if device.type == "cuda" else _nullcontext():
                logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits  # [B, S, V]

            for b_idx, (sid, pl, pr_len, tgt_ids) in enumerate(zip(batch_sids, pad_lens, prompt_lens, target_id_lists)):
                tgt_len = len(tgt_ids)
                # Causal shift: logit at position (pl + pr_len - 1 + t) predicts target token t
                pos_start = pl + pr_len - 1
                pos_end = pos_start + tgt_len
                pred_logits = logits[b_idx, pos_start:pos_end, :].float()  # [tgt_len, V]

                vals, inds = torch.topk(pred_logits, k=top_k, dim=-1)
                all_indices_chunks.append(inds.to(dtype=torch.int32).cpu())
                all_values_chunks.append(vals.to(dtype=torch.float16).cpu())
                all_targets_chunks.append(torch.tensor(tgt_ids, dtype=torch.int32))
                sample_spans[int(sid)] = (cursor, cursor + tgt_len)
                cursor += tgt_len

    flat_indices = torch.cat(all_indices_chunks, dim=0)
    flat_values = torch.cat(all_values_chunks, dim=0)
    flat_targets = torch.cat(all_targets_chunks, dim=0)

    meta = {
        "teacher_model_name": args.teacher_model_name,
        "teacher_model_path": model_path,
        "vocab_size": int(model.config.vocab_size),
        "top_k": int(top_k),
        "num_samples": len(sample_spans),
        "total_tokens": int(cursor),
        "max_new_tokens": int(args.max_new_tokens),
        "finetuned": bool(args.finetune_epochs > 0 or args.teacher_lora_ckpt),
    }

    os.makedirs(args.output_dir, exist_ok=True)
    cache_path = os.path.join(args.output_dir, f"teacher_topk_{args.teacher_model_name}_k{top_k}.pt")
    meta_path = os.path.join(args.output_dir, f"teacher_topk_{args.teacher_model_name}_k{top_k}_meta.json")

    torch.save({
        "meta": meta,
        "indices": flat_indices,
        "values": flat_values,
        "target_ids": flat_targets,
        "sample_spans": sample_spans,
    }, cache_path)

    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, ensure_ascii=False, indent=2)

    size_mb = os.path.getsize(cache_path) / (1024 ** 2)
    print("\n✅ ==================== TEACHER TOP-K CACHE READY ====================")
    print(f"🎓 Teacher Model   : {args.teacher_model_name} ({model_path})")
    print(f"📦 Cache File      : {cache_path} ({size_mb:.1f} MB)")
    print(f"📊 Samples / Tokens: {len(sample_spans):,} samples / {cursor:,} target tokens (Top-{top_k})")
    print("👉 Pass this to Student Stage 2 training:")
    print(f"   python train.py --dataset web_nlg --model_name qformer_graph_llm --llm_model_name <matching_student> --stage 2 --teacher_cache {cache_path} --lambda_kd 0.5 --kd_loss_type jsd")
    print("======================================================================\n")
    return cache_path


class _nullcontext:
    def __enter__(self):
        return None
    def __exit__(self, *exc):
        return False


def main():
    from src.model import llama_model_path
    from src.utils.seed import seed_everything

    parser = argparse.ArgumentParser(description="Option 4: Privileged Textual-Graph Teacher Fine-Tuning & Offline Top-K Logits Extractor.")
    parser.add_argument("--teacher_model_name", type=str, default="qwen3_32b", help="Teacher backbone key in llama_model_path (e.g. qwen3_32b, qwen2.5_32b, qwen3_14b)")
    parser.add_argument("--teacher_model_path", type=str, default="", help="Optional custom HuggingFace teacher path")
    parser.add_argument("--teacher_lora_ckpt", type=str, default="", help="Optional existing fine-tuned Teacher LoRA directory")
    parser.add_argument("--dataset_dir", type=str, default="dataset/web_nlg", help="WebNLG dataset directory")
    parser.add_argument("--output_dir", type=str, default="output/teacher_cache", help="Output directory for Top-K cache and Teacher checkpoints")
    parser.add_argument("--quantization", type=str, default="auto", choices=["auto", "bf16", "fp16", "4bit"])
    parser.add_argument("--attn_implementation", type=str, default="auto", choices=["auto", "sdpa", "flash_attention_2", "eager"])
    parser.add_argument("--kd_top_k", type=int, default=64, help="Number of Top-K teacher logits to cache per target token")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for fast Top-K logit extraction")
    parser.add_argument("--max_txt_len", type=int, default=384)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)

    # Optional Teacher LoRA fine-tuning (highly recommended for peak Teacher calibration & paper Upper-Bound row)
    parser.add_argument("--finetune_epochs", type=int, default=1, help="Epochs to fine-tune Privileged Teacher LoRA on explicit KG (0 = zero-shot instruct teacher)")
    parser.add_argument("--finetune_batch_size", type=int, default=8)
    parser.add_argument("--finetune_grad_steps", type=int, default=2)
    parser.add_argument("--teacher_lr", type=float, default=2e-5)
    parser.add_argument("--teacher_lora_r", type=int, default=16)

    # Optional Upper-Bound Teacher test evaluation
    parser.add_argument("--eval_teacher", action="store_true", help="Evaluate Privileged Teacher on WebNLG test set (paper upper-bound row)")
    parser.add_argument("--eval_only", action="store_true", help="Only evaluate Teacher on test split without re-extracting Top-K cache")
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--no_repeat_ngram_size", type=int, default=0, help="Default 0 (disabled) to avoid blocking prompt entity/number copying")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    seed_everything(args.seed)
    model_path = args.teacher_model_path or llama_model_path.get(args.teacher_model_name)
    if not model_path:
        print(f"❌ Unknown --teacher_model_name '{args.teacher_model_name}'. Available: {list(llama_model_path.keys())}")
        sys.exit(1)

    raw_data, splits = load_webnlg_raw_and_splits(args.dataset_dir)
    print(f"📊 Loaded WebNLG splits: Train={len(splits['train']):,}, Val={len(splits['val']):,}, Test={len(splits['test']):,}")

    model, tokenizer, quant_mode, compute_dtype = _load_teacher_model(args, model_path)
    prefix_ids, suffix_ids, eos_ids, stop_ids = build_chat_template_ids(tokenizer, args.teacher_model_name, model_path)

    if args.teacher_lora_ckpt and os.path.exists(args.teacher_lora_ckpt):
        from peft import PeftModel
        print(f"🔄 Loading existing Privileged Teacher LoRA adapter from '{args.teacher_lora_ckpt}'...")
        model = PeftModel.from_pretrained(model, args.teacher_lora_ckpt)
    elif args.finetune_epochs > 0:
        model = finetune_privileged_teacher(
            model, tokenizer, raw_data, splits["train"], splits["val"],
            prefix_ids, suffix_ids, eos_ids, quant_mode, compute_dtype, args,
        )

    if args.eval_teacher or args.eval_only:
        evaluate_privileged_teacher(
            model, tokenizer, raw_data, splits["test"],
            prefix_ids, suffix_ids, stop_ids, compute_dtype, args,
        )

    if not args.eval_only:
        extract_offline_topk_cache(
            model, tokenizer, raw_data, splits["train"],
            prefix_ids, suffix_ids, eos_ids, compute_dtype, args, model_path,
        )

    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
