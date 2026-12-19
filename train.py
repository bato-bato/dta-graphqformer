import os
import math
import random
import gc
import json
import wandb
import torch
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_

from src.model import load_model, llama_model_path
from src.dataset import load_dataset
from src.utils.evaluate import eval_funcs, compute_webnlg_metrics_from_pairs
from src.config import parse_args_llama
from src.utils.ckpt import (
    _save_checkpoint,
    _reload_best_model,
    _resume_checkpoint,
    find_stage1_checkpoint,
    get_checkpoint_path,
    get_prediction_path,
    get_stage1_canonical_path,
)
from src.utils.collate import collate_fn
from src.utils.seed import seed_everything
from src.utils.lr_schedule import adjust_optimizer_lrs


def _build_optimizer_and_groups(model, args):
    """
    Builds AdamW with:
      1. Clean decay / no_decay split (never decays LayerNorm, biases, query/role/type/scale params),
      2. Optional differential learning rates (--graph_lr for GNN/Q-Former vs --lr for LoRA),
      3. Optional progressive LoRA warm-start (--lora_warmup_ratio > 0 keeps LoRA frozen initially).
    """
    no_decay_keywords = (
        "bias", "norm", ".ln", "_ln", "role_emb", "token_type_emb", "query_tokens",
        "reverse_edge_emb", "logit_scale", "native_res_scale", "native_triplet_edge_logit",
    )
    base_lora_lr = float(args.lr)
    req_graph_lr = float(getattr(args, 'graph_lr', 0.0) or 0.0)
    base_graph_lr = req_graph_lr if req_graph_lr > 0.0 else base_lora_lr

    graph_decay, graph_no_decay = [], []
    lora_decay, lora_no_decay = [], []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        is_lora = ("lora_" in lname) or name.startswith("model.")
        is_no_decay = (p.ndim < 2) or any(k in lname for k in no_decay_keywords)
        if is_lora:
            (lora_no_decay if is_no_decay else lora_decay).append(p)
        else:
            (graph_no_decay if is_no_decay else graph_decay).append(p)

    graph_params = graph_decay + graph_no_decay
    lora_params = lora_decay + lora_no_decay
    all_params = graph_params + lora_params
    if not all_params:
        raise RuntimeError("No trainable parameters found! Check --llm_frozen and --ablation_mode.")

    lora_ratio = min(0.9, max(0.0, float(getattr(args, 'lora_warmup_ratio', 0.0) or 0.0)))
    can_warmstart = (
        getattr(args, 'stage', 2) == 2
        and getattr(args, 'ablation_mode', 'full') != 'no_graph'
        and lora_ratio > 0.0
        and len(graph_params) > 0
        and len(lora_params) > 0
    )
    lora_start_epoch = lora_ratio * float(args.num_epochs) if can_warmstart else 0.0

    param_groups = []
    if graph_decay:
        param_groups.append({'params': graph_decay, 'lr': base_graph_lr, 'base_lr': base_graph_lr, 'weight_decay': args.wd, 'start_epoch': 0.0, 'group_name': 'graph_decay'})
    if graph_no_decay:
        param_groups.append({'params': graph_no_decay, 'lr': base_graph_lr, 'base_lr': base_graph_lr, 'weight_decay': 0.0, 'start_epoch': 0.0, 'group_name': 'graph_no_decay'})
    if lora_decay:
        param_groups.append({'params': lora_decay, 'lr': 0.0 if can_warmstart else base_lora_lr, 'base_lr': base_lora_lr, 'weight_decay': args.wd, 'start_epoch': lora_start_epoch, 'group_name': 'lora_decay'})
    if lora_no_decay:
        param_groups.append({'params': lora_no_decay, 'lr': 0.0 if can_warmstart else base_lora_lr, 'base_lr': base_lora_lr, 'weight_decay': 0.0, 'start_epoch': lora_start_epoch, 'group_name': 'lora_no_decay'})

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    print(
        f"⚙️ Optimizer groups: graph={len(graph_params)} tensors (lr={base_graph_lr:g}), "
        f"lora={len(lora_params)} tensors (lr={base_lora_lr:g}, warm_start_until_ep={lora_start_epoch:.2f})"
    )
    return optimizer, all_params, lora_params, lora_start_epoch


def _cleanup_cuda():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, 'reset_peak_memory_stats'):
            torch.cuda.reset_peak_memory_stats()


def _build_dataset(args):
    if args.dataset == 'web_nlg':
        kd_cache = (
            getattr(args, 'teacher_cache', '')
            if (getattr(args, 'stage', 2) == 2 and getattr(args, 'ablation_mode', 'full') != 'no_kd')
            else ''
        )
        return load_dataset[args.dataset](
            use_entity_hint=not getattr(args, 'no_entity_hint', False),
            teacher_cache_path=kd_cache,
        )
    return load_dataset[args.dataset]()


def _resolve_model_path(args):
    if getattr(args, 'llm_model_path', ''):
        return args.llm_model_path
    if args.llm_model_name not in llama_model_path:
        raise ValueError(
            f"Unknown --llm_model_name '{args.llm_model_name}'. "
            f"Choose from {list(llama_model_path.keys())} or pass --llm_model_path."
        )
    return llama_model_path[args.llm_model_name]


def main(args):
    # Step 1: Set up wandb & deterministic seeds
    seed = args.seed
    ablation_suffix = f"_{args.ablation_mode}" if args.ablation_mode != 'full' else ""
    wandb.init(
        project=f"{args.project}",
        name=f"{args.dataset}_{args.model_name}_s{args.stage}{ablation_suffix}_seed{seed}",
        config=vars(args),
        mode=getattr(args, 'wandb_mode', 'online'),
    )

    seed_everything(seed=seed)
    print(args)

    if args.stage == 1 and args.batch_size < 2:
        raise ValueError(
            "Stage 1 contrastive alignment pre-training requires --batch_size >= 2 "
            "(recommended: 16 or 32)."
        )

    dataset = _build_dataset(args)
    idx_split = dataset.get_idx_split()
    max_tr = int(getattr(args, 'max_train_samples', 0) or 0)
    max_va = int(getattr(args, 'max_val_samples', 0) or 0)
    max_te = int(getattr(args, 'max_test_samples', 0) or 0)
    if max_tr > 0:
        idx_split['train'] = idx_split['train'][:max_tr]
    if max_va > 0:
        idx_split['val'] = idx_split['val'][:max_va]
    if max_te > 0:
        idx_split['test'] = idx_split['test'][:max_te]
    if max_tr > 0 or max_va > 0 or max_te > 0:
        print(
            f"🧪 [SMOKE/SUBSET MODE] train={len(idx_split['train'])}, "
            f"val={len(idx_split['val'])}, test={len(idx_split['test'])}"
        )
    if args.stage == 1 and (len(idx_split['train']) < args.batch_size or len(idx_split['val']) < args.batch_size):
        raise ValueError(
            f"Stage 1 uses drop_last=True and requires train/val >= batch_size ({args.batch_size}), "
            f"got train={len(idx_split['train'])}, val={len(idx_split['val'])}."
        )

    # Step 2: Build DataLoaders
    train_dataset = [dataset[i] for i in idx_split['train']]
    val_dataset = [dataset[i] for i in idx_split['val']]
    test_dataset = [dataset[i] for i in idx_split['test']]

    # Drop last incomplete batch in Stage 1 so contrastive batch size is never 1
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        drop_last=(args.stage == 1),
        pin_memory=torch.cuda.is_available(),
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        drop_last=(args.stage == 1),
        pin_memory=torch.cuda.is_available(),
        shuffle=False,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
        shuffle=False,
        collate_fn=collate_fn,
    )

    # Step 3: Build Model
    args.llm_model_path = _resolve_model_path(args)
    model = load_model[args.model_name](graph_type=dataset.graph_type, args=args, init_prompt=dataset.prompt)

    if args.stage == 1 and not hasattr(model, 'forward_stage1'):
        raise ValueError(f"Model '{args.model_name}' does not support Stage 1 contrastive pre-training.")

    # Load Stage 1 pretrained checkpoint when starting Stage 2 (unless resuming Stage 2 directly)
    if args.stage == 2 and not (getattr(args, 'resume', False) or getattr(args, 'ckpt_path', '')):
        stage1_file = find_stage1_checkpoint(args)
        if stage1_file is not None:
            print(f"\n📥 --- [Stage 2] Loading Stage 1 Pretrained Contrastive Checkpoint: {stage1_file} ---")
            checkpoint = torch.load(stage1_file, map_location='cpu', weights_only=False)
            state = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
            try:
                missing, unexpected = model.load_state_dict(state, strict=False)
                print(
                    f"✅ Successfully loaded Stage 1 checkpoint! "
                    f"(loaded={len(state) - len(unexpected)}, missing={len(missing)}, unexpected={len(unexpected)})"
                )
            except Exception as e_load:
                print(f"⚠️ Warning: Could not load Stage 1 checkpoint due to architecture shape mismatch:\n{e_load}")
                print("⚠️ Please run Stage 1 with matching --llm_model_name / --qformer_hidden_dim / --qformer_num_layers!")

    # Step 4: Set Optimizer (Differential LR + Clean No-Decay + Progressive LoRA Warm-Start)
    optimizer, params, lora_params, lora_start_epoch = _build_optimizer_and_groups(model, args)

    start_epoch = 0
    best_val_loss = float('inf')
    best_epoch = 0

    if getattr(args, 'resume', False) or getattr(args, 'ckpt_path', ''):
        ckpt_file = args.ckpt_path if getattr(args, 'ckpt_path', '') else get_checkpoint_path(args, is_best=True)
        if os.path.exists(ckpt_file):
            print(f"\n🔄 --- Resuming training from checkpoint: {ckpt_file} ---")
            model, start_epoch, best_val_loss, best_epoch = _resume_checkpoint(model, optimizer, ckpt_file)
            print(f"🔄 Resumed at epoch {start_epoch} (previous best_val_loss={best_val_loss:.4f} at epoch {best_epoch})")
        else:
            print(f"⚠️ Warning: Checkpoint file {ckpt_file} not found. Training from scratch.")

    trainable_params, all_param = model.print_trainable_params()
    print(f"trainable params: {trainable_params:,} || all params: {all_param:,} || trainable%: {100 * trainable_params / max(1, all_param):.4f}%")

    kd_banner = (
        f" | KD: {args.kd_loss_type}(λ={args.lambda_kd}, τ={args.kd_temp})"
        if (args.stage == 2 and getattr(args, 'teacher_cache', '') and args.ablation_mode != 'no_kd' and args.lambda_kd > 0)
        else ""
    )
    print(f"\n🚀 ==================== STARTING TRAINING (STAGE {args.stage} | ABLATION: {args.ablation_mode}{kd_banner}) ====================")

    # Step 5: Training Loop
    remaining_epochs = max(0, args.num_epochs - start_epoch)
    num_training_steps = remaining_epochs * len(train_loader)
    progress_bar = tqdm(range(num_training_steps))
    global_step = start_epoch * len(train_loader)

    lora_currently_frozen = False
    if lora_start_epoch > 0.0 and start_epoch < lora_start_epoch and lora_params:
        for p in lora_params:
            p.requires_grad = False
        lora_currently_frozen = True
        print(f"🔒 [Progressive Warm-Start] Holding LoRA frozen until epoch {lora_start_epoch:.2f} to warm-start GNN/Q-Former/Projector...")

    for epoch in range(start_epoch, args.num_epochs):
        model.train()
        if (
            (args.llm_frozen == 'True' or lora_currently_frozen)
            and hasattr(model, 'model')
            and not getattr(model.model, 'is_gradient_checkpointing', False)
        ):
            model.model.eval()
        epoch_loss = 0.0
        valid_train_steps = 0
        accum_loss = 0.0
        micro_steps_in_accum = 0
        skipped_nan_train = 0

        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            epoch_progress = (step + 1) / max(1, len(train_loader)) + epoch
            if lora_currently_frozen and micro_steps_in_accum == 0 and epoch_progress >= lora_start_epoch:
                for p in lora_params:
                    p.requires_grad = True
                lora_currently_frozen = False
                if hasattr(model, 'model'):
                    model.model.train()
                print(f"\n🔓 [Progressive Warm-Start] Unfroze LoRA adapters at epoch {epoch_progress:.2f}!")

            global_step += 1
            if args.stage == 1:
                loss = model.forward_stage1(batch)
            else:
                loss = model(batch)

            # Guard against NaN/Inf BEFORE backward so previously accumulated valid gradients are preserved
            if not torch.isfinite(loss):
                skipped_nan_train += 1
                print(f"⚠️ Warning: Non-finite Train Loss detected at epoch {epoch + 1}, step {step + 1}. Skipping batch.")
                progress_bar.update(1)
                continue

            loss_scaled = loss / args.grad_steps
            loss_scaled.backward()

            loss_val = float(loss.item())
            epoch_loss += loss_val
            valid_train_steps += 1
            accum_loss += loss_val
            micro_steps_in_accum += 1

            is_update_step = ((step + 1) % args.grad_steps == 0) or ((step + 1) == len(train_loader))
            if is_update_step and micro_steps_in_accum > 0:
                # Re-scale gradients if final window had fewer than grad_steps valid micro-batches
                if micro_steps_in_accum != args.grad_steps:
                    scale_fix = float(args.grad_steps) / float(micro_steps_in_accum)
                    for p in params:
                        if p.grad is not None:
                            p.grad.mul_(scale_fix)

                clip_grad_norm_(params, args.max_grad_norm)
                lrs = adjust_optimizer_lrs(optimizer, epoch_progress, args)
                optimizer.step()
                optimizer.zero_grad()

                lr = max(lrs) if lrs else optimizer.param_groups[0]["lr"]
                wandb.log({
                    'Lr': lr,
                    'Accum Loss': accum_loss / micro_steps_in_accum,
                    'Global Step': global_step,
                })
                accum_loss = 0.0
                micro_steps_in_accum = 0

            # Periodic qualitative monitoring strictly on VALIDATION set (greedy for 4x speed!)
            preview_every = getattr(args, 'preview_every', 1000)
            if preview_every > 0 and (step + 1) % preview_every == 0:
                print(f"\n🔍 --- [Stage {args.stage} | Epoch {epoch + 1} | Step {step + 1}/{len(train_loader)}] Train Loss: {loss_val:.4f} ---")
                if args.stage == 2 and len(val_dataset) > 0:
                    model.eval()
                    with torch.no_grad():
                        inf_kw = {'force_greedy': True} if args.model_name in ('qformer_graph_llm', 'graph_llm') else {}
                        sample_out = model.inference(batch, **inf_kw)
                        print(f"🎯 Train Sample Target: {sample_out['label'][0]}")
                        print(f"🤖 Train Sample Pred  : {sample_out['pred'][0]}")
                        print("-" * 55)

                        num_preview = min(3, len(val_dataset))
                        preview_indices = random.sample(range(len(val_dataset)), num_preview)
                        preview_batch = collate_fn([val_dataset[i] for i in preview_indices])
                        val_out = model.inference(preview_batch, **inf_kw)
                        print(f"🧪 [VALIDATION PREVIEW - {num_preview} Unseen Val Samples]")
                        for idx_i in range(num_preview):
                            print(f"  [{idx_i + 1}/{num_preview}] Val ID #{val_out['id'][idx_i]}:")
                            print(f"    🎯 Target: {val_out['label'][idx_i]}")
                            print(f"    🤖 Pred  : {val_out['pred'][idx_i]}")
                        print("-" * 75 + "\n")
                    model.train()
                    if (
                        (args.llm_frozen == 'True' or lora_currently_frozen)
                        and hasattr(model, 'model')
                        and not getattr(model.model, 'is_gradient_checkpointing', False)
                    ):
                        model.model.eval()

            progress_bar.update(1)

        mean_train_loss = epoch_loss / valid_train_steps if valid_train_steps > 0 else float('inf')
        print(
            f"\n📈 [Epoch {epoch + 1}/{args.num_epochs}] "
            f"Mean Train Loss: {mean_train_loss:.4f} (valid_batches={valid_train_steps}, skipped_nan={skipped_nan_train})"
        )

        # Validation Pass (no arbitrary loss > 25 dropping; true mean loss comparison)
        val_loss_sum = 0.0
        valid_val_steps = 0
        skipped_nan_val = 0
        model.eval()
        with torch.no_grad():
            for step, batch in enumerate(val_loader):
                if args.stage == 1:
                    loss = model.forward_stage1(batch)
                else:
                    loss = model(batch)

                if not torch.isfinite(loss):
                    skipped_nan_val += 1
                    continue

                val_loss_sum += float(loss.item())
                valid_val_steps += 1

                if step == 0 and args.stage == 2:
                    inf_kw = {'force_greedy': True} if args.model_name in ('qformer_graph_llm', 'graph_llm') else {}
                    sample_out = model.inference(batch, **inf_kw)
                    print(f"\n🧪 --- [Epoch {epoch + 1} VALIDATION Sample] ---")
                    print(f"🎯 Target: {sample_out['label'][0]}")
                    print(f"🤖 Pred  : {sample_out['pred'][0]}")
                    print("=" * 70 + "\n")

        mean_val_loss = val_loss_sum / valid_val_steps if valid_val_steps > 0 else float('inf')
        overfit_ratio = mean_val_loss / max(1e-5, mean_train_loss) if math.isfinite(mean_val_loss) and math.isfinite(mean_train_loss) else float('inf')
        is_overfitting = overfit_ratio > 1.5

        val_metrics_str = "N/A"
        log_payload = {
            'Epoch': epoch + 1,
            'Train Loss (Epoch Mean)': mean_train_loss,
            'Val Loss (Epoch Mean)': mean_val_loss,
            'Overfit Ratio (Val/Train)': overfit_ratio,
            'Skipped NaN Train Batches': skipped_nan_train,
            'Skipped NaN Val Batches': skipped_nan_val,
        }

        # Batched Corpus Multi-Ref BLEU-4 & ROUGE-L on validation set (WebNLG Stage 2 only)
        if args.stage == 2 and args.dataset == 'web_nlg' and len(val_dataset) > 0:
            max_val = getattr(args, 'val_eval_samples', 200)
            if max_val <= 0 or max_val >= len(val_dataset):
                val_eval_subset = val_dataset
            elif max_val == 1:
                val_eval_subset = [val_dataset[0]]
            else:
                # Evenly strided sampling across all DBpedia categories & 1-7 triplet lengths
                stride_idx = [int(round(i * (len(val_dataset) - 1) / (max_val - 1))) for i in range(max_val)]
                val_eval_subset = [val_dataset[i] for i in stride_idx]
            val_eval_loader = DataLoader(
                val_eval_subset,
                batch_size=args.eval_batch_size,
                drop_last=False,
                shuffle=False,
                collate_fn=collate_fn,
            )
            val_preds, val_refs_list = [], []
            inf_kw = {'force_greedy': True} if args.model_name in ('qformer_graph_llm', 'graph_llm') else {}
            with torch.no_grad():
                for v_batch in val_eval_loader:
                    v_out = model.inference(v_batch, **inf_kw)
                    val_preds.extend(v_out['pred'])
                    raw_all_labels = v_out.get('all_labels', v_out['label'])
                    for ref_entry in raw_all_labels:
                        if isinstance(ref_entry, list):
                            refs = [str(r).strip() for r in ref_entry if str(r).strip()]
                        else:
                            refs = [r.strip() for r in str(ref_entry).split('|') if r.strip()]
                        val_refs_list.append(refs if refs else [""])

            val_metrics = compute_webnlg_metrics_from_pairs(val_preds, val_refs_list)
            val_metrics_str = (
                f"Corpus BLEU-4: {val_metrics['corpus_bleu4']:.2f} | "
                f"ROUGE-L: {val_metrics['rouge_l']:.2f} | "
                f"chrF: {val_metrics['chrf']:.2f} (n={len(val_preds)})"
            )
            log_payload['Val Corpus BLEU-4'] = val_metrics['corpus_bleu4']
            log_payload['Val ROUGE-L'] = val_metrics['rouge_l']
            log_payload['Val chrF'] = val_metrics['chrf']

        print(f"📊 ==================== [EPOCH {epoch + 1}/{args.num_epochs} MONITORING DASHBOARD] ====================")
        print(f"📉 Train Loss (Mean) : {mean_train_loss:.4f}")
        print(f"🧪 Val Loss   (Mean) : {mean_val_loss:.4f} (valid_batches={valid_val_steps}, skipped_nan={skipped_nan_val})")
        print(f"⚠️ Overfit Ratio     : {overfit_ratio:.2f} {'🔴 (WARNING)' if is_overfitting else '🟢 (OK)'}")
        print(f"🔥 Val Generation    : {val_metrics_str}")
        print("==============================================================================================\n")

        wandb.log(log_payload)

        # Compare MEAN validation loss (never sum!) to prevent NaN-skipped epochs from looking falsely better
        if math.isfinite(mean_val_loss) and mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            best_epoch = epoch
            # Ensure LoRA weights are marked requires_grad=True during checkpoint save so they are never omitted
            if lora_currently_frozen and lora_params:
                for p in lora_params:
                    p.requires_grad = True
            _save_checkpoint(
                model,
                optimizer,
                epoch,
                args,
                is_best=True,
                best_val_loss=best_val_loss,
                best_epoch=best_epoch,
            )
            if lora_currently_frozen and lora_params:
                for p in lora_params:
                    p.requires_grad = False

        print(f'Epoch {epoch} | Mean Val Loss: {mean_val_loss:.4f} | Best Mean Val Loss: {best_val_loss:.4f} | Best Epoch: {best_epoch}')

        if epoch - best_epoch >= args.patience:
            print(f'Early stop at epoch {epoch}')
            break

    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"📊 [PEAK VRAM] {peak_gb:.2f} GB / {total_gb:.1f} GB")

    _cleanup_cuda()

    if args.stage == 1:
        canonical_s1 = get_stage1_canonical_path(args)
        print("\n🎉 ========================================================================================================")
        print("🎉 STAGE 1 (CONTRASTIVE ALIGNMENT PRE-TRAINING) COMPLETE!")
        print(f"💾 Saved canonical Stage 1 pretrained weights to: {canonical_s1}")
        print("👉 Run Stage 2 command now to fine-tune LLM text generation:")
        print(
            f"   python train.py --dataset {args.dataset} --model_name {args.model_name} "
            f"--llm_model_name {args.llm_model_name} --stage 2 --stage1_ckpt {canonical_s1} "
            f"--num_epochs 5 --batch_size 4 --grad_steps 4 --lr 2e-5"
        )
        print("========================================================================================================\n")
        return

    # Step 6: Final Test Evaluation (Stage 2 Only - First and ONLY touch of test_dataset)
    os.makedirs(f'{args.output_dir}/{args.dataset}', exist_ok=True)
    path = get_prediction_path(args)
    print(f'Saving test predictions to: {path}')

    model = _reload_best_model(model, args)
    model.eval()
    progress_bar_test = tqdm(range(len(test_loader)))
    with open(path, "w", encoding="utf-8") as f:
        for _, batch in enumerate(test_loader):
            with torch.no_grad():
                output = model.inference(batch)
                df = pd.DataFrame(output)
                for _, row in df.iterrows():
                    f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
            progress_bar_test.update(1)

    # Step 7: Post-processing & compute standardized test metrics
    test_metric = eval_funcs[args.dataset](path)
    print(f'Test Primary Metric ({args.dataset}): {test_metric}')
    wandb.log({'Test Metric': test_metric})
    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"📊 [PEAK VRAM (incl. Test Eval)] {peak_gb:.2f} GB / {total_gb:.1f} GB")


if __name__ == "__main__":
    args = parse_args_llama()
    main(args)
    _cleanup_cuda()
    gc.collect()
