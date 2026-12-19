import glob
import os
import torch


def print_trainable_params(model):
    trainable_params = 0
    all_param = 0

    for _, param in model.named_parameters():
        num_params = param.numel()
        all_param += num_params
        if param.requires_grad:
            trainable_params += num_params

    return trainable_params, all_param


def _build_run_stem(args):
    """Single source of truth for checkpoint & prediction filename stems."""
    ablation = getattr(args, 'ablation_mode', 'full')
    ablation_tag = f"_ablation_{ablation}" if ablation and ablation != 'full' else ""
    hint_tag = "_nohint" if getattr(args, 'no_entity_hint', False) else ""
    desc_tag = "_desc" if getattr(args, 'include_desc', False) else ""
    kd_active = bool(getattr(args, 'teacher_cache', '')) and ablation != 'no_kd' and getattr(args, 'lambda_kd', 0.0) > 0
    kd_tag = f"_kd_{getattr(args, 'kd_loss_type', 'jsd')}" if kd_active else ""
    run_tag_raw = str(getattr(args, 'run_tag', '') or '').strip()
    run_tag = f"_{run_tag_raw}" if run_tag_raw else ""
    return (
        f"model_name_{args.model_name}"
        f"_llm_model_name_{args.llm_model_name}"
        f"_llm_frozen_{args.llm_frozen}"
        f"_max_txt_len_{args.max_txt_len}"
        f"_max_new_tokens_{args.max_new_tokens}"
        f"_gnn_model_name_{args.gnn_model_name}"
        f"_patience_{args.patience}"
        f"_num_epochs_{args.num_epochs}"
        f"_seed{args.seed}"
        f"{kd_tag}{ablation_tag}{hint_tag}{desc_tag}{run_tag}"
    )


def get_prediction_path(args):
    out_dir = f"{args.output_dir}/{args.dataset}"
    return f"{out_dir}/{_build_run_stem(args)}.csv"


def get_checkpoint_path(args, is_best=True, cur_epoch=None, stage=None):
    out_dir = f"{args.output_dir}/{args.dataset}"
    stage_val = getattr(args, 'stage', 2) if stage is None else stage
    stage_prefix = "stage1_" if stage_val == 1 else ""
    suffix = "best" if is_best else str(cur_epoch)
    return f"{out_dir}/{stage_prefix}{_build_run_stem(args)}_checkpoint_{suffix}.pth"


def get_stage1_canonical_path(args):
    out_dir = f"{args.output_dir}/{args.dataset}"
    ablation = getattr(args, 'ablation_mode', 'full')
    ablation_tag = f"_{ablation}" if ablation and ablation != 'full' else ""
    qdim = getattr(args, 'qformer_hidden_dim', 768)
    qlayers = getattr(args, 'qformer_num_layers', 2)
    qtoks = getattr(args, 'num_query_tokens', 32)
    qtok_tag = f"_k{qtoks}" if qtoks != 32 else ""
    run_tag_raw = str(getattr(args, 'run_tag', '') or '').strip()
    run_tag = f"_{run_tag_raw}" if run_tag_raw else ""
    return f"{out_dir}/stage1_{args.model_name}_{args.llm_model_name}_q{qdim}x{qlayers}{qtok_tag}{ablation_tag}{run_tag}_checkpoint_best.pth"


def find_stage1_checkpoint(args):
    """Locates the best matching Stage 1 checkpoint for Stage 2 initialization."""
    explicit = getattr(args, 'stage1_ckpt', '')
    if explicit and os.path.exists(explicit):
        return explicit

    candidates = [
        get_stage1_canonical_path(args),
        get_checkpoint_path(args, is_best=True, stage=1),
        f"{args.output_dir}/{args.dataset}/stage1_{args.llm_model_name}_checkpoint_best.pth",
        f"{args.output_dir}/{args.dataset}/stage1_checkpoint_best.pth",
    ]
    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return None


def _save_checkpoint(model, optimizer, cur_epoch, args, is_best=False, best_val_loss=None, best_epoch=None):
    """Save only trainable parameters along with optimizer and training state."""
    os.makedirs(f'{args.output_dir}/{args.dataset}', exist_ok=True)

    param_grad_dic = {
        k: v.requires_grad for (k, v) in model.named_parameters()
    }
    bnb_markers = (".absmax", ".quant_map", ".nested_absmax", ".nested_quant_map", ".quant_state.")
    state_dict = model.state_dict()
    for k in list(state_dict.keys()):
        if (k in param_grad_dic and not param_grad_dic[k]) or any(m in k for m in bnb_markers):
            del state_dict[k]

    save_obj = {
        "model": state_dict,
        "optimizer": optimizer.state_dict(),
        "config": vars(args) if hasattr(args, '__dict__') else args,
        "epoch": cur_epoch,
        "best_val_loss": best_val_loss,
        "best_epoch": cur_epoch if best_epoch is None else best_epoch,
    }
    path = get_checkpoint_path(args, is_best=is_best, cur_epoch=cur_epoch)
    print(f"Saving checkpoint at epoch {cur_epoch} to {path}.")
    torch.save(save_obj, path)

    if getattr(args, 'stage', 2) == 1 and is_best:
        stage1_canonical_path = get_stage1_canonical_path(args)
        torch.save(save_obj, stage1_canonical_path)
        print(f"Saved canonical Stage 1 checkpoint to {stage1_canonical_path}")


def _reload_best_model(model, args):
    """
    Reloads the best Stage 2 checkpoint matching the current architecture,
    LLM backbone, frozen mode, ablation mode, and seed. Never loads Stage 1 weights.
    """
    checkpoint_path = None
    explicit = getattr(args, 'ckpt_path', '')
    if explicit and os.path.exists(explicit):
        checkpoint_path = explicit
    else:
        exact_path = get_checkpoint_path(args, is_best=True, stage=2)
        if os.path.exists(exact_path):
            checkpoint_path = exact_path
        else:
            ablation = getattr(args, 'ablation_mode', 'full')
            ablation_tag = f"_ablation_{ablation}" if ablation and ablation != 'full' else ""
            hint_tag = "_nohint" if getattr(args, 'no_entity_hint', False) else ""
            desc_tag = "_desc" if getattr(args, 'include_desc', False) else ""
            kd_active = bool(getattr(args, 'teacher_cache', '')) and ablation != 'no_kd' and getattr(args, 'lambda_kd', 0.0) > 0
            kd_tag = f"_kd_{getattr(args, 'kd_loss_type', 'jsd')}" if kd_active else ""
            run_tag_raw = str(getattr(args, 'run_tag', '') or '').strip()
            run_tag = f"_{run_tag_raw}" if run_tag_raw else ""
            pattern = (
                f"{args.output_dir}/{args.dataset}/"
                f"model_name_{args.model_name}_llm_model_name_{args.llm_model_name}"
                f"_llm_frozen_{args.llm_frozen}*_seed{args.seed}{kd_tag}{ablation_tag}{hint_tag}{desc_tag}{run_tag}*checkpoint_best.pth"
            )
            matching_files = [
                f for f in glob.glob(pattern)
                if not os.path.basename(f).startswith('stage1_')
            ]
            if matching_files:
                checkpoint_path = sorted(matching_files, key=os.path.getmtime)[-1]
            else:
                checkpoint_path = exact_path

    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading best Stage 2 checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            print(f"⚠️ Unexpected keys when loading checkpoint ({len(unexpected)}): {unexpected[:5]}")
    else:
        print(f"⚠️ Warning: Could not find matching checkpoint file at {checkpoint_path}")

    return model


def _reload_model(model, checkpoint_path):
    """Load model weights from a specific checkpoint file."""
    print(f"Loading checkpoint from {checkpoint_path}.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state, strict=False)
    return model


def _resume_checkpoint(model, optimizer, checkpoint_path):
    """Restores model weights, optimizer state, epoch, and best validation loss for seamless resume."""
    print(f"Resuming full training state from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state, strict=False)

    start_epoch = 0
    best_val_loss = float('inf')
    best_epoch = 0

    if isinstance(checkpoint, dict):
        if "optimizer" in checkpoint and optimizer is not None:
            try:
                optimizer.load_state_dict(checkpoint["optimizer"])
                print("✅ Restored optimizer state.")
            except Exception as e_opt:
                print(f"⚠️ Could not restore optimizer state ({e_opt}); continuing with fresh optimizer.")
        if "epoch" in checkpoint and checkpoint["epoch"] is not None:
            start_epoch = int(checkpoint["epoch"]) + 1
        if checkpoint.get("best_val_loss") is not None:
            best_val_loss = float(checkpoint["best_val_loss"])
        if checkpoint.get("best_epoch") is not None:
            best_epoch = int(checkpoint["best_epoch"])

    return model, start_epoch, best_val_loss, best_epoch
