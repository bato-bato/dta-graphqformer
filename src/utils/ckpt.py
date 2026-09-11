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


def _save_checkpoint(model, optimizer, cur_epoch, args, is_best=False):
    """
    Save the checkpoint at the current epoch.
    """
    os.makedirs(f'{args.output_dir}/{args.dataset}', exist_ok=True)

    param_grad_dic = {
        k: v.requires_grad for (k, v) in model.named_parameters()
    }
    state_dict = model.state_dict()
    for k in list(state_dict.keys()):
        if k in param_grad_dic.keys() and not param_grad_dic[k]:
            # delete parameters that do not require gradient
            del state_dict[k]
    save_obj = {
        "model": state_dict,
        "optimizer": optimizer.state_dict(),
        "config": args,
        "epoch": cur_epoch,
    }
    stage_prefix = f"stage{getattr(args, 'stage', 2)}_" if getattr(args, 'stage', 2) == 1 else ""
    path = f'{args.output_dir}/{args.dataset}/{stage_prefix}model_name_{args.model_name}_llm_model_name_{args.llm_model_name}_llm_frozen_{args.llm_frozen}_max_txt_len_{args.max_txt_len}_max_new_tokens_{args.max_new_tokens}_gnn_model_name_{args.gnn_model_name}_patience_{args.patience}_num_epochs_{args.num_epochs}_seed{args.seed}_checkpoint_{"best" if is_best else cur_epoch}.pth'
    print("Saving checkpoint at epoch {} to {}.".format(cur_epoch, path))
    torch.save(save_obj, path)
    if getattr(args, 'stage', 2) == 1 and is_best:
        stage1_canonical_path = f'{args.output_dir}/{args.dataset}/stage1_{args.llm_model_name}_checkpoint_best.pth'
        torch.save(save_obj, stage1_canonical_path)
        print(f"Saved canonical Stage 1 checkpoint to {stage1_canonical_path}")


def _reload_best_model(model, args):
    """
    Load the best checkpoint for evaluation using flexible glob matching.
    Excludes Stage 1 checkpoints when evaluating Stage 2!
    """
    import glob
    if hasattr(args, 'ckpt_path') and args.ckpt_path and os.path.exists(args.ckpt_path):
        checkpoint_path = args.ckpt_path
    else:
        pattern = f'{args.output_dir}/{args.dataset}/model_name_{args.model_name}*checkpoint_best.pth'
        all_files = glob.glob(pattern)
        matching_files = [f for f in all_files if 'stage1_' not in os.path.basename(f)]
        if len(matching_files) > 0:
            # Get the most recently modified Stage 2 checkpoint
            checkpoint_path = sorted(matching_files, key=os.path.getmtime)[-1]
        else:
            checkpoint_path = f'{args.output_dir}/{args.dataset}/model_name_{args.model_name}_llm_model_name_{args.llm_model_name}_llm_frozen_{args.llm_frozen}_max_txt_len_{args.max_txt_len}_max_new_tokens_{args.max_new_tokens}_gnn_model_name_{args.gnn_model_name}_patience_{args.patience}_num_epochs_{args.num_epochs}_seed{args.seed}_checkpoint_best.pth'

    if os.path.exists(checkpoint_path):
        print(f"Loading best Stage 2 checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"], strict=False)
    else:
        print(f"⚠️ Warning: Could not find checkpoint file at {checkpoint_path}")

    return model


def _reload_model(model, checkpoint_path):
    """
    Load the best checkpoint for evaluation.
    """

    print("Loading checkpoint from {}.".format(checkpoint_path))

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=False)

    return model
