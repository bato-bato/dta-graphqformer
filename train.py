import os
import math
import wandb
import gc
from tqdm import tqdm
import torch
import json
import pandas as pd
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_

from src.model import load_model, llama_model_path
from src.dataset import load_dataset
from src.utils.evaluate import eval_funcs
from src.config import parse_args_llama
from src.utils.ckpt import _save_checkpoint, _reload_best_model
from src.utils.collate import collate_fn
from src.utils.seed import seed_everything
from src.utils.lr_schedule import adjust_learning_rate


def main(args):

    # Step 1: Set up wandb
    seed = args.seed
    wandb.init(project=f"{args.project}",
               name=f"{args.dataset}_{args.model_name}_seed{seed}",
               config=args)

    seed_everything(seed=args.seed)
    print(args)

    dataset = load_dataset[args.dataset]()
    idx_split = dataset.get_idx_split()

    # Step 2: Build Node Classification Dataset
    train_dataset = [dataset[i] for i in idx_split['train']]
    val_dataset = [dataset[i] for i in idx_split['val']]
    test_dataset = [dataset[i] for i in idx_split['test']]

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, drop_last=True, pin_memory=True, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, drop_last=False, pin_memory=True, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.eval_batch_size, drop_last=False, pin_memory=True, shuffle=False, collate_fn=collate_fn)

    # Step 3: Build Model
    args.llm_model_path = llama_model_path[args.llm_model_name]
    model = load_model[args.model_name](graph_type=dataset.graph_type, args=args, init_prompt=dataset.prompt)

    # Load Stage 1 checkpoint if running Stage 2
    if args.stage == 2:
        stage1_file = getattr(args, 'stage1_ckpt', '')
        if not stage1_file or not os.path.exists(stage1_file):
            stage1_file = f'{args.output_dir}/{args.dataset}/stage1_{args.llm_model_name}_checkpoint_best.pth'
        if not os.path.exists(stage1_file):
            stage1_file = f'{args.output_dir}/{args.dataset}/stage1_checkpoint_best.pth'

        if os.path.exists(stage1_file):
            print(f"\n📥 --- [Stage 2] Loading Stage 1 Pretrained Contrastive Checkpoint: {stage1_file} ---")
            checkpoint = torch.load(stage1_file, map_location='cpu', weights_only=False)
            if 'model' in checkpoint:
                checkpoint = checkpoint['model']
            try:
                model.load_state_dict(checkpoint, strict=False)
                print("✅ Successfully loaded Stage 1 checkpoint!")
            except Exception as e_load:
                print(f"⚠️ Warning: Could not load Stage 1 checkpoint due to architecture shape mismatch:\n{e_load}")
                print("⚠️ Please run Stage 1 for this specific LLM backbone first!")

    if getattr(args, 'resume', False) or getattr(args, 'ckpt_path', ''):
        ckpt_file = args.ckpt_path if getattr(args, 'ckpt_path', '') else f'{args.output_dir}/{args.dataset}/model_name_{args.model_name}_llm_model_name_{args.llm_model_name}_llm_frozen_{args.llm_frozen}_max_txt_len_{args.max_txt_len}_max_new_tokens_{args.max_new_tokens}_gnn_model_name_{args.gnn_model_name}_patience_{args.patience}_num_epochs_{args.num_epochs}_seed{seed}_checkpoint_best.pth'
        if os.path.exists(ckpt_file):
            print(f"\n🔄 --- Resuming training from checkpoint: {ckpt_file} ---")
            from src.utils.ckpt import _reload_model
            model = _reload_model(model, ckpt_file)
        else:
            print(f"⚠️ Warning: Checkpoint file {ckpt_file} not found. Training from scratch.")

    # Step 4 Set Optimizer
    params = [p for _, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{'params': params, 'lr': args.lr, 'weight_decay': args.wd}, ],
        betas=(0.9, 0.95)
    )
    trainable_params, all_param = model.print_trainable_params()
    print(f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}")

    print(f"\n🚀 ==================== STARTING TRAINING (STAGE {args.stage}) ====================")

    # Step 5. Training
    num_training_steps = args.num_epochs * len(train_loader)
    progress_bar = tqdm(range(num_training_steps))
    best_val_loss = float('inf')
    best_epoch = 0

    for epoch in range(args.num_epochs):

        model.train()
        epoch_loss, accum_loss = 0., 0.

        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):

            if args.stage == 1:
                loss = model.forward_stage1(batch)
            else:
                loss = model(batch)

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"⚠️ Warning: NaN/Inf Loss detected at step {step + 1}. Skipping batch.")
                optimizer.zero_grad()
                continue

            loss_scaled = loss / args.grad_steps
            loss_scaled.backward()

            epoch_loss += loss.item()
            accum_loss += loss.item()

            if (step + 1) % args.grad_steps == 0 or (step + 1) == len(train_loader):
                clip_grad_norm_(params, 0.1)
                adjust_learning_rate(optimizer.param_groups[0], args.lr, step / len(train_loader) + epoch, args)
                optimizer.step()
                optimizer.zero_grad()

                lr = optimizer.param_groups[0]["lr"]
                wandb.log({'Lr': lr})
                wandb.log({'Accum Loss': accum_loss / args.grad_steps})
                accum_loss = 0.

            if (step + 1) % 500 == 0:
                print(f"\n🔍 --- [Stage {args.stage} | Step {step + 1}/{num_training_steps}] Train Loss: {loss.item():.4f} ---")
                if args.stage == 2:
                    model.eval()
                    with torch.no_grad():
                        sample_out = model.inference(batch)
                        print(f"🎯 Mẫu Train (Target) : {sample_out['label'][0]}")
                        print(f"🤖 Mô hình dịch (Pred): {sample_out['pred'][0]}")
                    print("-" * 55 + "\n")

                    print(f"\n🧪 ==================== [Step {step + 1}] TRAIN LOSS: {loss.item():.4f} | IN THỬ 10 MẪU TEST (UNSEEN DATA) ====================")
                    with torch.no_grad():
                        import random
                        num_samples = min(10, len(test_dataset))
                        sample_indices = random.sample(range(len(test_dataset)), num_samples)
                        for idx_i, test_idx in enumerate(sample_indices):
                            test_batch = collate_fn([test_dataset[test_idx]])
                            test_out = model.inference(test_batch)
                            print(f"[{idx_i + 1}/{num_samples}] Mẫu Test Index #{test_dataset[test_idx]['id']}:")
                            print(f"  🎯 Target: {test_out['label'][0]}")
                            print(f"  🤖 Pred  : {test_out['pred'][0]}")
                            print("-" * 75)
                    print("=========================================================================================================\n")
                    model.train()

            progress_bar.update(1)

        mean_train_loss = epoch_loss / len(train_loader)
        print(f"\n📈 [Epoch {epoch + 1}/{args.num_epochs}] Train Loss Trung Bình: {mean_train_loss:.4f}")
        wandb.log({'Train Loss (Epoch Mean)': mean_train_loss})

        val_loss = 0.
        valid_val_steps = 0
        eval_output = []
        model.eval()
        with torch.no_grad():
            for step, batch in enumerate(val_loader):
                if args.stage == 1:
                    loss = model.forward_stage1(batch)
                else:
                    loss = model(batch)

                if torch.isnan(loss) or torch.isinf(loss) or loss.item() > 25.0:
                    continue

                val_loss += loss.item()
                valid_val_steps += 1

                if step == 0 and args.stage == 2:
                    sample_out = model.inference(batch)
                    print(f"\n🧪 --- [Epoch {epoch + 1} VALIDATION - Dữ liệu MỚI chưa từng thấy (Unseen Data)] ---")
                    print(f"🎯 Nhãn đúng (Target) : {sample_out['label'][0]}")
                    print(f"🤖 Mô hình dịch (Pred): {sample_out['pred'][0]}")
                    print("=" * 70 + "\n")

        # Calculate Overfitting Ratio and Val Multi-Ref BLEU-4
        mean_val_loss = val_loss / max(1, valid_val_steps)
        overfit_ratio = mean_val_loss / max(1e-5, mean_train_loss)
        is_overfitting = overfit_ratio > 1.5

        val_bleu_str = "N/A (Stage 1)"
        if args.stage == 2:
            model.eval()
            with torch.no_grad():
                val_bleu_scores = []
                num_val_eval = min(100, len(val_dataset))
                from src.utils.evaluate import _multi_ref_sentence_bleu
                for v_idx in range(num_val_eval):
                    v_item = val_dataset[v_idx]
                    v_batch = collate_fn([v_item])
                    v_out = model.inference(v_batch)
                    p_clean = str(v_out['pred'][0]).strip().lower().replace(',', ' ').replace('.', ' ').split()
                    raw_refs = str(v_item.get('all_labels', v_item['label'])).split('|')
                    refs_toks = [str(r).strip().lower().replace(',', ' ').replace('.', ' ').split() for r in raw_refs if str(r).strip()]
                    val_bleu_scores.append(_multi_ref_sentence_bleu(refs_toks, p_clean))
                val_bleu = sum(val_bleu_scores) / max(1, len(val_bleu_scores))
                val_bleu_str = f"{val_bleu:.2f} %"
                wandb.log({'Val Multi-Ref BLEU-4': val_bleu})

        print(f"📊 ==================== [EPOCH {epoch + 1}/{args.num_epochs} OVERFIT MONITORING DASHBOARD] ====================")
        print(f"📉 Train Loss (Mean)     : {mean_train_loss:.4f}")
        print(f"🧪 Val Loss   (Mean)     : {mean_val_loss:.4f}")
        print(f"⚠️ Overfitting Ratio     : {overfit_ratio:.2f} {'🔴 (CẢNH BÁO OVERFIT)' if is_overfitting else '🟢 (AN TOÀN)'}")
        print(f"🔥 Val Multi-Ref BLEU-4  : {val_bleu_str}")
        print(f"=========================================================================================================\n")

        wandb.log({
            'Train Loss (Epoch Mean)': mean_train_loss,
            'Val Loss (Epoch Mean)': mean_val_loss,
            'Overfit Ratio (Val/Train)': overfit_ratio,
        })

        if not math.isnan(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            _save_checkpoint(model, optimizer, epoch, args, is_best=True)
            best_epoch = epoch

        print(f'Epoch {epoch} Val Loss {val_loss} Best Val Loss {best_val_loss} Best Epoch {best_epoch}')

        if epoch - best_epoch >= args.patience:
            print(f'Early stop at epoch {epoch}')
            break

    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()

    if args.stage == 1:
        print("\n🎉 ========================================================================================================")
        print("🎉 STAGE 1 (CONTRASTIVE ALIGNMENT PRE-TRAINING) COMPLETE!")
        print(f"💾 Saved canonical Stage 1 pretrained weights to: {args.output_dir}/{args.dataset}/stage1_checkpoint_best.pth")
        print("👉 Run Stage 2 command now to fine-tune LLM text generation:")
        print(f"   python train.py --dataset {args.dataset} --model_name {args.model_name} --llm_model_name {args.llm_model_name} --stage 2 --num_epochs 5 --batch_size 1 --grad_steps 8")
        print("========================================================================================================\n")
        return

    # Step 5. Evaluating (Stage 2 Only)
    os.makedirs(f'{args.output_dir}/{args.dataset}', exist_ok=True)
    path = f'{args.output_dir}/{args.dataset}/model_name_{args.model_name}_llm_model_name_{args.llm_model_name}_llm_frozen_{args.llm_frozen}_max_txt_len_{args.max_txt_len}_max_new_tokens_{args.max_new_tokens}_gnn_model_name_{args.gnn_model_name}_patience_{args.patience}_num_epochs_{args.num_epochs}_seed{seed}.csv'
    print(f'path: {path}')

    model = _reload_best_model(model, args)
    model.eval()
    progress_bar_test = tqdm(range(len(test_loader)))
    with open(path, "w") as f:
        for step, batch in enumerate(test_loader):
            with torch.no_grad():
                output = model.inference(batch)
                df = pd.DataFrame(output)
                for _, row in df.iterrows():
                    f.write(json.dumps(dict(row)) + "\n")
            progress_bar_test.update(1)

    # Step 6. Post-processing & compute metrics
    acc = eval_funcs[args.dataset](path)
    print(f'Test Acc {acc}')
    wandb.log({'Test Acc': acc})


if __name__ == "__main__":

    args = parse_args_llama()

    main(args)
    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()
    gc.collect()
