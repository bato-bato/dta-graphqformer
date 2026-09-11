import os
import torch
import wandb
import gc
from tqdm import tqdm
from torch.utils.data import DataLoader
import json
import pandas as pd
from src.utils.seed import seed_everything
from src.config import parse_args_llama
from src.model import load_model, llama_model_path
from src.dataset import load_dataset
from src.utils.evaluate import eval_funcs
from src.utils.collate import collate_fn


from src.utils.ckpt import _reload_best_model


def main(args):

    # Step 1: Set up wandb
    seed = args.seed
    wandb.init(project=f"{args.project}",
               name=f"{args.dataset}_{args.model_name}_seed{seed}",
               config=args)

    seed_everything(seed=seed)
    print(args)

    dataset = load_dataset[args.dataset]()
    idx_split = dataset.get_idx_split()

    # Step 2: Build Node Classification Dataset
    test_dataset = [dataset[i] for i in idx_split['test']]
    test_loader = DataLoader(test_dataset, batch_size=args.eval_batch_size, drop_last=False, pin_memory=True, shuffle=False, collate_fn=collate_fn)

    # Step 3: Build Model
    args.llm_model_path = llama_model_path[args.llm_model_name]
    model = load_model[args.model_name](graph=dataset.graph, graph_type=dataset.graph_type, args=args)

    # Reload best trained checkpoint automatically
    out_dir = f'{args.output_dir}/{args.dataset}'
    ckpt_file = getattr(args, 'ckpt_path', '')
    if not ckpt_file or not os.path.exists(ckpt_file):
        ckpt_file = f'{out_dir}/model_name_{args.model_name}_llm_model_name_{args.llm_model_name}_llm_frozen_{args.llm_frozen}_max_txt_len_{args.max_txt_len}_max_new_tokens_{args.max_new_tokens}_gnn_model_name_{args.gnn_model_name}_patience_{args.patience}_num_epochs_{args.num_epochs}_seed{seed}_checkpoint_best.pth'
    
    if not os.path.exists(ckpt_file):
        import glob
        candidates = glob.glob(f'{out_dir}/*{args.model_name}*{args.llm_model_name}*checkpoint_best.pth')
        if not candidates:
            candidates = glob.glob(f'{out_dir}/*checkpoint_best.pth')
        if candidates:
            ckpt_file = max(candidates, key=os.path.getmtime)

    if os.path.exists(ckpt_file):
        print(f"\n🔄 --- Reloading Best Trained Checkpoint: {ckpt_file} ---")
        from src.utils.ckpt import _reload_model
        model = _reload_model(model, ckpt_file)
    else:
        print(f"⚠️ Warning: Checkpoint file not found. Running inference with current model weights.")

    # Step 4. Evaluating
    os.makedirs(f'{args.output_dir}/{args.dataset}', exist_ok=True)
    path = f'{args.output_dir}/{args.dataset}/model_name_{args.model_name}_llm_model_name_{args.llm_model_name}_llm_frozen_{args.llm_frozen}_max_txt_len_{args.max_txt_len}_max_new_tokens_{args.max_new_tokens}_gnn_model_name_{args.gnn_model_name}_patience_{args.patience}_num_epochs_{args.num_epochs}_seed{seed}.csv'
    print(f'Saving predictions to: {path}')

    model.eval()
    progress_bar_test = tqdm(range(len(test_loader)))
    sample_outputs_printed = False

    with open(path, "w") as f:
        for step, batch in enumerate(test_loader):
            with torch.no_grad():
                output = model.inference(batch)
                df = pd.DataFrame(output)
                for _, row in df.iterrows():
                    f.write(json.dumps(dict(row)) + "\n")

                if not sample_outputs_printed and len(df) > 0:
                    print(f"\n🧪 ==================== IN THỬ MẪU DỰ ĐOÁN TỪ BEST CHECKPOINT (TEST SET) ====================")
                    num_to_print = min(5, len(df))
                    for idx_i in range(num_to_print):
                        print(f"[{idx_i + 1}/{num_to_print}] Mẫu Test Index #{df['id'].iloc[idx_i]}:")
                        print(f"  🎯 Target: {df['label'].iloc[idx_i]}")
                        print(f"  🤖 Pred  : {df['pred'].iloc[idx_i]}")
                        print("-" * 75)
                    print("==============================================================================================\n")
                    sample_outputs_printed = True

            progress_bar_test.update(1)

    # Step 5. Post-processing & Evaluating
    bleu_score = eval_funcs[args.dataset](path)
    wandb.log({'Test Multi-Ref BLEU-4': bleu_score})


if __name__ == "__main__":

    args = parse_args_llama()

    main(args)
    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()
    gc.collect()
