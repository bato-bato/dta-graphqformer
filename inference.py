import os
import gc
import json
import torch
import wandb
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader

from src.utils.seed import seed_everything
from src.config import parse_args_llama
from src.model import load_model, llama_model_path
from src.dataset import load_dataset
from src.utils.evaluate import eval_funcs
from src.utils.collate import collate_fn
from src.utils.ckpt import _reload_best_model, get_prediction_path


def _cleanup_cuda():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, 'reset_peak_memory_stats'):
            torch.cuda.reset_peak_memory_stats()


def _build_dataset(args):
    if args.dataset == 'web_nlg':
        return load_dataset[args.dataset](use_entity_hint=not getattr(args, 'no_entity_hint', False))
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
    # Step 1: Set up wandb & seeds
    seed = args.seed
    wandb.init(
        project=f"{args.project}",
        name=f"eval_{args.dataset}_{args.model_name}_seed{seed}",
        config=vars(args),
        mode=getattr(args, 'wandb_mode', 'online'),
    )

    seed_everything(seed=seed)
    print(args)

    dataset = _build_dataset(args)
    idx_split = dataset.get_idx_split()

    # Step 2: Build Test DataLoader
    test_dataset = [dataset[i] for i in idx_split['test']]
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
        shuffle=False,
        collate_fn=collate_fn,
    )

    # Step 3: Build Model (pass init_prompt so pt_llm also works seamlessly)
    args.llm_model_path = _resolve_model_path(args)
    model = load_model[args.model_name](
        graph=dataset.graph,
        graph_type=dataset.graph_type,
        init_prompt=getattr(dataset, 'prompt', None),
        args=args,
    )

    # Reload best Stage 2 checkpoint cleanly (never loads Stage 1 weights or wrong backbone)
    if args.model_name != 'inference_llm':
        model = _reload_best_model(model, args)

    # Step 4: Run Inference
    os.makedirs(f'{args.output_dir}/{args.dataset}', exist_ok=True)
    path = get_prediction_path(args)
    print(f'Saving predictions to: {path}')

    model.eval()
    progress_bar_test = tqdm(range(len(test_loader)))
    sample_outputs_printed = False

    with open(path, "w", encoding="utf-8") as f:
        for _, batch in enumerate(test_loader):
            with torch.no_grad():
                output = model.inference(batch)
                df = pd.DataFrame(output)
                for _, row in df.iterrows():
                    f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")

                if not sample_outputs_printed and len(df) > 0:
                    print("\n🧪 ==================== SAMPLE TEST PREDICTIONS ====================")
                    num_to_print = min(5, len(df))
                    for idx_i in range(num_to_print):
                        print(f"[{idx_i + 1}/{num_to_print}] Test ID #{df['id'].iloc[idx_i]}:")
                        print(f"  🎯 Target: {df['label'].iloc[idx_i]}")
                        print(f"  🤖 Pred  : {df['pred'].iloc[idx_i]}")
                        print("-" * 75)
                    print("====================================================================\n")
                    sample_outputs_printed = True

            progress_bar_test.update(1)

    # Step 5: Compute Standardized Evaluation Metrics
    metric_score = eval_funcs[args.dataset](path)
    wandb.log({'Test Metric': metric_score})


if __name__ == "__main__":
    args = parse_args_llama()
    main(args)
    _cleanup_cuda()
    gc.collect()
