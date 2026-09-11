import os
import json
import torch
import pandas as pd
from tqdm import tqdm
from torch_geometric.data.data import Data
import datasets

from src.dataset.preprocess.generate_split import generate_split
from src.utils.lm_modeling import load_model, load_text2embedding

model_name = 'sbert'
path = 'dataset/web_nlg'


def process_triplets(triplets):
    """
    Converts a list of triplet strings (e.g. ['Subject | predicate | Object'] or ['Subject', 'predicate', 'Object'])
    into nodes and edges DataFrames.
    """
    nodes = {}
    edges = []

    for tri in triplets:
        if isinstance(tri, str):
            parts = [p.strip() for p in tri.split('|')]
        elif isinstance(tri, (list, tuple)):
            parts = [str(p).strip() for p in tri]
        elif isinstance(tri, dict):
            parts = [
                str(tri.get('subject', tri.get('src', tri.get('sub', '')))).strip(),
                str(tri.get('predicate', tri.get('edge_attr', tri.get('property', tri.get('pred', ''))))).strip(),
                str(tri.get('object', tri.get('dst', tri.get('obj', '')))).strip()
            ]
        else:
            continue

        if len(parts) < 3:
            continue

        src, edge_attr, dst = parts[0], parts[1], parts[2]
        src_clean = src.replace('_', ' ').lower()
        dst_clean = dst.replace('_', ' ').lower()
        edge_clean = edge_attr.replace('_', ' ').lower()

        if src_clean not in nodes:
            nodes[src_clean] = len(nodes)
        if dst_clean not in nodes:
            nodes[dst_clean] = len(nodes)

        edges.append({
            'src': nodes[src_clean],
            'edge_attr': edge_clean,
            'dst': nodes[dst_clean]
        })

    if len(nodes) == 0:
        nodes = {'empty': 0}
        edges = [{'src': 0, 'edge_attr': 'none', 'dst': 0}]

    nodes_df = pd.DataFrame(list(nodes.items()), columns=['node_attr', 'node_id'])
    edges_df = pd.DataFrame(edges)
    return nodes_df, edges_df


def extract_all_targets(item):
    targets = []
    # 1. Check 'references' (used in GEM/web_nlg parquet schema)
    if 'references' in item and item['references'] is not None:
        refs = item['references']
        if isinstance(refs, (list, tuple, torch.Tensor)):
            for r in refs:
                if str(r).strip():
                    targets.append(str(r).strip())
        elif isinstance(refs, str) and refs.strip():
            targets.append(refs.strip())

    # 2. Check 'lex' (used in web_nlg script schema)
    if 'lex' in item and item['lex'] is not None:
        lex_data = item['lex']
        if isinstance(lex_data, dict) and 'text' in lex_data:
            lex_data = lex_data['text']
        if isinstance(lex_data, (list, tuple)):
            for l in lex_data:
                if isinstance(l, dict) and 'text' in l:
                    targets.append(str(l['text']).strip())
                elif isinstance(l, str):
                    targets.append(str(l).strip())

    # 3. Check 'targets'
    if 'targets' in item and item['targets'] is not None:
        t_data = item['targets']
        if isinstance(t_data, (list, tuple)):
            for t in t_data:
                if str(t).strip():
                    targets.append(str(t).strip())

    # 4. Check 'target'
    if 'target' in item and item['target'] is not None:
        t = item['target']
        if isinstance(t, (list, tuple)):
            for x in t:
                if str(x).strip():
                    targets.append(str(x).strip())
        elif isinstance(t, str) and t.strip():
            targets.append(t.strip())

    targets = [t for t in targets if t]
    if not targets:
        targets = [""]

    primary_target = targets[0]
    all_targets_str = "|".join(list(dict.fromkeys(targets)))
    return primary_target, all_targets_str


def step_one():
    os.makedirs(f'{path}/nodes', exist_ok=True)
    os.makedirs(f'{path}/edges', exist_ok=True)
    os.makedirs(path, exist_ok=True)

    print("Loading WebNLG dataset via Parquet engine...")
    try:
        raw_dataset = {
            "train": datasets.load_dataset("parquet", data_files="https://huggingface.co/datasets/GEM/web_nlg/resolve/refs%2Fconvert%2Fparquet/en/train/0000.parquet")["train"],
            "validation": datasets.load_dataset("parquet", data_files="https://huggingface.co/datasets/GEM/web_nlg/resolve/refs%2Fconvert%2Fparquet/en/validation/0000.parquet")["train"],
            "test": datasets.load_dataset("parquet", data_files="https://huggingface.co/datasets/GEM/web_nlg/resolve/refs%2Fconvert%2Fparquet/en/test/0000.parquet")["train"],
        }
        print("Successfully loaded WebNLG Parquet dataset!")
    except Exception as e:
        print(f"Loading Parquet dataset failed: {e}. Trying GEM/web_nlg...")
        raw_dataset = datasets.load_dataset("GEM/web_nlg", "en")

    train_data = raw_dataset['train']
    val_data = raw_dataset['validation']
    test_data = raw_dataset['test']

    all_samples = []

    # Train
    for item in train_data:
        triplets = item.get('input', item.get('input_triples', []))
        primary_target, all_targets_str = extract_all_targets(item)
        all_samples.append({'triplets': triplets, 'target': primary_target, 'all_targets': all_targets_str, 'split': 'train'})

    num_train = len(all_samples)

    # Val
    for item in val_data:
        triplets = item.get('input', item.get('input_triples', []))
        primary_target, all_targets_str = extract_all_targets(item)
        all_samples.append({'triplets': triplets, 'target': primary_target, 'all_targets': all_targets_str, 'split': 'val'})

    num_val = len(all_samples) - num_train

    # Test
    for item in test_data:
        triplets = item.get('input', item.get('input_triples', []))
        primary_target, all_targets_str = extract_all_targets(item)
        all_samples.append({'triplets': triplets, 'target': primary_target, 'all_targets': all_targets_str, 'split': 'test'})

    print(f"Total WebNLG samples: {len(all_samples)} (Train: {num_train}, Val: {num_val}, Test: {len(all_samples) - num_train - num_val})")

    # Save raw json
    with open(f'{path}/raw_data.json', 'w') as f:
        json.dump(all_samples, f)

    print("Generating textual node and edge CSV files...")
    train_indices, val_indices, test_indices = [], [], []

    for i, sample in enumerate(tqdm(all_samples)):
        nodes_df, edges_df = process_triplets(sample['triplets'])
        nodes_df.to_csv(f'{path}/nodes/{i}.csv', index=False, columns=['node_id', 'node_attr'])
        edges_df.to_csv(f'{path}/edges/{i}.csv', index=False, columns=['src', 'edge_attr', 'dst'])

        if sample['split'] == 'train':
            train_indices.append(i)
        elif sample['split'] == 'val':
            val_indices.append(i)
        else:
            test_indices.append(i)

    os.makedirs(f'{path}/split', exist_ok=True)
    with open(f'{path}/split/train_indices.txt', 'w') as f:
        f.write('\n'.join(map(str, train_indices)))
    with open(f'{path}/split/val_indices.txt', 'w') as f:
        f.write('\n'.join(map(str, val_indices)))
    with open(f'{path}/split/test_indices.txt', 'w') as f:
        f.write('\n'.join(map(str, test_indices)))

    return len(all_samples)


def step_two(total_samples):
    print("Encoding graph nodes and edges with SBERT...")
    model, tokenizer, device = load_model[model_name]()
    text2embedding = load_text2embedding[model_name]

    os.makedirs(f'{path}/graphs', exist_ok=True)
    for i in tqdm(range(total_samples)):
        nodes = pd.read_csv(f'{path}/nodes/{i}.csv')
        edges = pd.read_csv(f'{path}/edges/{i}.csv')
        x = text2embedding(model, tokenizer, device, nodes.node_attr.astype(str).tolist())
        e = text2embedding(model, tokenizer, device, edges.edge_attr.astype(str).tolist())
        edge_index = torch.LongTensor([edges.src, edges.dst])
        data = Data(x=x, edge_index=edge_index, edge_attr=e, num_nodes=len(nodes))
        torch.save(data, f'{path}/graphs/{i}.pt')


if __name__ == '__main__':
    total = step_one()
    step_two(total)
