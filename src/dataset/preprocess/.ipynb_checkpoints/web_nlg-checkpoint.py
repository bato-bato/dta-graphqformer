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


def step_one():
    os.makedirs(f'{path}/nodes', exist_ok=True)
    os.makedirs(f'{path}/edges', exist_ok=True)
    os.makedirs(path, exist_ok=True)

    print("Loading WebNLG dataset from Hugging Face...")
    try:
        raw_dataset = datasets.load_dataset("GEM/web_nlg", "en")
    except Exception:
        raw_dataset = datasets.load_dataset("web_nlg", "webnlg_challenge_2017")

    train_data = raw_dataset['train']
    val_data = raw_dataset['validation']
    test_data = raw_dataset['test']

    all_samples = []
    # Train
    for item in train_data:
        triplets = item.get('input', item.get('input_triples', []))
        target = item.get('target', item.get('lex', [''])[0])
        if isinstance(target, list) and len(target) > 0:
            target = target[0]
        if isinstance(target, dict) and 'text' in target:
            target = target['text']
        all_samples.append({'triplets': triplets, 'target': str(target), 'split': 'train'})

    num_train = len(all_samples)

    # Val
    for item in val_data:
        triplets = item.get('input', item.get('input_triples', []))
        target = item.get('target', item.get('lex', [''])[0])
        if isinstance(target, list) and len(target) > 0:
            target = target[0]
        if isinstance(target, dict) and 'text' in target:
            target = target['text']
        all_samples.append({'triplets': triplets, 'target': str(target), 'split': 'val'})

    num_val = len(all_samples) - num_train

    # Test
    for item in test_data:
        triplets = item.get('input', item.get('input_triples', []))
        target = item.get('target', item.get('lex', [''])[0])
        if isinstance(target, list) and len(target) > 0:
            target = target[0]
        if isinstance(target, dict) and 'text' in target:
            target = target['text']
        all_samples.append({'triplets': triplets, 'target': str(target), 'split': 'test'})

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
