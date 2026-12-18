import os
import json
import re
import torch
import pandas as pd
from tqdm import tqdm
from torch_geometric.data.data import Data

from src.utils.lm_modeling import load_model, load_text2embedding

model_name = 'sbert'
path = 'dataset/web_nlg'


def normalize_kg_text(text, split_camel=False):
    """
    Normalizes KG node/edge strings for SBERT encoding.
    When `split_camel=True` (for camelCase WebNLG predicates like `populationDensity`
    or `elevationAboveTheSeaLevel`), splits camelCase into clean natural-language words
    (`"population density"`, `"elevation above the sea level"`) so SBERT produces sharp,
    well-separated relation embeddings.
    """
    s = str(text).strip().replace('_', ' ')
    if split_camel:
        s = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', s)
        s = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', s)
    s = re.sub(r'\s+', ' ', s).strip().lower()
    return s


def _is_sequence(obj):
    return hasattr(obj, '__iter__') and not isinstance(obj, (str, bytes, dict))


def process_triplets(triplets):
    """
    Converts a list of triplet strings (e.g. ['Subject | predicate | Object'])
    or tuples/dicts into textual nodes and edges DataFrames.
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
                str(tri.get('object', tri.get('dst', tri.get('obj', '')))).strip(),
            ]
        else:
            continue

        if len(parts) < 3:
            continue

        src, edge_attr, dst = parts[0], parts[1], parts[2]
        src_clean = normalize_kg_text(src, split_camel=False)
        dst_clean = normalize_kg_text(dst, split_camel=False)
        edge_clean = normalize_kg_text(edge_attr, split_camel=True)

        if src_clean not in nodes:
            nodes[src_clean] = len(nodes)
        if dst_clean not in nodes:
            nodes[dst_clean] = len(nodes)

        edges.append({
            'src': nodes[src_clean],
            'edge_attr': edge_clean,
            'dst': nodes[dst_clean],
        })

    if len(nodes) == 0:
        nodes = {'empty': 0}
        edges = [{'src': 0, 'edge_attr': 'none', 'dst': 0}]

    nodes_df = pd.DataFrame(list(nodes.items()), columns=['node_attr', 'node_id'])
    edges_df = pd.DataFrame(edges)
    return nodes_df, edges_df


def extract_all_targets(item):
    """
    Extracts primary target and deduplicated list of ALL human reference sentences
    across GEM/web_nlg Parquet (`references`, `target`) and legacy schemas (`lex`, `targets`).
    Handles Python lists, tuples, PyTorch tensors, and NumPy/PyArrow arrays safely.
    """
    targets = []

    # 1. 'references' (used in GEM/web_nlg validation/test splits)
    if 'references' in item and item['references'] is not None:
        refs = item['references']
        if _is_sequence(refs):
            for r in refs:
                s = str(r).strip()
                if s:
                    targets.append(s)
        elif isinstance(refs, str) and refs.strip():
            targets.append(refs.strip())

    # 2. 'lex' (used in original web_nlg script schema)
    if 'lex' in item and item['lex'] is not None:
        lex_data = item['lex']
        if isinstance(lex_data, dict) and 'text' in lex_data:
            lex_data = lex_data['text']
        if _is_sequence(lex_data):
            for l in lex_data:
                if isinstance(l, dict) and 'text' in l:
                    s = str(l['text']).strip()
                    if s:
                        targets.append(s)
                else:
                    s = str(l).strip()
                    if s:
                        targets.append(s)

    # 3. 'targets'
    if 'targets' in item and item['targets'] is not None:
        t_data = item['targets']
        if _is_sequence(t_data):
            for t in t_data:
                s = str(t).strip()
                if s:
                    targets.append(s)

    # 4. 'target'
    if 'target' in item and item['target'] is not None:
        t = item['target']
        if _is_sequence(t):
            for x in t:
                s = str(x).strip()
                if s:
                    targets.append(s)
        elif isinstance(t, str) and t.strip():
            targets.append(t.strip())

    # Deduplicate preserving order
    dedup_targets = list(dict.fromkeys([t for t in targets if t]))
    if not dedup_targets:
        dedup_targets = [""]

    primary_target = dedup_targets[0]
    all_targets_str = "|".join(dedup_targets)
    return primary_target, dedup_targets, all_targets_str


def _load_webnlg_splits_remote():
    """
    Loads GEM/web_nlg (English) train/validation/test splits from HuggingFace Parquet.
    Tier 1: huggingface_hub.hf_hub_download + pandas.read_parquet (most reliable on Colab).
    Tier 2: datasets.load_dataset('parquet', data_files=...)
    Tier 3: datasets.load_dataset('GEM/web_nlg', 'en') (legacy datasets<3.0)
    """
    # Tier 1: Direct parquet download via huggingface_hub
    try:
        from huggingface_hub import hf_hub_download
        print("Loading WebNLG dataset via HuggingFace Hub Parquet...")
        raw_dataset = {}
        for hf_key in ("train", "validation", "test"):
            pq_file = hf_hub_download(
                repo_id="GEM/web_nlg",
                repo_type="dataset",
                revision="refs/convert/parquet",
                filename=f"en/{hf_key}/0000.parquet",
            )
            raw_dataset[hf_key] = pd.read_parquet(pq_file).to_dict(orient="records")
        print("Successfully loaded WebNLG Parquet dataset via huggingface_hub!")
        return raw_dataset
    except Exception as e1:
        print(f"Tier-1 hf_hub_download Parquet failed: {e1}. Trying datasets Parquet engine...")

    # Tier 2: datasets Parquet engine
    try:
        import datasets
        raw_dataset = {
            "train": datasets.load_dataset("parquet", data_files="https://huggingface.co/datasets/GEM/web_nlg/resolve/refs%2Fconvert%2Fparquet/en/train/0000.parquet")["train"],
            "validation": datasets.load_dataset("parquet", data_files="https://huggingface.co/datasets/GEM/web_nlg/resolve/refs%2Fconvert%2Fparquet/en/validation/0000.parquet")["train"],
            "test": datasets.load_dataset("parquet", data_files="https://huggingface.co/datasets/GEM/web_nlg/resolve/refs%2Fconvert%2Fparquet/en/test/0000.parquet")["train"],
        }
        print("Successfully loaded WebNLG Parquet dataset via datasets!")
        return raw_dataset
    except Exception as e2:
        print(f"Tier-2 datasets Parquet failed: {e2}. Trying GEM/web_nlg...")

    # Tier 3: Legacy datasets script
    import datasets
    return datasets.load_dataset("GEM/web_nlg", "en")


def step_one():
    os.makedirs(f'{path}/nodes', exist_ok=True)
    os.makedirs(f'{path}/edges', exist_ok=True)
    os.makedirs(path, exist_ok=True)

    all_samples = []
    split_counts = {'train': 0, 'val': 0, 'test': 0}
    local_raw_path = f'{path}/raw_data.json'

    try:
        raw_dataset = _load_webnlg_splits_remote()
        for split_name, hf_key in [('train', 'train'), ('val', 'validation'), ('test', 'test')]:
            split_data = raw_dataset[hf_key]
            count = 0
            for item in split_data:
                triplets = item.get('input', item.get('input_triples', []))
                if _is_sequence(triplets) and not isinstance(triplets, list):
                    triplets = list(triplets)
                primary_target, targets_list, all_targets_str = extract_all_targets(item)
                all_samples.append({
                    'triplets': triplets,
                    'target': primary_target,
                    'targets': targets_list,
                    'all_targets': all_targets_str,
                    'split': split_name,
                })
                count += 1
            split_counts[split_name] = count
    except Exception as e_remote:
        if os.path.exists(local_raw_path):
            print(
                f"⚠️ Remote HuggingFace WebNLG loading failed ({e_remote}). "
                f"Falling back to local '{local_raw_path}'..."
            )
            with open(local_raw_path, 'r', encoding='utf-8') as f:
                local_samples = json.load(f)
            for item in local_samples:
                triplets = item.get('triplets', item.get('input', []))
                if _is_sequence(triplets) and not isinstance(triplets, list):
                    triplets = list(triplets)
                primary_target, targets_list, all_targets_str = extract_all_targets(item)
                sp = item.get('split', 'train')
                if sp not in split_counts:
                    sp = 'test'
                all_samples.append({
                    'triplets': triplets,
                    'target': primary_target,
                    'targets': targets_list,
                    'all_targets': all_targets_str,
                    'split': sp,
                })
                split_counts[sp] += 1
        else:
            raise RuntimeError(
                f"Failed to load WebNLG from HuggingFace ({e_remote}) and local '{local_raw_path}' does not exist."
            ) from e_remote

    avg_test_refs = (
        sum(len(s['targets']) for s in all_samples if s['split'] == 'test')
        / max(1, split_counts['test'])
    )
    print(
        f"Total WebNLG samples: {len(all_samples)} "
        f"(Train: {split_counts['train']}, Val: {split_counts['val']}, Test: {split_counts['test']} | "
        f"Avg Test Refs/Sample: {avg_test_refs:.2f})"
    )

    with open(f'{path}/raw_data.json', 'w', encoding='utf-8') as f:
        json.dump(all_samples, f, ensure_ascii=False)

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
    with open(f'{path}/split/train_indices.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(map(str, train_indices)))
    with open(f'{path}/split/val_indices.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(map(str, val_indices)))
    with open(f'{path}/split/test_indices.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(map(str, test_indices)))

    return len(all_samples)


def step_two(total_samples):
    """
    Encodes all unique node texts, edge texts, and target sentences in batched SBERT passes
    (50-100x faster than per-graph encoding with bit-identical embeddings) and saves
    PyG Data(x, edge_index, edge_attr, y_emb, num_nodes) per sample.
    """
    print("Collecting unique node, edge, and target texts for fast batched SBERT encoding...")
    with open(f'{path}/raw_data.json', 'r', encoding='utf-8') as f:
        raw_samples = json.load(f)

    unique_texts = set()
    cached_tables = []
    for i in tqdm(range(total_samples), desc="Reading CSVs"):
        nodes = pd.read_csv(f'{path}/nodes/{i}.csv')
        edges = pd.read_csv(f'{path}/edges/{i}.csv')
        n_texts = nodes['node_attr'].fillna('').astype(str).tolist()
        e_texts = edges['edge_attr'].fillna('').astype(str).tolist()
        t_text = str(raw_samples[i].get('target', '')).strip()
        unique_texts.update(n_texts)
        unique_texts.update(e_texts)
        if t_text:
            unique_texts.add(t_text)
        cached_tables.append((n_texts, e_texts, edges['src'].tolist(), edges['dst'].tolist(), t_text))

    unique_list = sorted(unique_texts)
    print(f"Encoding {len(unique_list):,} unique texts with SBERT...")
    model, tokenizer, device = load_model[model_name]()
    text2embedding = load_text2embedding[model_name]
    all_embs = text2embedding(model, tokenizer, device, unique_list)  # [U, 1024]
    emb_dim = all_embs.shape[-1] if all_embs.numel() > 0 else 1024
    text_to_emb = {txt: all_embs[idx] for idx, txt in enumerate(unique_list)}
    zero_emb = torch.zeros(emb_dim, dtype=torch.float32)

    os.makedirs(f'{path}/graphs', exist_ok=True)
    x_chunks, e_chunks, y_chunks, ei_chunks = [], [], [], []
    node_ptrs, edge_ptrs = [0], [0]
    node_texts_flat, edge_texts_flat = [], []

    for i, (n_texts, e_texts, src_list, dst_list, t_text) in enumerate(tqdm(cached_tables, desc="Saving PyG graphs")):
        x = torch.stack([text_to_emb[t] for t in n_texts], dim=0).clone() if n_texts else torch.zeros((0, emb_dim))
        e = torch.stack([text_to_emb[t] for t in e_texts], dim=0).clone() if e_texts else torch.zeros((0, emb_dim))
        # IMPORTANT: .clone() detaches from the 175MB `all_embs` underlying storage (4KB vs 175MB per file!)
        y_emb = text_to_emb.get(t_text, zero_emb).unsqueeze(0).clone()
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        data = Data(x=x, edge_index=edge_index, edge_attr=e, y_emb=y_emb, num_nodes=len(n_texts))
        torch.save(data, f'{path}/graphs/{i}.pt')

        x_chunks.append(x.to(dtype=torch.float16))
        e_chunks.append(e.to(dtype=torch.float16))
        y_chunks.append(y_emb.to(dtype=torch.float16))
        ei_chunks.append(edge_index.to(dtype=torch.int32))
        node_texts_flat.extend(n_texts)
        edge_texts_flat.extend(e_texts)
        node_ptrs.append(node_ptrs[-1] + len(n_texts))
        edge_ptrs.append(edge_ptrs[-1] + len(e_texts))

    packed_path = f'{path}/packed_webnlg.pt'
    print(f"Packing flat O(1) cache '{packed_path}' for instant multi-run loading...")
    torch.save({
        'x_all': torch.cat(x_chunks, dim=0) if x_chunks else torch.zeros((0, emb_dim), dtype=torch.float16),
        'e_all': torch.cat(e_chunks, dim=0) if e_chunks else torch.zeros((0, emb_dim), dtype=torch.float16),
        'y_all': torch.cat(y_chunks, dim=0) if y_chunks else torch.zeros((0, emb_dim), dtype=torch.float16),
        'edge_index_all': torch.cat(ei_chunks, dim=1) if ei_chunks else torch.zeros((2, 0), dtype=torch.int32),
        'node_ptrs': torch.tensor(node_ptrs, dtype=torch.long),
        'edge_ptrs': torch.tensor(edge_ptrs, dtype=torch.long),
        'node_texts_flat': node_texts_flat,
        'edge_texts_flat': edge_texts_flat,
    }, packed_path)
    print(f"✅ Saved packed WebNLG cache ({os.path.getsize(packed_path) / (1024 ** 2):.1f} MB)!")


if __name__ == '__main__':
    total = step_one()
    step_two(total)
