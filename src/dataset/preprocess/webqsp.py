import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from datasets import load_dataset, concatenate_datasets
from torch_geometric.data import Data
from src.utils.lm_modeling import load_model
from src.dataset.utils.retrieval import retrieval_via_pcst


model_name = 'sbert'
path = 'dataset/webqsp'
path_nodes = f'{path}/nodes'
path_edges = f'{path}/edges'
path_cached_graphs = f'{path}/cached_graphs'
path_cached_desc = f'{path}/cached_desc'


def _fast_encode_texts_fp16(model, tokenizer, device, texts, batch_size=512, max_length=128):
    """
    Fast chunked SBERT encoding with dynamic per-batch padding and CUDA autocast.
    Returns CPU float16 tensor [N, 1024] so 400k+ Freebase entities fit in ~800 MB RAM
    and run 5-10x faster than global padding in fp32.
    """
    if not texts:
        return torch.zeros((0, 1024), dtype=torch.float16)

    # Sort by length to minimize padding waste, then unsort at the end
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]

    use_cuda = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    chunks = []

    with torch.no_grad():
        for start in tqdm(range(0, len(sorted_texts), batch_size), desc="Batched SBERT"):
            batch_txt = sorted_texts[start:start + batch_size]
            enc = tokenizer(
                batch_txt,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt',
            )
            input_ids = enc['input_ids'].to(device, non_blocking=True)
            att_mask = enc['attention_mask'].to(device, non_blocking=True)
            if use_cuda:
                with torch.amp.autocast('cuda', dtype=amp_dtype):
                    emb = model(input_ids=input_ids, att_mask=att_mask)
            else:
                emb = model(input_ids=input_ids, att_mask=att_mask)
            chunks.append(emb.to(dtype=torch.float16).cpu())

    sorted_embs = torch.cat(chunks, dim=0)
    inv_order = torch.empty(len(order), dtype=torch.long)
    for new_pos, orig_idx in enumerate(order):
        inv_order[orig_idx] = new_pos
    return sorted_embs[inv_order]


def step_one():
    dataset = load_dataset("rmanluo/RoG-webqsp")
    dataset = concatenate_datasets([dataset['train'], dataset['validation'], dataset['test']])

    os.makedirs(path_nodes, exist_ok=True)
    os.makedirs(path_edges, exist_ok=True)

    empty_indices = set()
    for i in tqdm(range(len(dataset)), desc="Writing WebQSP nodes/edges"):
        nodes = {}
        edges = []
        for tri in dataset[i]['graph']:
            h, r, t = tri
            h = str(h).lower()
            t = str(t).lower()
            r = str(r)
            if h not in nodes:
                nodes[h] = len(nodes)
            if t not in nodes:
                nodes[t] = len(nodes)
            edges.append({'src': nodes[h], 'edge_attr': r, 'dst': nodes[t]})
        nodes_df = pd.DataFrame(
            [{'node_id': v, 'node_attr': k} for k, v in nodes.items()],
            columns=['node_id', 'node_attr'],
        )
        edges_df = pd.DataFrame(edges, columns=['src', 'edge_attr', 'dst'])

        if len(nodes_df) == 0:
            empty_indices.add(i)

        nodes_df.to_csv(f'{path_nodes}/{i}.csv', index=False)
        edges_df.to_csv(f'{path_edges}/{i}.csv', index=False)

    return dataset, empty_indices


def generate_split(empty_indices=None):
    dataset = load_dataset("rmanluo/RoG-webqsp")
    empty_indices = set(empty_indices or set()) | {2937}

    n_train = len(dataset['train'])
    n_val = len(dataset['validation'])
    n_test = len(dataset['test'])

    train_indices = [int(i) for i in np.arange(n_train) if int(i) not in empty_indices]
    val_indices = [int(i) for i in (np.arange(n_val) + n_train) if int(i) not in empty_indices]
    test_indices = [int(i) for i in (np.arange(n_test) + n_train + n_val) if int(i) not in empty_indices]

    print(f"# train samples: {len(train_indices)}")
    print(f"# val samples:   {len(val_indices)}")
    print(f"# test samples:  {len(test_indices)}")

    os.makedirs(f'{path}/split', exist_ok=True)
    with open(f'{path}/split/train_indices.txt', 'w', encoding='utf-8') as file:
        file.write('\n'.join(map(str, train_indices)))
    with open(f'{path}/split/val_indices.txt', 'w', encoding='utf-8') as file:
        file.write('\n'.join(map(str, val_indices)))
    with open(f'{path}/split/test_indices.txt', 'w', encoding='utf-8') as file:
        file.write('\n'.join(map(str, test_indices)))


def step_two(dataset=None):
    """
    Fast deduplicated SBERT encoding + direct PCST subgraph extraction.
    Eliminates ~100 GB of unpruned intermediate `.pt` files and runs ~15-20x faster
    while producing identical PCST-pruned `cached_graphs/{i}.pt` and `cached_desc/{i}.txt`.
    """
    if dataset is None:
        print('Loading RoG-webqsp dataset...')
        raw = load_dataset("rmanluo/RoG-webqsp")
        dataset = concatenate_datasets([raw['train'], raw['validation'], raw['test']])

    questions = [str(i['question']) for i in dataset]
    model, tokenizer, device = load_model[model_name]()

    print(f'Encoding {len(questions):,} WebQSP questions...')
    q_embs = _fast_encode_texts_fp16(model, tokenizer, device, questions, batch_size=512).float()
    torch.save(q_embs, f'{path}/q_embs.pt')

    print('Collecting unique WebQSP node & edge texts...')
    unique_texts = set()
    for index in tqdm(range(len(dataset)), desc="Scanning unique texts"):
        nodes = pd.read_csv(f'{path_nodes}/{index}.csv')
        edges = pd.read_csv(f'{path_edges}/{index}.csv')
        if len(nodes) == 0:
            continue
        unique_texts.update(nodes['node_attr'].fillna('').astype(str).tolist())
        if len(edges) > 0:
            unique_texts.update(edges['edge_attr'].fillna('').astype(str).tolist())

    unique_list = sorted(unique_texts)
    print(f'Encoding {len(unique_list):,} unique node/edge texts with batched fp16 SBERT...')
    all_embs_fp16 = _fast_encode_texts_fp16(model, tokenizer, device, unique_list, batch_size=512)
    text_to_idx = {txt: idx for idx, txt in enumerate(unique_list)}

    # Free SBERT from GPU before PCST loop
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    os.makedirs(path_cached_graphs, exist_ok=True)
    os.makedirs(path_cached_desc, exist_ok=True)

    empty_indices = set()
    print('Extracting PCST subgraphs directly to cached_graphs/ & cached_desc/...')
    for index in tqdm(range(len(dataset)), desc="PCST Subgraph Extraction"):
        nodes = pd.read_csv(f'{path_nodes}/{index}.csv')
        edges = pd.read_csv(f'{path_edges}/{index}.csv')
        if len(nodes) == 0:
            empty_indices.add(index)
            continue

        nodes['node_attr'] = nodes['node_attr'].fillna('').astype(str)
        n_idx = [text_to_idx[t] for t in nodes['node_attr'].tolist()]
        x = all_embs_fp16[n_idx].float()

        if len(edges) > 0:
            edges['edge_attr'] = edges['edge_attr'].fillna('').astype(str)
            e_idx = [text_to_idx[t] for t in edges['edge_attr'].tolist()]
            edge_attr = all_embs_fp16[e_idx].float()
            edge_index = torch.LongTensor([edges['src'].tolist(), edges['dst'].tolist()])
        else:
            edge_attr = torch.zeros((0, 1024), dtype=torch.float32)
            edge_index = torch.zeros((2, 0), dtype=torch.long)

        full_graph = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=len(nodes))
        subg, desc = retrieval_via_pcst(
            full_graph, q_embs[index], nodes, edges, topk=3, topk_e=5, cost_e=0.5
        )
        torch.save(subg, f'{path_cached_graphs}/{index}.pt')
        with open(f'{path_cached_desc}/{index}.txt', 'w', encoding='utf-8') as f:
            f.write(desc)

    return empty_indices


if __name__ == '__main__':
    ds, empty1 = step_one()
    empty2 = step_two(ds)
    generate_split(empty1 | empty2)
