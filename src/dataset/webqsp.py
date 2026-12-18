import csv
import io
import os
import torch
import pandas as pd
from torch.utils.data import Dataset
import datasets
from tqdm import tqdm
from src.dataset.utils.retrieval import retrieval_via_pcst


def _parse_desc_node_edge_texts(desc):
    """Parses node_attr and human-readable edge_attr lists aligned 1-to-1 with PCST `subg`."""
    node_texts, edge_texts = [], []
    if not desc:
        return node_texts, edge_texts
    parts = desc.replace("\r\n", "\n").split("\n\n", 1)
    if parts:
        reader = csv.reader(io.StringIO(parts[0]))
        header = next(reader, None)
        attr_idx = header.index("node_attr") if (header and "node_attr" in header) else 1
        for row in reader:
            if len(row) > attr_idx:
                node_texts.append(row[attr_idx].strip())
    if len(parts) > 1:
        reader = csv.reader(io.StringIO(parts[1]))
        header = next(reader, None)
        attr_idx = header.index("edge_attr") if (header and "edge_attr" in header) else 1
        for row in reader:
            if len(row) > attr_idx:
                rel = row[attr_idx].strip().replace(".", " ").replace("_", " ")
                edge_texts.append(" ".join(rel.split()))
    return node_texts, edge_texts

model_name = 'sbert'
path = 'dataset/webqsp'
path_nodes = f'{path}/nodes'
path_edges = f'{path}/edges'
path_graphs = f'{path}/graphs'

cached_graph = f'{path}/cached_graphs'
cached_desc = f'{path}/cached_desc'


class WebQSPDataset(Dataset):
    def __init__(self):
        super().__init__()
        self.prompt = 'Please answer the given question.'
        self.graph = None
        self.graph_type = 'Knowledge Graph'
        dataset = datasets.load_dataset("rmanluo/RoG-webqsp")
        self.dataset = datasets.concatenate_datasets([dataset['train'], dataset['validation'], dataset['test']])
        self.q_embs = torch.load(f'{path}/q_embs.pt', weights_only=False)

    def __len__(self):
        """Return the len of the dataset."""
        return len(self.dataset)

    def __getitem__(self, index):
        data = self.dataset[index]
        question = f'Question: {data["question"]}\nAnswer: '
        graph = torch.load(f'{cached_graph}/{index}.pt', weights_only=False)
        with open(f'{cached_desc}/{index}.txt', 'r', encoding='utf-8') as f:
            desc = f.read()
        node_texts, edge_texts = _parse_desc_node_edge_texts(desc)
        label = ('|').join(data['answer']).lower()

        return {
            'id': index,
            'question': question,
            'label': label,
            'graph': graph,
            'desc': desc,
            'node_texts': node_texts,
            'edge_texts': edge_texts,
        }

    def get_idx_split(self):

        # Load the saved indices
        with open(f'{path}/split/train_indices.txt', 'r', encoding='utf-8') as file:
            train_indices = [int(line.strip()) for line in file if line.strip()]
        with open(f'{path}/split/val_indices.txt', 'r', encoding='utf-8') as file:
            val_indices = [int(line.strip()) for line in file if line.strip()]
        with open(f'{path}/split/test_indices.txt', 'r', encoding='utf-8') as file:
            test_indices = [int(line.strip()) for line in file if line.strip()]

        return {'train': train_indices, 'val': val_indices, 'test': test_indices}


def preprocess():
    os.makedirs(cached_desc, exist_ok=True)
    os.makedirs(cached_graph, exist_ok=True)
    dataset = datasets.load_dataset("rmanluo/RoG-webqsp")
    dataset = datasets.concatenate_datasets([dataset['train'], dataset['validation'], dataset['test']])

    q_embs = torch.load(f'{path}/q_embs.pt', weights_only=False)
    for index in tqdm(range(len(dataset))):
        if os.path.exists(f'{cached_graph}/{index}.pt'):
            continue

        nodes = pd.read_csv(f'{path_nodes}/{index}.csv')
        edges = pd.read_csv(f'{path_edges}/{index}.csv')
        if len(nodes) == 0:
            print(f'Empty graph at index {index}')
            continue
        graph = torch.load(f'{path_graphs}/{index}.pt', weights_only=False)
        q_emb = q_embs[index]
        subg, desc = retrieval_via_pcst(graph, q_emb, nodes, edges, topk=3, topk_e=5, cost_e=0.5)
        torch.save(subg, f'{cached_graph}/{index}.pt')
        with open(f'{cached_desc}/{index}.txt', 'w', encoding='utf-8') as f:
            f.write(desc)


if __name__ == '__main__':

    preprocess()

    dataset = WebQSPDataset()

    data = dataset[1]
    for k, v in data.items():
        print(f'{k}: {v}')

    split_ids = dataset.get_idx_split()
    for k, v in split_ids.items():
        print(f'# {k}: {len(v)}')
