import os
import json
import torch
import pandas as pd
from torch.utils.data import Dataset

path = 'dataset/web_nlg'


class WebNLGDataset(Dataset):
    def __init__(self):
        super().__init__()
        self.prompt = 'Please generate a natural language sentence describing the given knowledge graph.'
        self.graph = None
        self.graph_type = 'Knowledge Graph'

        with open(f'{path}/raw_data.json', 'r') as f:
            self.dataset = json.load(f)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]

        nodes_path = f'{path}/nodes/{index}.csv'
        edges_path = f'{path}/edges/{index}.csv'
        if os.path.exists(nodes_path) and os.path.exists(edges_path):
            nodes = pd.read_csv(nodes_path)
            edges = pd.read_csv(edges_path)
            desc = nodes.to_csv(index=False) + '\n' + edges.to_csv(index=False, columns=['src', 'edge_attr', 'dst'])
            node_names = ", ".join(nodes['node_attr'].astype(str).unique().tolist())
        else:
            desc = ''
            node_names = ''

        if node_names:
            question = f'Instruction: Please generate a natural language sentence describing the knowledge graph connecting the entities ({node_names}).\nOutput: '
        else:
            question = f'Instruction: {self.prompt}\nOutput: '
        label = sample['target']
        if 'targets' in sample and isinstance(sample['targets'], list):
            all_labels = ("|").join(sample['targets'])
        elif 'all_targets' in sample and isinstance(sample['all_targets'], list):
            all_labels = ("|").join(sample['all_targets'])
        elif isinstance(label, list):
            all_labels = ("|").join(label)
            label = label[0]
        else:
            all_labels = str(label)

        graph_path = f'{path}/graphs/{index}.pt'
        if os.path.exists(graph_path):
            graph = torch.load(graph_path, weights_only=False)
        else:
            graph = None

        return {
            'id': index,
            'question': question,
            'label': label,
            'all_labels': all_labels,
            'graph': graph,
            'desc': desc,
        }

    def get_idx_split(self):
        with open(f'{path}/split/train_indices.txt', 'r') as file:
            train_indices = [int(line.strip()) for line in file]
        with open(f'{path}/split/val_indices.txt', 'r') as file:
            val_indices = [int(line.strip()) for line in file]
        with open(f'{path}/split/test_indices.txt', 'r') as file:
            test_indices = [int(line.strip()) for line in file]

        return {'train': train_indices, 'val': val_indices, 'test': test_indices}


if __name__ == '__main__':
    if os.path.exists(f'{path}/raw_data.json'):
        dataset = WebNLGDataset()
        print(f"WebNLG dataset size: {len(dataset)}")
        sample = dataset[0]
        print(f"Sample 0 Question: {sample['question']}")
        print(f"Sample 0 Target Label: {sample['label']}")
        print(f"Sample 0 Graph: {sample['graph']}")
        split = dataset.get_idx_split()
        print(f"Splits - Train: {len(split['train'])}, Val: {len(split['val'])}, Test: {len(split['test'])}")
