import os
import json
import torch
import pandas as pd
from torch.utils.data import Dataset

path = 'dataset/web_nlg'


def _canonical_graph_signature(triplets):
    """Builds a deterministic canonical key for a graph's triplet set (for false-negative masking in ITC)."""
    if not triplets:
        return ""
    norm = []
    for t in triplets:
        if isinstance(t, str):
            norm.append(" | ".join(p.strip().replace('_', ' ').lower() for p in t.split('|')))
        elif isinstance(t, (list, tuple)):
            norm.append(" | ".join(str(p).strip().replace('_', ' ').lower() for p in t))
        elif isinstance(t, dict):
            s = str(t.get('subject', t.get('src', ''))).strip().replace('_', ' ').lower()
            p = str(t.get('predicate', t.get('edge_attr', ''))).strip().replace('_', ' ').lower()
            o = str(t.get('object', t.get('dst', ''))).strip().replace('_', ' ').lower()
            norm.append(f"{s} | {p} | {o}")
    return " || ".join(sorted(norm))


def _extract_references_from_sample(sample):
    """Safely extracts all human references whether stored as list (`targets`), `|`-delimited string (`all_targets`), or single `target`."""
    if 'targets' in sample and isinstance(sample['targets'], list) and sample['targets']:
        refs = [str(r).strip() for r in sample['targets'] if str(r).strip()]
        if refs:
            return refs

    if 'all_targets' in sample and sample['all_targets']:
        raw_all = sample['all_targets']
        if isinstance(raw_all, list):
            refs = [str(r).strip() for r in raw_all if str(r).strip()]
        else:
            refs = [r.strip() for r in str(raw_all).split('|') if r.strip()]
        if refs:
            return refs

    label = sample.get('target', '')
    if isinstance(label, list):
        refs = [str(r).strip() for r in label if str(r).strip()]
        return refs if refs else [""]
    return [str(label).strip()]


class WebNLGDataset(Dataset):
    def __init__(self, use_entity_hint=True, teacher_cache_path=""):
        super().__init__()
        self.prompt = 'Please generate a natural language sentence describing the given knowledge graph.'
        self.graph = None
        self.graph_type = 'Knowledge Graph'
        self.use_entity_hint = use_entity_hint
        self.teacher_cache = None

        with open(f'{path}/raw_data.json', 'r', encoding='utf-8') as f:
            self.dataset = json.load(f)

        if teacher_cache_path:
            if not os.path.exists(teacher_cache_path):
                raise FileNotFoundError(
                    f"Teacher Top-K cache '{teacher_cache_path}' not found! "
                    f"Run `python extract_teacher_logits.py ...` first."
                )
            from src.utils.kd_loss import FlatTeacherTopKCache
            self.teacher_cache = FlatTeacherTopKCache(teacher_cache_path)
            meta = self.teacher_cache.meta
            print(
                f"🎓 Loaded Privileged Teacher Top-{meta.get('top_k')} Cache: "
                f"{meta.get('teacher_model_name')} ({len(self.teacher_cache):,} samples)"
            )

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
            node_names = ", ".join(nodes['node_attr'].fillna('').astype(str).unique().tolist())
        else:
            desc = ''
            node_names = ''

        if self.use_entity_hint and node_names:
            question = (
                f'Instruction: Please generate a natural language sentence describing the '
                f'knowledge graph connecting the entities ({node_names}).\nOutput: '
            )
        else:
            question = f'Instruction: {self.prompt}\nOutput: '

        refs = _extract_references_from_sample(sample)
        label = refs[0]

        graph_path = f'{path}/graphs/{index}.pt'
        if not os.path.exists(graph_path):
            raise FileNotFoundError(
                f"Preprocessed graph '{graph_path}' not found. "
                f"Please run `python -m src.dataset.preprocess.web_nlg` first."
            )
        graph = torch.load(graph_path, weights_only=False)

        return {
            'id': index,
            'question': question,
            'label': label,
            'all_labels': refs,
            'graph': graph,
            'graph_sig': _canonical_graph_signature(sample.get('triplets', [])),
            'desc': desc,
            'teacher_topk': self.teacher_cache.get(index) if self.teacher_cache is not None else None,
        }

    def get_idx_split(self):
        split_dir = f'{path}/split'
        if not os.path.exists(f'{split_dir}/train_indices.txt'):
            raise FileNotFoundError(
                f"Split indices not found in '{split_dir}'. "
                f"Please run `python -m src.dataset.preprocess.web_nlg` first."
            )
        with open(f'{split_dir}/train_indices.txt', 'r', encoding='utf-8') as file:
            train_indices = [int(line.strip()) for line in file if line.strip()]
        with open(f'{split_dir}/val_indices.txt', 'r', encoding='utf-8') as file:
            val_indices = [int(line.strip()) for line in file if line.strip()]
        with open(f'{split_dir}/test_indices.txt', 'r', encoding='utf-8') as file:
            test_indices = [int(line.strip()) for line in file if line.strip()]

        return {'train': train_indices, 'val': val_indices, 'test': test_indices}


if __name__ == '__main__':
    if os.path.exists(f'{path}/raw_data.json'):
        dataset = WebNLGDataset()
        print(f"WebNLG dataset size: {len(dataset)}")
        sample = dataset[0]
        print(f"Sample 0 Question: {sample['question']}")
        print(f"Sample 0 Target Label: {sample['label']}")
        print(f"Sample 0 All Refs ({len(sample['all_labels'])}): {sample['all_labels']}")
        print(f"Sample 0 Graph: {sample['graph']}")
        split = dataset.get_idx_split()
        print(f"Splits - Train: {len(split['train'])}, Val: {len(split['val'])}, Test: {len(split['test'])}")
