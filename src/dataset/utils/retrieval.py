import torch
import numpy as np
from torch_geometric.data.data import Data

try:
    from pcst_fast import pcst_fast
except ImportError:
    pcst_fast = None


def _fallback_greedy_subgraph(edges_arr, prizes_arr, costs_arr, num_orig_nodes, max_edges=40):
    """
    Deterministic prize-aware fallback used ONLY if the optional C++ `pcst_fast`
    extension is unavailable (e.g., on Python versions without a prebuilt wheel).
    Selects top-prize nodes/edges and keeps incident endpoints connected.
    """
    if len(prizes_arr) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    node_scores = prizes_arr[:num_orig_nodes]
    pos_nodes = np.where(node_scores > 0)[0]
    if len(pos_nodes) == 0:
        pos_nodes = np.array([int(np.argmax(node_scores))], dtype=np.int64)

    # Also include virtual edge nodes with positive prize (edges with prize_e > cost_e)
    pos_virtual = np.where(prizes_arr[num_orig_nodes:] > 0)[0] + num_orig_nodes
    selected_vertices = set(pos_nodes.tolist()) | set(pos_virtual.tolist())
    selected_edges = []

    if len(edges_arr) > 0:
        # Score each edge by endpoint prizes minus cost
        e_scores = []
        for idx, (u, v) in enumerate(edges_arr):
            u, v = int(u), int(v)
            score = float(prizes_arr[u] + prizes_arr[v] - costs_arr[idx])
            if u in selected_vertices or v in selected_vertices:
                score += 1.0
            e_scores.append((score, idx, u, v))
        e_scores.sort(key=lambda x: x[0], reverse=True)
        for score, idx, u, v in e_scores[:max_edges]:
            if score > 0 or len(selected_edges) < 5:
                selected_edges.append(idx)
                selected_vertices.add(u)
                selected_vertices.add(v)

    return (
        np.array(sorted(selected_vertices), dtype=np.int64),
        np.array(selected_edges, dtype=np.int64),
    )


def retrieval_via_pcst(graph, q_emb, textual_nodes, textual_edges, topk=3, topk_e=3, cost_e=0.5):
    c = 0.01
    if len(textual_nodes) == 0 or len(textual_edges) == 0 or graph.num_nodes == 0 or graph.num_edges == 0:
        desc = (
            textual_nodes.to_csv(index=False)
            + '\n'
            + textual_edges.to_csv(index=False, columns=['src', 'edge_attr', 'dst'])
        )
        out_graph = Data(
            x=graph.x.clone(),
            edge_index=graph.edge_index.clone(),
            edge_attr=graph.edge_attr.clone(),
            num_nodes=graph.num_nodes,
        )
        return out_graph, desc

    root = -1  # unrooted
    num_clusters = 1
    pruning = 'gw'
    verbosity_level = 0

    q_vec = q_emb.float().view(1, -1)
    x_float = graph.x.float()
    e_float = graph.edge_attr.float()

    if topk > 0:
        n_prizes = torch.nn.functional.cosine_similarity(q_vec, x_float, dim=-1)
        topk_n = min(topk, graph.num_nodes)
        _, topk_n_indices = torch.topk(n_prizes, topk_n, largest=True)

        n_prizes = torch.zeros_like(n_prizes)
        n_prizes[topk_n_indices] = torch.arange(topk_n, 0, -1, dtype=torch.float32)
    else:
        n_prizes = torch.zeros(graph.num_nodes, dtype=torch.float32)

    if topk_e > 0:
        e_prizes = torch.nn.functional.cosine_similarity(q_vec, e_float, dim=-1)
        unique_e = e_prizes.unique()
        topk_e_eff = min(topk_e, unique_e.size(0))

        topk_e_values, _ = torch.topk(unique_e, topk_e_eff, largest=True)
        e_prizes[e_prizes < topk_e_values[-1]] = 0.0
        last_topk_e_value = float(topk_e_eff)
        for k in range(topk_e_eff):
            indices = e_prizes == topk_e_values[k]
            count_k = max(1, int(indices.sum().item()))
            value = min((topk_e_eff - k) / count_k, last_topk_e_value)
            e_prizes[indices] = value
            last_topk_e_value = value * (1.0 - c)
        # reduce the cost of the edges such that at least one edge is selected
        max_e_prize = float(e_prizes.max().item())
        if max_e_prize > 0:
            cost_e = min(cost_e, max_e_prize * (1.0 - c / 2.0))
    else:
        e_prizes = torch.zeros(graph.num_edges, dtype=torch.float32)

    costs = []
    edges = []
    virtual_n_prizes = []
    virtual_edges = []
    virtual_costs = []
    mapping_n = {}
    mapping_e = {}

    e_prizes_np = e_prizes.cpu().numpy()
    edge_pairs = graph.edge_index.t().cpu().numpy()
    for i, (src, dst) in enumerate(edge_pairs):
        prize_e = float(e_prizes_np[i])
        if prize_e <= cost_e:
            mapping_e[len(edges)] = i
            edges.append((int(src), int(dst)))
            costs.append(max(0.0, float(cost_e - prize_e)))
        else:
            virtual_node_id = graph.num_nodes + len(virtual_n_prizes)
            mapping_n[virtual_node_id] = i
            virtual_edges.append((int(src), virtual_node_id))
            virtual_edges.append((virtual_node_id, int(dst)))
            virtual_costs.append(0.0)
            virtual_costs.append(0.0)
            virtual_n_prizes.append(float(prize_e - cost_e))

    prizes = np.concatenate([
        n_prizes.cpu().numpy().astype(np.float64),
        np.array(virtual_n_prizes, dtype=np.float64),
    ])
    num_edges = len(edges)
    all_costs = np.array(costs + virtual_costs, dtype=np.float64)
    all_edges = (
        np.array(edges + virtual_edges, dtype=np.int64)
        if (edges or virtual_edges)
        else np.zeros((0, 2), dtype=np.int64)
    )

    if pcst_fast is not None and len(all_edges) > 0:
        vertices, sel_edges = pcst_fast(all_edges, prizes, all_costs, root, num_clusters, pruning, verbosity_level)
    else:
        vertices, sel_edges = _fallback_greedy_subgraph(all_edges, prizes, all_costs, graph.num_nodes)

    selected_nodes = vertices[vertices < graph.num_nodes].astype(np.int64)
    selected_edges_list = [mapping_e[int(e)] for e in sel_edges if int(e) < num_edges]
    virtual_vertices = vertices[vertices >= graph.num_nodes]
    if len(virtual_vertices) > 0:
        virtual_edge_ids = [mapping_n[int(v)] for v in virtual_vertices]
        selected_edges_list.extend(virtual_edge_ids)

    selected_edges_arr = np.array(sorted(set(selected_edges_list)), dtype=np.int64)

    if len(selected_edges_arr) > 0:
        edge_index = graph.edge_index[:, selected_edges_arr]
        selected_nodes = np.unique(
            np.concatenate([selected_nodes, edge_index[0].cpu().numpy(), edge_index[1].cpu().numpy()])
        ).astype(np.int64)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        if len(selected_nodes) == 0:
            selected_nodes = np.array([0], dtype=np.int64)
        else:
            selected_nodes = np.unique(selected_nodes).astype(np.int64)

    n = textual_nodes.iloc[selected_nodes]
    e = textual_edges.iloc[selected_edges_arr] if len(selected_edges_arr) > 0 else textual_edges.iloc[0:0]
    desc = n.to_csv(index=False) + '\n' + e.to_csv(index=False, columns=['src', 'edge_attr', 'dst'])

    mapping = {int(node_id): idx for idx, node_id in enumerate(selected_nodes.tolist())}

    x = graph.x[selected_nodes].float().clone()
    if len(selected_edges_arr) > 0:
        edge_attr = graph.edge_attr[selected_edges_arr].float().clone()
        src = [mapping[int(i)] for i in edge_index[0].tolist()]
        dst = [mapping[int(i)] for i in edge_index[1].tolist()]
        new_edge_index = torch.LongTensor([src, dst])
    else:
        edge_attr = torch.zeros((0, graph.edge_attr.shape[-1]), dtype=torch.float32)
        new_edge_index = torch.zeros((2, 0), dtype=torch.long)

    data = Data(x=x, edge_index=new_edge_index, edge_attr=edge_attr, num_nodes=len(selected_nodes))
    return data, desc
