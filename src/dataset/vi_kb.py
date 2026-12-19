"""
Vietnamese Knowledge Graph Builder, Hybrid Subgraph Retriever, and QA Dataset
for DTA-GraphQFormer v3 built directly on `kb_full_export_2026-08-23.json`.

Design goals:
- Pure-Python KG parser & ground-truth QA generator (zero third-party deps to import/test).
- Hybrid Vietnamese retriever: diacritic-normalized lexical boost + dense multilingual-e5-large
  cosine similarity (1024-d, matching DTA-GraphQFormer's default `gnn_in_dim=1024`).
- Full PyG Data + `node_texts` + `edge_texts` + Vietnamese textual `desc` for both
  DTA-GraphQFormer v3 training (`train.py --dataset vi_kb_qa`) and live Gradio demo (`demo_vi_kgqa.py`).
"""

import json
import os
import random
import re
import unicodedata


DEFAULT_KB_PATH = "kb_full_export_2026-08-23.json"
DEFAULT_DATA_DIR = "dataset/vi_kb_qa"
DEFAULT_EMBED_MODEL = "intfloat/multilingual-e5-large"
FALLBACK_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"


def strip_vi_accents(text):
    """Normalizes Vietnamese text for accent-insensitive lexical matching ('ba dinh' <-> 'Ba Đình')."""
    s = str(text or "").lower().replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def parse_vi_graph_triplets(description_graph_vi):
    """Extracts directed Vietnamese triplets `(head, rel, tail)` from `H [rel] T.` sentences."""
    if not description_graph_vi:
        return []
    triplets = []
    seen = set()
    for sent in re.split(r"(?<=[.!?])\s+|\n+", str(description_graph_vi).strip()):
        sent = sent.strip()
        if not sent or "[" not in sent or "]" not in sent:
            continue
        m = re.match(r"^(.+?)\s*\[([^\]]+)\]\s*(.+?)[.!?]?$", sent)
        if not m:
            continue
        h = re.sub(r"\s+", " ", m.group(1)).strip(" ,;:-")
        r = re.sub(r"\s+", " ", m.group(2)).strip(" ,;:-")
        t = re.sub(r"\s+", " ", m.group(3)).strip(" ,;:-.")
        if h and r and t:
            key = (h.lower(), r.lower(), t.lower())
            if key not in seen:
                seen.add(key)
                triplets.append((h, r, t))
    return triplets


def _first_sentences(text, max_sents=3, max_chars=480):
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return ""
    sents = re.split(r"(?<=[.!?])\s+", text)
    out = []
    total = 0
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if out and (len(out) >= max_sents or total + len(s) > max_chars):
            break
        out.append(s)
        total += len(s) + 1
    res = " ".join(out)
    if len(res) > max_chars:
        res = res[: max_chars - 3].rsplit(" ", 1)[0] + "..."
    return res


def load_vietnamese_kb_graph(kb_path=DEFAULT_KB_PATH):
    """
    Loads the Vietnamese Knowledge Tree export and converts it into a rich directed KG:
    - 233 Vietnamese nodes (`name_vi`, `description_vi`, hierarchy, documents)
    - Hierarchy edges (`thuộc khu vực` / `gồm địa điểm`)
    - Parsed `[quan hệ]` semantic triplets from `description_graph_vi`
    """
    if not os.path.exists(kb_path):
        raise FileNotFoundError(f"Vietnamese KB export not found at '{kb_path}'.")
    with open(kb_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    nodes_raw = raw.get("nodes_flat", [])
    nodes_by_id = {}
    for n in nodes_raw:
        nid = str(n.get("id", "")).strip()
        if not nid:
            continue
        name_vi = (n.get("name_vi") or n.get("name") or "").strip()
        name_en = (n.get("name") or name_vi).strip()
        desc_vi = (n.get("description_vi") or n.get("description") or "").strip()
        dg_vi = (n.get("description_graph_vi") or "").strip()
        trips = parse_vi_graph_triplets(dg_vi)
        docs = n.get("documents") or []
        nodes_by_id[nid] = {
            "id": nid,
            "kb_id": str(n.get("kb_id") or ""),
            "name_vi": name_vi,
            "name_en": name_en,
            "name_norm": strip_vi_accents(f"{name_vi} {name_en}"),
            "parent_id": str(n["parent_id"]).strip() if n.get("parent_id") else None,
            "children_ids": [str(c).strip() for c in (n.get("children_ids") or []) if c],
            "description_vi": desc_vi,
            "short_desc_vi": _first_sentences(desc_vi, max_sents=3, max_chars=460),
            "triplets": trips,
            "documents": docs,
        }

    # Resolve parent/child names and build unified directed triplet list
    all_triplets = []
    for nid, node in nodes_by_id.items():
        pid = node["parent_id"]
        parent_name = nodes_by_id[pid]["name_vi"] if (pid and pid in nodes_by_id) else ""
        node["parent_name_vi"] = parent_name
        child_names = [nodes_by_id[cid]["name_vi"] for cid in node["children_ids"] if cid in nodes_by_id]
        node["children_names_vi"] = child_names

        if parent_name:
            all_triplets.append((node["name_vi"], "thuộc khu vực", parent_name, nid))
            all_triplets.append((parent_name, "gồm địa điểm", node["name_vi"], pid))
        for h, r, t in node["triplets"]:
            all_triplets.append((h, r, t, nid))

    return {
        "nodes_by_id": nodes_by_id,
        "node_ids": list(nodes_by_id.keys()),
        "all_triplets": all_triplets,
    }


def _csv_esc(val):
    s = str(val)
    if any(ch in s for ch in (",", '"', "\n", "\r")):
        return '"' + s.replace('"', '""') + '"'
    return s


def build_subgraph_spec(kb_data, seed_node_ids, max_nodes=18, max_edges=22):
    """
    Constructs a compact, well-connected Vietnamese KG subgraph around `seed_node_ids`.
    Returns `(node_texts, edge_texts, src_list, dst_list, desc_text, rich_context_vi)`.
    """
    nodes_by_id = kb_data["nodes_by_id"]
    node_to_idx = {}
    node_texts = []
    edges = []  # (src, rel, dst)
    edge_seen = set()

    def _add_node(label):
        lbl = re.sub(r"\s+", " ", str(label or "")).strip()
        if not lbl:
            return None
        key = lbl.lower()
        if key in node_to_idx:
            return node_to_idx[key]
        if len(node_texts) >= max_nodes:
            return None
        idx = len(node_texts)
        node_to_idx[key] = idx
        node_texts.append(lbl)
        return idx

    def _add_edge(h, r, t):
        if len(edges) >= max_edges:
            return
        hi = _add_node(h)
        ti = _add_node(t)
        if hi is None or ti is None:
            return
        r_clean = re.sub(r"\s+", " ", str(r or "")).strip()
        ek = (hi, r_clean.lower(), ti)
        if r_clean and ek not in edge_seen:
            edge_seen.add(ek)
            edges.append((hi, r_clean, ti))

    context_blocks = []
    valid_seeds = [nid for nid in seed_node_ids if nid in nodes_by_id]
    for rank, nid in enumerate(valid_seeds):
        node = nodes_by_id[nid]
        _add_node(node["name_vi"])
        if node["parent_name_vi"]:
            _add_edge(node["name_vi"], "thuộc khu vực", node["parent_name_vi"])
        for h, r, t in node["triplets"][: (10 if rank == 0 else 5)]:
            _add_edge(h, r, t)
        for cname in node["children_names_vi"][: (6 if rank == 0 else 3)]:
            _add_edge(node["name_vi"], "gồm địa điểm", cname)

        if node["short_desc_vi"] and rank < 3:
            loc_tag = f" (thuộc {node['parent_name_vi']})" if node["parent_name_vi"] else ""
            context_blocks.append(f"- {node['name_vi']}{loc_tag}: {node['short_desc_vi']}")

    if not node_texts:
        node_texts = ["Hà Nội"]
    if not edges:
        edges = [(0, "là", 0)]

    src_list = [e[0] for e in edges]
    edge_texts = [e[1] for e in edges]
    dst_list = [e[2] for e in edges]

    n_lines = ["node_id,node_attr"] + [f"{i},{_csv_esc(nt)}" for i, nt in enumerate(node_texts)]
    e_lines = ["src,edge_attr,dst"] + [f"{s},{_csv_esc(et)},{d}" for s, et, d in zip(src_list, edge_texts, dst_list)]
    kg_csv = "\n".join(n_lines) + "\n\n" + "\n".join(e_lines)

    readable_trips = "\n".join(
        f"({node_texts[s]}) --[{et}]--> ({node_texts[d]})"
        for s, et, d in zip(src_list, edge_texts, dst_list)
        if not (s == d and et == "là")
    )
    rich_context = (
        f"Tri thức đồ thị liên quan:\n{readable_trips}\n\n"
        f"Mô tả chi tiết:\n" + "\n".join(context_blocks)
    ).strip()

    return node_texts, edge_texts, src_list, dst_list, kg_csv, rich_context


def _question_for_triplet(subj, rel):
    rl = rel.lower()
    if any(k in rl for k in ("nằm tại", "tọa lạc", "ở tại", "nằm ở", "vị trí")):
        return f"{subj} nằm ở đâu?"
    if any(k in rl for k in ("xây dựng", "khởi công", "thành lập", "hoàn thành", "khánh thành")):
        return f"{subj} được xây dựng hoặc hình thành như thế nào?"
    if any(k in rl for k in ("diễn ra", "sự kiện", "gắn liền", "chứng kiến", "lịch sử")):
        return f"{subj} gắn liền với sự kiện lịch sử nào?"
    if any(k in rl for k in ("tượng trưng", "biểu tượng", "ý nghĩa", "đại diện")):
        return f"{subj} mang ý nghĩa biểu tượng gì?"
    if any(k in rl for k in ("đáng ghé", "nổi tiếng", "đặc trưng", "nổi bật", "thu hút")):
        return f"{subj} nổi tiếng và thu hút du khách ở điểm nào?"
    if any(k in rl for k in ("bao quanh", "được viền", "gần", "tiếp giáp")):
        return f"Xung quanh {subj} có những gì?"
    if rl in ("là", "là một"):
        return f"{subj} là địa điểm như thế nào?"
    if rl in ("có", "gồm", "bao gồm", "sở hữu"):
        return f"{subj} có những đặc điểm hoặc hạng mục nổi bật nào?"
    return f"Trong đồ thị tri thức Hà Nội, {subj} {rel} điều gì?"


def generate_vi_kb_qa_pairs(kb_data, seed=42):
    """
    Deterministically builds 100%-grounded Vietnamese KG-QA pairs from `kb_full_export_2026-08-23.json`
    covering overview, hierarchy, triplet-specific facts, multi-triplet synthesis, and nearby recommendations.
    """
    nodes_by_id = kb_data["nodes_by_id"]
    samples = []
    seen_q = set()

    def _add_sample(question, answer, seed_ids, qtype):
        q = re.sub(r"\s+", " ", question).strip()
        a = re.sub(r"\s+", " ", answer).strip()
        if not q or not a or q.lower() in seen_q:
            return
        seen_q.add(q.lower())
        node_texts, edge_texts, src_l, dst_l, kg_csv, rich_ctx = build_subgraph_spec(kb_data, seed_ids)
        samples.append({
            "question_raw": q,
            "answer": a,
            "qtype": qtype,
            "seed_ids": list(seed_ids),
            "node_texts": node_texts,
            "edge_texts": edge_texts,
            "src": src_l,
            "dst": dst_l,
            "desc": rich_ctx,
            "kg_csv": kg_csv,
        })

    for nid, node in nodes_by_id.items():
        name = node["name_vi"]
        pid = node["parent_id"]
        pname = node["parent_name_vi"]
        cnames = node["children_names_vi"]
        short_d = node["short_desc_vi"]

        # 1. Overview QA (233 nodes)
        if short_d:
            loc = f" {name} thuộc khu vực {pname}." if pname else ""
            _add_sample(
                f"Giới thiệu về {name}?",
                f"{short_d}{loc}".strip(),
                [nid] + ([pid] if pid else []),
                "overview",
            )

        # 2. Hierarchy / Location QA
        if pname:
            ans_loc = f"{name} thuộc khu vực {pname}."
            loc_trips = [t for _, r, t in node["triplets"] if any(k in r.lower() for k in ("nằm", "tọa lạc", "quận", "vị trí"))]
            if loc_trips:
                ans_loc += f" Cụ thể, {name} nằm tại {loc_trips[0]}."
            _add_sample(
                f"{name} nằm ở khu vực nào của Hà Nội?",
                ans_loc,
                [nid, pid],
                "hierarchy_parent",
            )

        # 3. Children listing QA
        if len(cnames) >= 2:
            listed = ", ".join(cnames[:10])
            suffix = f" và {len(cnames) - 10} địa điểm khác" if len(cnames) > 10 else ""
            _add_sample(
                f"{name} gồm những địa điểm hoặc khu vực nổi bật nào?",
                f"{name} gồm các địa điểm nổi bật như: {listed}{suffix}.",
                [nid] + node["children_ids"][:4],
                "hierarchy_children",
            )

        # 4. Grouped Triplet-specific QA (from 863 Vietnamese KG triplets!)
        if node["triplets"]:
            by_rel = {}
            for h, r, t in node["triplets"]:
                by_rel.setdefault((h, r), []).append(t)
            for (h, r), tails in by_rel.items():
                q_trip = _question_for_triplet(h, r)
                if len(tails) == 1:
                    a_trip = f"{h} {r} {tails[0]}."
                else:
                    a_trip = f"{h} {r} " + ", ".join(tails[:-1]) + f" và {tails[-1]}."
                _add_sample(q_trip, a_trip, [nid] + ([pid] if pid else []), "triplet_fact")

            # 5. Multi-triplet synthesis QA (KG-to-Text tiếng Việt!)
            if len(node["triplets"]) >= 3:
                facts = [f"{h} {r} {t}" for h, r, t in node["triplets"][:6]]
                synth_ans = ". ".join(facts) + "."
                _add_sample(
                    f"Hãy tóm tắt các thông tin chính từ đồ thị tri thức về {name}.",
                    synth_ans,
                    [nid] + ([pid] if pid else []),
                    "multi_triplet",
                )

        # 6. Sibling / Nearby travel itinerary QA
        if pid and pid in nodes_by_id:
            siblings = [
                nodes_by_id[cid]["name_vi"]
                for cid in nodes_by_id[pid]["children_ids"]
                if cid != nid and cid in nodes_by_id
            ]
            if len(siblings) >= 2:
                sib_str = ", ".join(siblings[:5])
                _add_sample(
                    f"Khi tham quan {name} ở {pname}, tôi có thể kết hợp đi thêm những địa điểm nào gần đó?",
                    f"Trong cùng khu vực {pname} với {name}, bạn có thể kết hợp tham quan: {sib_str}.",
                    [nid, pid],
                    "nearby_sibling",
                )

    rng = random.Random(seed)
    rng.shuffle(samples)
    for idx, s in enumerate(samples):
        s["id"] = idx
    return samples


class VietnameseKGRetriever:
    """
    Hybrid Vietnamese KG Subgraph Retriever:
    - Lexical diacritic-insensitive entity matcher (instant, exact entity recall)
    - Optional dense multilingual-e5-large encoder (semantic paraphrasing & cross-lingual support)
    Runs on CPU (~40ms/query) during Gradio inference so 100% of GPU VRAM stays free for Qwen3-8B!
    """

    def __init__(self, kb_path=DEFAULT_KB_PATH, embed_model_name=DEFAULT_EMBED_MODEL, use_dense=True, device="cpu"):
        self.kb_data = load_vietnamese_kb_graph(kb_path)
        self.node_ids = self.kb_data["node_ids"]
        self.nodes_by_id = self.kb_data["nodes_by_id"]
        self.embed_model_name = embed_model_name
        self.device = device
        self.encoder = None
        self.node_embs = None
        self.emb_dim = 1024
        self._text_emb_cache = {}

        if use_dense:
            self._init_dense_index()

    def _init_dense_index(self):
        import torch
        from sentence_transformers import SentenceTransformer

        encode_dev = "cuda" if torch.cuda.is_available() else self.device
        loaded = None
        for mname in (self.embed_model_name, FALLBACK_EMBED_MODEL):
            try:
                loaded = SentenceTransformer(mname, device=encode_dev)
                self.embed_model_name = mname
                break
            except Exception as e:
                print(f"⚠️ Retriever fallback from {mname}: {e}")
        if loaded is None:
            return

        self.encoder = loaded
        dim_fn = getattr(self.encoder, "get_embedding_dimension", None) or getattr(self.encoder, "get_sentence_embedding_dimension", None)
        self.emb_dim = int((dim_fn() if dim_fn else 1024) or 1024)
        is_e5 = "e5" in self.embed_model_name.lower()
        passages = []
        for nid in self.node_ids:
            n = self.nodes_by_id[nid]
            trips_txt = "; ".join(f"{h} {r} {t}" for h, r, t in n["triplets"][:6])
            body = f"{n['name_vi']} ({n['name_en']}). Khu vực: {n['parent_name_vi']}. {n['short_desc_vi']} {trips_txt}"
            passages.append(f"passage: {body}" if is_e5 else body)

        embs = self.encoder.encode(passages, batch_size=64, normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False)
        self.node_embs = embs.detach().cpu().float()
        if encode_dev != self.device:
            self.encoder.to(self.device)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def encode_texts_for_gnn(self, texts, target_dim=1024):
        import torch

        if not texts:
            return torch.zeros((0, target_dim), dtype=torch.float32)
        if self.encoder is None:
            return torch.zeros((len(texts), target_dim), dtype=torch.float32)

        missing = [t for t in dict.fromkeys(texts) if t not in self._text_emb_cache]
        if missing:
            is_e5 = "e5" in self.embed_model_name.lower()
            inp = [f"passage: {t}" if is_e5 else t for t in missing]
            vecs = self.encoder.encode(inp, batch_size=64, normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False).detach().cpu().float()
            for t, v in zip(missing, vecs):
                if v.shape[-1] < target_dim:
                    pad = torch.zeros(target_dim - v.shape[-1], dtype=torch.float32)
                    v = torch.cat([v, pad], dim=0)
                elif v.shape[-1] > target_dim:
                    v = v[:target_dim]
                self._text_emb_cache[t] = v
        return torch.stack([self._text_emb_cache[t] for t in texts], dim=0)

    def retrieve(self, query, topk=3):
        """Returns top-k `(node_id, score)` plus compact PyG subgraph & readable Vietnamese context."""
        q_norm = strip_vi_accents(query)
        q_tokens = set(q_norm.split())
        lex_scores = {}
        for nid in self.node_ids:
            n = self.nodes_by_id[nid]
            n_vi_norm = strip_vi_accents(n["name_vi"])
            n_en_norm = strip_vi_accents(n["name_en"])
            score = 0.0
            if n_vi_norm and len(n_vi_norm) >= 3 and n_vi_norm in q_norm:
                score += 1.0 + 0.05 * len(n_vi_norm.split())
            elif n_en_norm and len(n_en_norm) >= 3 and n_en_norm in q_norm:
                score += 0.9
            else:
                n_toks = set(n_vi_norm.split())
                if n_toks and q_tokens:
                    overlap = len(n_toks & q_tokens) / max(1, len(n_toks))
                    if overlap >= 0.5:
                        score += 0.5 * overlap
            lex_scores[nid] = score

        dense_scores = {nid: 0.0 for nid in self.node_ids}
        if self.encoder is not None and self.node_embs is not None:
            is_e5 = "e5" in self.embed_model_name.lower()
            q_in = f"query: {query}" if is_e5 else query
            qv = self.encoder.encode([q_in], normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False).detach().cpu().float()
            sims = (self.node_embs @ qv.T).squeeze(-1).tolist()
            for nid, sv in zip(self.node_ids, sims):
                dense_scores[nid] = float(sv)

        combined = [
            (nid, dense_scores[nid] + 0.45 * lex_scores[nid])
            for nid in self.node_ids
        ]
        combined.sort(key=lambda x: x[1], reverse=True)
        top_hits = combined[:topk]
        seed_ids = [nid for nid, _ in top_hits]

        node_texts, edge_texts, src_l, dst_l, kg_csv, rich_ctx = build_subgraph_spec(self.kb_data, seed_ids)
        return {
            "top_hits": [(self.nodes_by_id[nid]["name_vi"], round(sc, 3), nid) for nid, sc in top_hits],
            "seed_ids": seed_ids,
            "node_texts": node_texts,
            "edge_texts": edge_texts,
            "src": src_l,
            "dst": dst_l,
            "kg_csv": kg_csv,
            "desc": rich_ctx,
        }


def preprocess_vi_kb_qa(
    kb_path=DEFAULT_KB_PATH,
    out_dir=DEFAULT_DATA_DIR,
    embed_model=DEFAULT_EMBED_MODEL,
    seed=42,
):
    """Builds `dataset/vi_kb_qa/` (QA pairs + packed fp16 PyG graphs + 85/10/5 splits) in <30s on GPU."""
    import torch

    os.makedirs(f"{out_dir}/split", exist_ok=True)
    kb_data = load_vietnamese_kb_graph(kb_path)
    samples = generate_vi_kb_qa_pairs(kb_data, seed=seed)
    n_total = len(samples)
    print(f"📚 Generated {n_total:,} grounded Vietnamese KG-QA samples from {len(kb_data['nodes_by_id'])} KB nodes!")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    retriever = VietnameseKGRetriever(kb_path=kb_path, embed_model_name=embed_model, use_dense=True, device=device)

    unique_texts = set()
    for s in samples:
        unique_texts.update(s["node_texts"])
        unique_texts.update(s["edge_texts"])
    unique_list = sorted(unique_texts)
    print(f"⚡ Encoding {len(unique_list):,} unique Vietnamese node/edge strings with {retriever.embed_model_name} on {device}...")
    embs_all = retriever.encode_texts_for_gnn(unique_list, target_dim=1024)
    text_to_emb = {t: embs_all[i] for i, t in enumerate(unique_list)}

    x_chunks, e_chunks, ei_chunks = [], [], []
    node_ptrs, edge_ptrs = [0], [0]
    for s in samples:
        x = torch.stack([text_to_emb[t] for t in s["node_texts"]], dim=0).to(dtype=torch.float16)
        e = torch.stack([text_to_emb[t] for t in s["edge_texts"]], dim=0).to(dtype=torch.float16)
        ei = torch.tensor([s["src"], s["dst"]], dtype=torch.int32)
        x_chunks.append(x)
        e_chunks.append(e)
        ei_chunks.append(ei)
        node_ptrs.append(node_ptrs[-1] + len(s["node_texts"]))
        edge_ptrs.append(edge_ptrs[-1] + len(s["edge_texts"]))

    with open(f"{out_dir}/qa_samples.json", "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False)

    packed_path = f"{out_dir}/packed_vi_kb.pt"
    torch.save({
        "x_all": torch.cat(x_chunks, dim=0),
        "e_all": torch.cat(e_chunks, dim=0),
        "edge_index_all": torch.cat(ei_chunks, dim=1),
        "node_ptrs": torch.tensor(node_ptrs, dtype=torch.long),
        "edge_ptrs": torch.tensor(edge_ptrs, dtype=torch.long),
        "embed_model": retriever.embed_model_name,
    }, packed_path)

    n_train = int(0.85 * n_total)
    n_val = int(0.10 * n_total)
    train_idx = list(range(0, n_train))
    val_idx = list(range(n_train, n_train + n_val))
    test_idx = list(range(n_train + n_val, n_total))

    for sp_name, idxs in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        with open(f"{out_dir}/split/{sp_name}_indices.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(map(str, idxs)))

    print(
        f"✅ Saved Vietnamese KG-QA dataset to '{out_dir}' "
        f"(Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)} | "
        f"packed={os.path.getsize(packed_path)/(1024**2):.1f} MB)!"
    )
    return n_total


class ViKBQADataset:
    """PyTorch Dataset for fine-tuning DTA-GraphQFormer v3 on Vietnamese Hanoi Knowledge Graph QA."""

    def __init__(self, data_dir=DEFAULT_DATA_DIR):
        import torch

        self.data_dir = data_dir
        self.prompt = "Hãy trả lời câu hỏi tiếng Việt một cách chính xác, tự nhiên dựa trên đồ thị tri thức được cung cấp."
        self.graph_type = "Vietnamese Knowledge Graph"

        qa_path = f"{data_dir}/qa_samples.json"
        packed_path = f"{data_dir}/packed_vi_kb.pt"
        if not os.path.exists(qa_path) or not os.path.exists(packed_path):
            raise FileNotFoundError(
                f"Vietnamese KB QA dataset not found in '{data_dir}'. "
                f"Run `python -m src.dataset.vi_kb` first."
            )
        with open(qa_path, "r", encoding="utf-8") as f:
            self.samples = json.load(f)
        self._packed = torch.load(packed_path, map_location="cpu", weights_only=False)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from torch_geometric.data import Data

        s = self.samples[index]
        ns = int(self._packed["node_ptrs"][index])
        ne = int(self._packed["node_ptrs"][index + 1])
        es = int(self._packed["edge_ptrs"][index])
        ee = int(self._packed["edge_ptrs"][index + 1])

        graph = Data(
            x=self._packed["x_all"][ns:ne].float(),
            edge_index=self._packed["edge_index_all"][:, es:ee].long(),
            edge_attr=self._packed["e_all"][es:ee].float(),
            num_nodes=ne - ns,
        )
        question = (
            f"Hướng dẫn: {self.prompt}\n"
            f"Câu hỏi: {s['question_raw']}\n"
            f"Trả lời: "
        )
        return {
            "id": int(s["id"]),
            "question": question,
            "label": s["answer"],
            "graph": graph,
            "desc": s["desc"],
            "node_texts": s["node_texts"],
            "edge_texts": s["edge_texts"],
        }

    def get_idx_split(self):
        split_dir = f"{self.data_dir}/split"
        out = {}
        for sp in ("train", "val", "test"):
            with open(f"{split_dir}/{sp}_indices.txt", "r", encoding="utf-8") as f:
                out[sp] = [int(ln.strip()) for ln in f if ln.strip()]
        return out


if __name__ == "__main__":
    preprocess_vi_kb_qa()
