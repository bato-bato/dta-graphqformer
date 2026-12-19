import os
import json
import math
import re
import string
from collections import Counter


def _read_jsonl(path):
    """Reads JSONL predictions without requiring pandas for pure-Python testability."""
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def get_accuracy_gqa(path):
    rows = _read_jsonl(path)
    if not rows:
        return 0.0
    correct = sum(1 for r in rows if str(r["label"]) in str(r["pred"]))
    return correct / len(rows)


def get_accuracy_expla_graphs(path):
    rows = _read_jsonl(path)
    if not rows:
        return 0.0
    correct = 0
    for r in rows:
        matches = re.findall(r"support|Support|Counter|counter", str(r["pred"]).strip())
        if len(matches) > 0 and matches[0].lower() == str(r["label"]).lower():
            correct += 1
    return correct / len(rows)


def normalize(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(char for char in s if char not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"\b(<pad>)\b", " ", s)
    s = " ".join(s.split())
    return s


def match(s1: str, s2: str) -> bool:
    return normalize(s2) in normalize(s1)


def eval_f1(prediction, answer):
    if len(prediction) == 0:
        return 0, 0, 0
    matched = 0
    prediction_str = " ".join(prediction)
    for a in answer:
        if match(prediction_str, a):
            matched += 1
    precision = matched / len(prediction)
    recall = matched / len(answer)
    if precision + recall == 0:
        return 0, precision, recall
    return 2 * precision * recall / (precision + recall), precision, recall


def eval_acc(prediction, answer):
    matched = 0.0
    for a in answer:
        if match(prediction, a):
            matched += 1
    return matched / len(answer)


def eval_hit(prediction, answer):
    for a in answer:
        if match(prediction, a):
            return 1
    return 0


def get_accuracy_webqsp(path):
    rows = _read_jsonl(path)
    if not rows:
        return 0.0

    acc_list, hit_list, f1_list, precision_list, recall_list = [], [], [], [], []
    for r in rows:
        prediction = str(r["pred"]).replace("|", "\n").split("\n")
        answer = str(r["label"]).split("|")

        f1_score, precision_score, recall_score = eval_f1(prediction, answer)
        f1_list.append(f1_score)
        precision_list.append(precision_score)
        recall_list.append(recall_score)
        prediction_str = " ".join(prediction)
        acc_list.append(eval_acc(prediction_str, answer))
        hit_list.append(eval_hit(prediction_str, answer))

    acc = sum(acc_list) * 100 / len(acc_list)
    hit = sum(hit_list) * 100 / len(hit_list)
    f1 = sum(f1_list) * 100 / len(f1_list)
    pre = sum(precision_list) * 100 / len(precision_list)
    recall = sum(recall_list) * 100 / len(recall_list)

    print(f"Accuracy: {acc:.4f}")
    print(f"Hit: {hit:.4f}")
    print(f"Precision: {pre:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")

    return hit


# ==============================================================================
# Standardized WebNLG Evaluation Suite (Corpus BLEU-4, SacreBLEU, ROUGE-L, chrF)
# ==============================================================================

def tokenize_mteval_13a(text: str, lowercase: bool = False):
    """
    Standard mteval-v13a / SacreBLEU-style tokenization that cleanly separates
    punctuation tokens rather than stripping them blindly.
    """
    s = str(text).strip()
    if lowercase:
        s = s.lower()
    # Separate punctuation while preserving contractions/decimal numbers reasonably
    s = re.sub(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])", r" \1 ", s)
    s = re.sub(r"([^0-9])([\.,])", r"\1 \2 ", s)
    s = re.sub(r"([\.,])([^0-9])", r" \1 \2", s)
    s = re.sub(r"([0-9])(-)", r"\1 \2 ", s)
    return s.split()


def _ngram_counter(tokens, n):
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _multi_ref_sentence_bleu(refs_tokens_list, hyp_tokens, max_n=4):
    """
    Sentence-level Multi-Reference BLEU-4 (kept for per-sample diagnostics).
    Precomputes reference n-gram counters once per n for O(|hyp| + sum|ref|) speed.
    """
    if len(hyp_tokens) == 0 or len(refs_tokens_list) == 0:
        return 0.0

    p_ns = []
    for n in range(1, max_n + 1):
        hyp_ngrams = _ngram_counter(hyp_tokens, n)
        total_hyp = sum(hyp_ngrams.values())
        if total_hyp == 0:
            p_ns.append(1e-5)
            continue

        ref_counters = [_ngram_counter(ref, n) for ref in refs_tokens_list]
        clipped_count = 0
        for ng, hyp_count in hyp_ngrams.items():
            max_ref_count = max(rc.get(ng, 0) for rc in ref_counters)
            clipped_count += min(hyp_count, max_ref_count)

        p_val = (clipped_count + 0.1) / (total_hyp + 0.1)
        p_ns.append(max(1e-5, float(p_val)))

    c = len(hyp_tokens)
    ref_lengths = [len(ref) for ref in refs_tokens_list if len(ref) > 0]
    if not ref_lengths:
        return 0.0
    r = min(ref_lengths, key=lambda ref_len: (abs(ref_len - c), ref_len))
    bp = 1.0 if c >= r else (math.exp(1.0 - float(r) / float(c)) if c > 0 else 0.0)

    log_sum = sum(math.log(max(1e-5, float(p))) for p in p_ns)
    bleu_score = bp * math.exp(log_sum / float(max_n)) * 100.0
    return max(0.0, min(100.0, bleu_score))


def compute_corpus_bleu4(hyps, refs_list, max_n=4, lowercase=False):
    """
    Standard Papineni et al. (2002) Corpus-level Multi-Reference BLEU-4
    with mteval-v13a tokenization (directly comparable to WebNLG / GEM papers).
    """
    if not hyps or len(hyps) != len(refs_list):
        return 0.0

    clipped_totals = [0] * max_n
    hyp_totals = [0] * max_n
    c_total = 0
    r_total = 0

    for hyp_str, ref_strs in zip(hyps, refs_list):
        hyp_toks = tokenize_mteval_13a(hyp_str, lowercase=lowercase)
        refs_toks = [tokenize_mteval_13a(r, lowercase=lowercase) for r in ref_strs if str(r).strip()]
        if not refs_toks:
            refs_toks = [[]]

        c_len = len(hyp_toks)
        c_total += c_len
        ref_lens = [len(r) for r in refs_toks]
        r_total += min(ref_lens, key=lambda rl: (abs(rl - c_len), rl))

        for n in range(1, max_n + 1):
            hyp_ngrams = _ngram_counter(hyp_toks, n)
            hyp_totals[n - 1] += sum(hyp_ngrams.values())
            if not hyp_ngrams:
                continue
            ref_counters = [_ngram_counter(ref, n) for ref in refs_toks]
            for ng, cnt in hyp_ngrams.items():
                max_ref = max(rc.get(ng, 0) for rc in ref_counters)
                clipped_totals[n - 1] += min(cnt, max_ref)

    if c_total == 0:
        return 0.0

    # Standard SacreBLEU 'exp' smoothing only when a higher-order n-gram count is 0
    precisions = []
    smooth_val = 1.0
    for n in range(max_n):
        if hyp_totals[n] == 0:
            return 0.0
        if clipped_totals[n] == 0:
            smooth_val *= 2.0
            precisions.append(1.0 / (smooth_val * hyp_totals[n]))
        else:
            precisions.append(clipped_totals[n] / hyp_totals[n])

    bp = 1.0 if c_total > r_total else math.exp(1.0 - float(r_total) / float(c_total))
    score = bp * math.exp(sum(math.log(p) for p in precisions) / float(max_n)) * 100.0
    return max(0.0, min(100.0, score))


def _lcs_length(a, b):
    """Space-optimized O(min(|a|, |b|)) Longest Common Subsequence length."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, 1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev = curr
    return prev[-1]


def compute_multi_ref_rouge_l(hyps, refs_list):
    """Multi-Reference ROUGE-L F1 (max F1 over references, averaged over corpus, 0-100)."""
    if not hyps:
        return 0.0
    scores = []
    for hyp_str, ref_strs in zip(hyps, refs_list):
        hyp_toks = tokenize_mteval_13a(hyp_str, lowercase=True)
        if not hyp_toks:
            scores.append(0.0)
            continue
        best_f1 = 0.0
        for r in ref_strs:
            ref_toks = tokenize_mteval_13a(r, lowercase=True)
            if not ref_toks:
                continue
            lcs = _lcs_length(hyp_toks, ref_toks)
            if lcs == 0:
                continue
            prec = lcs / len(hyp_toks)
            rec = lcs / len(ref_toks)
            f1 = 2.0 * prec * rec / (prec + rec)
            if f1 > best_f1:
                best_f1 = f1
        scores.append(best_f1 * 100.0)
    return sum(scores) / len(scores)


def compute_multi_ref_chrf(hyps, refs_list, char_order=6, beta=2.0):
    """Multi-Reference chrF (Popović, 2015; standard GEM/WebNLG metric, 0-100)."""
    if not hyps:
        return 0.0
    beta_sq = beta * beta
    scores = []

    for hyp_str, ref_strs in zip(hyps, refs_list):
        hyp_chars = re.sub(r"\s+", "", str(hyp_str).strip())
        if not hyp_chars:
            scores.append(0.0)
            continue
        best_chrf = 0.0
        for r in ref_strs:
            ref_chars = re.sub(r"\s+", "", str(r).strip())
            if not ref_chars:
                continue
            p_sum, r_sum, valid_orders = 0.0, 0.0, 0
            for n in range(1, char_order + 1):
                h_ng = Counter(hyp_chars[i:i + n] for i in range(len(hyp_chars) - n + 1))
                r_ng = Counter(ref_chars[i:i + n] for i in range(len(ref_chars) - n + 1))
                h_tot = sum(h_ng.values())
                r_tot = sum(r_ng.values())
                if h_tot == 0 or r_tot == 0:
                    continue
                overlap = sum(min(c, r_ng.get(ng, 0)) for ng, c in h_ng.items())
                p_sum += overlap / h_tot
                r_sum += overlap / r_tot
                valid_orders += 1
            if valid_orders == 0:
                continue
            avg_p = p_sum / valid_orders
            avg_r = r_sum / valid_orders
            if avg_p + avg_r > 0:
                f_score = (1.0 + beta_sq) * avg_p * avg_r / (beta_sq * avg_p + avg_r)
                if f_score > best_chrf:
                    best_chrf = f_score
        scores.append(best_chrf * 100.0)
    return sum(scores) / len(scores)


def _compute_sacrebleu_optional(hyps, refs_list):
    """Runs official sacrebleu.corpus_bleu if installed (handles ragged multi-ref lists)."""
    try:
        import sacrebleu
        max_refs = max(len(r) for r in refs_list) if refs_list else 1
        transposed_refs = []
        for ref_slot in range(max_refs):
            transposed_refs.append([
                refs[ref_slot] if ref_slot < len(refs) else ""
                for refs in refs_list
            ])
        result = sacrebleu.corpus_bleu(hyps, transposed_refs)
        return float(result.score), str(result.format())
    except Exception:
        return None, None


def compute_webnlg_metrics_from_pairs(preds, refs_list):
    """Unified WebNLG metric suite used across train.py, inference.py, and fast_eval.py."""
    clean_preds = [str(p).strip() for p in preds]
    clean_refs = [
        [str(r).strip() for r in refs if str(r).strip()] or [""]
        for refs in refs_list
    ]

    corpus_bleu4 = compute_corpus_bleu4(clean_preds, clean_refs, lowercase=False)
    corpus_bleu4_lc = compute_corpus_bleu4(clean_preds, clean_refs, lowercase=True)
    rouge_l = compute_multi_ref_rouge_l(clean_preds, clean_refs)
    chrf = compute_multi_ref_chrf(clean_preds, clean_refs)

    sent_bleus = [
        _multi_ref_sentence_bleu(
            [tokenize_mteval_13a(r, lowercase=True) for r in refs],
            tokenize_mteval_13a(p, lowercase=True),
        )
        for p, refs in zip(clean_preds, clean_refs)
    ]
    sent_bleu4 = sum(sent_bleus) / max(1, len(sent_bleus))

    sacre_score, sacre_sig = _compute_sacrebleu_optional(clean_preds, clean_refs)
    avg_refs = sum(len(r) for r in clean_refs) / max(1, len(clean_refs))

    return {
        'corpus_bleu4': sacre_score if sacre_score is not None else corpus_bleu4,
        'corpus_bleu4_cased': corpus_bleu4,
        'corpus_bleu4_uncased': corpus_bleu4_lc,
        'sacrebleu': sacre_score,
        'sacrebleu_sig': sacre_sig,
        'sent_bleu4': sent_bleu4,
        'rouge_l': rouge_l,
        'chrf': chrf,
        'num_samples': len(clean_preds),
        'avg_refs_per_sample': avg_refs,
    }


def load_webnlg_targets_map(raw_data_path='dataset/web_nlg/raw_data.json'):
    targets_map = {}
    if not os.path.exists(raw_data_path):
        return targets_map
    with open(raw_data_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    for idx, item in enumerate(raw_data):
        if 'targets' in item and isinstance(item['targets'], list) and item['targets']:
            refs = item['targets']
        elif 'all_targets' in item and item['all_targets']:
            raw_all = item['all_targets']
            refs = raw_all if isinstance(raw_all, list) else str(raw_all).split('|')
        else:
            t = item.get('target', '')
            refs = t if isinstance(t, list) else [str(t)]
        targets_map[idx] = [str(r).strip() for r in refs if str(r).strip()]
    return targets_map


def get_accuracy_web_nlg(path, raw_data_path='dataset/web_nlg/raw_data.json'):
    rows = _read_jsonl(path)
    targets_map = load_webnlg_targets_map(raw_data_path)

    preds, refs_list = [], []
    for row in rows:
        try:
            sample_id = int(row['id'])
        except Exception:
            sample_id = -1

        preds.append(str(row.get('pred', '')).strip())

        if sample_id in targets_map and targets_map[sample_id]:
            raw_refs = targets_map[sample_id]
        elif 'all_labels' in row and row['all_labels']:
            al = row['all_labels']
            raw_refs = al if isinstance(al, list) else str(al).split('|')
        else:
            raw_refs = [str(row.get('label', ''))]

        refs = [str(r).strip() for r in raw_refs if str(r).strip()]
        refs_list.append(refs if refs else [str(row.get('label', '')).strip()])

    metrics = compute_webnlg_metrics_from_pairs(preds, refs_list)

    print("\n🔥 ==================== WEBNLG STANDARD EVALUATION REPORT ====================")
    print(f"📊 Samples Evaluated       : {metrics['num_samples']} (Avg Refs/Sample: {metrics['avg_refs_per_sample']:.2f})")
    if metrics['avg_refs_per_sample'] <= 1.01:
        print("⚠️ WARNING: Only ~1 reference per test sample detected in raw_data.json!")
        print("   Re-run `python -m src.dataset.preprocess.web_nlg` to populate full multi-reference targets.")
    if metrics['sacrebleu'] is not None:
        print(f"🏆 Official SacreBLEU-4    : {metrics['sacrebleu']:.2f}  ({metrics['sacrebleu_sig']})")
    print(f"🏆 Corpus BLEU-4 (Cased)   : {metrics['corpus_bleu4_cased']:.2f}")
    print(f"📈 Corpus BLEU-4 (Uncased) : {metrics['corpus_bleu4_uncased']:.2f}")
    print(f"📈 Multi-Ref ROUGE-L (F1)  : {metrics['rouge_l']:.2f}")
    print(f"📈 Multi-Ref chrF (β=2)    : {metrics['chrf']:.2f}")
    print(f"🔎 Sentence BLEU-4 (Diag.) : {metrics['sent_bleu4']:.2f}")
    print("==============================================================================\n")

    return metrics['corpus_bleu4']


def get_accuracy_vi_kb_qa(path):
    rows = _read_jsonl(path)
    if not rows:
        return 0.0
    preds = [str(r.get("pred", "")).strip() for r in rows]
    refs_list = [[str(r.get("label", "")).strip()] for r in rows]
    rouge_l = compute_multi_ref_rouge_l(preds, refs_list)
    chrf = compute_multi_ref_chrf(preds, refs_list)
    print("\n🇻🇳 ==================== VIETNAMESE KG-QA EVALUATION REPORT ====================")
    print(f"📊 Test Samples : {len(rows)}")
    print(f"📈 ROUGE-L (F1) : {rouge_l:.2f}")
    print(f"📈 chrF (β=2)   : {chrf:.2f}")
    print("=============================================================================\n")
    return rouge_l


eval_funcs = {
    "expla_graphs": get_accuracy_expla_graphs,
    "scene_graphs": get_accuracy_gqa,
    "scene_graphs_baseline": get_accuracy_gqa,
    "webqsp": get_accuracy_webqsp,
    "webqsp_baseline": get_accuracy_webqsp,
    "web_nlg": get_accuracy_web_nlg,
    "vi_kb_qa": get_accuracy_vi_kb_qa,
}
