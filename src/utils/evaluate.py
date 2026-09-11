import os
import json
import pandas as pd
import re
import string


def get_accuracy_gqa(path):
    df = pd.read_json(path, lines=True)
    # compute accuracy
    correct = 0
    for pred, label in zip(df["pred"], df["label"]):
        if label in pred:
            correct += 1
    return correct / len(df)


def get_accuracy_expla_graphs(path):
    df = pd.read_json(path, lines=True)
    # compute accuracy
    correct = 0
    for pred, label in zip(df["pred"], df["label"]):
        matches = re.findall(r"support|Support|Counter|counter", pred.strip())
        if len(matches) > 0 and matches[0].lower() == label:
            correct += 1

    return correct / len(df)


def normalize(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(char for char in s if char not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    # remove <pad> token:
    s = re.sub(r"\b(<pad>)\b", " ", s)
    s = " ".join(s.split())
    return s


def match(s1: str, s2: str) -> bool:
    s1 = normalize(s1)
    s2 = normalize(s2)
    return s2 in s1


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
    else:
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
    df = pd.read_json(path, lines=True)

    # Load results
    acc_list = []
    hit_list = []
    f1_list = []
    precission_list = []
    recall_list = []

    for prediction, answer in zip(df.pred.tolist(), df.label.tolist()):

        prediction = prediction.replace("|", "\n")
        answer = answer.split("|")

        prediction = prediction.split("\n")
        f1_score, precision_score, recall_score = eval_f1(prediction, answer)
        f1_list.append(f1_score)
        precission_list.append(precision_score)
        recall_list.append(recall_score)
        prediction_str = " ".join(prediction)
        acc = eval_acc(prediction_str, answer)
        hit = eval_hit(prediction_str, answer)
        acc_list.append(acc)
        hit_list.append(hit)

    acc = sum(acc_list) * 100 / len(acc_list)
    hit = sum(hit_list) * 100 / len(hit_list)
    f1 = sum(f1_list) * 100 / len(f1_list)
    pre = sum(precission_list) * 100 / len(precission_list)
    recall = sum(recall_list) * 100 / len(recall_list)

    print(f"Accuracy: {acc:.4f}")
    print(f"Hit: {hit:.4f}")
    print(f"Precision: {pre:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")

    return hit


def _multi_ref_sentence_bleu(refs_tokens_list, hyp_tokens, max_n=4):
    """
    Computes Multi-Reference BLEU-4 score for a hypothesis token list against multiple reference token lists.
    """
    if len(hyp_tokens) == 0 or len(refs_tokens_list) == 0:
        return 0.0
    import math
    from collections import Counter

    p_ns = []
    for n in range(1, max_n + 1):
        hyp_ngrams = Counter(tuple(hyp_tokens[i:i+n]) for i in range(len(hyp_tokens) - n + 1))
        total_hyp = sum(hyp_ngrams.values())
        if total_hyp == 0:
            p_ns.append(1e-5)
            continue

        # For multi-reference BLEU, clipped count uses max count across all reference texts
        clipped_count = 0
        for ng, hyp_count in hyp_ngrams.items():
            max_ref_count = max([Counter(tuple(ref[i:i+n]) for i in range(len(ref) - n + 1)).get(ng, 0) for ref in refs_tokens_list])
            clipped_count += min(hyp_count, max_ref_count)

        p_val = (clipped_count + 0.1) / (total_hyp + 0.1)
        p_ns.append(max(1e-5, float(p_val)))

    # Brevity penalty: pick reference length closest to hypothesis length
    c = len(hyp_tokens)
    ref_lengths = [len(ref) for ref in refs_tokens_list if len(ref) > 0]
    if not ref_lengths:
        return 0.0
    r = min(ref_lengths, key=lambda ref_len: (abs(ref_len - c), ref_len))

    if c >= r:
        bp = 1.0
    else:
        bp = math.exp(1.0 - float(r) / float(c)) if c > 0 else 0.0

    try:
        log_sum = sum(math.log(max(1e-5, float(p))) for p in p_ns)
        bleu_score = bp * math.exp(log_sum / float(max_n)) * 100.0
    except Exception:
        bleu_score = 0.0

    return max(0.0, min(100.0, bleu_score))


def get_accuracy_web_nlg(path):
    df = pd.read_json(path, lines=True)

    # Load raw_data.json to get true multi-reference target sentences by array index
    targets_map = {}
    if os.path.exists('dataset/web_nlg/raw_data.json'):
        with open('dataset/web_nlg/raw_data.json', 'r') as f:
            raw_data = json.load(f)
        for idx, item in enumerate(raw_data):
            if 'all_targets' in item and item['all_targets']:
                refs = item['all_targets'].split('|')
            elif 'targets' in item and item['targets']:
                refs = item['targets'] if isinstance(item['targets'], list) else [str(item['targets'])]
            else:
                refs = [str(item.get('target', ''))]
            targets_map[idx] = [str(r).strip() for r in refs if str(r).strip()]

    acc_list = []
    for _, row in df.iterrows():
        try:
            sample_id = int(row['id'])
        except Exception:
            sample_id = 0

        pred_clean = str(row['pred']).strip().lower().replace(',', ' ').replace('.', ' ').split()

        # Retrieve all ground truth human references for this sample ID
        raw_refs = targets_map.get(sample_id, [str(row.get('label', ''))])
        refs_tokens = [str(r).strip().lower().replace(',', ' ').replace('.', ' ').split() for r in raw_refs if str(r).strip()]

        if not refs_tokens:
            refs_tokens = [str(row.get('label', '')).strip().lower().replace(',', ' ').replace('.', ' ').split()]

        score = _multi_ref_sentence_bleu(refs_tokens, pred_clean)
        acc_list.append(score)

    bleu = sum(acc_list) / len(acc_list) if len(acc_list) > 0 else 0.0
    print(f"\n🔥 ==========================================================")
    print(f"🔥 TRUE MULTI-REFERENCE BLEU-4 SCORE: {bleu:.4f} %")
    print(f"==========================================================\n")
    return bleu


eval_funcs = {
    "expla_graphs": get_accuracy_expla_graphs,
    "scene_graphs": get_accuracy_gqa,
    "scene_graphs_baseline": get_accuracy_gqa,
    "webqsp": get_accuracy_webqsp,
    "webqsp_baseline": get_accuracy_webqsp,
    "web_nlg": get_accuracy_web_nlg,
}
