import argparse
import glob
import os
from src.utils.evaluate import (
    _read_jsonl,
    compute_webnlg_metrics_from_pairs,
    get_accuracy_web_nlg,
    load_webnlg_targets_map,
)


def _eval_one_csv(target_csv, raw_refs_by_id):
    rows = _read_jsonl(target_csv)
    if not rows:
        return None
    preds, refs_list = [], []
    for r in rows:
        preds.append(str(r.get("pred", "")).strip())
        al = r.get("all_labels")
        csv_refs = [str(x).strip() for x in al if str(x).strip()] if isinstance(al, list) else []
        sid = int(r["id"]) if "id" in r else None
        raw_refs = raw_refs_by_id.get(sid, []) if sid is not None else []
        if len(csv_refs) >= len(raw_refs) and csv_refs:
            refs = csv_refs
        elif raw_refs:
            refs = raw_refs
        else:
            refs = [str(r.get("label", "")).strip()]
        refs_list.append(refs if refs else [""])
    m = compute_webnlg_metrics_from_pairs(preds, refs_list)
    m["n"] = len(preds)
    return m


def fast_evaluate(pred_file="", pred_dir="", raw_data="dataset/web_nlg/raw_data.json"):
    if pred_dir:
        csv_files = sorted(glob.glob(os.path.join(pred_dir, "*.csv")))
        if not csv_files:
            print(f"❌ Error: No CSV files found in '{pred_dir}'")
            return None
        raw_refs_by_id = load_webnlg_targets_map(raw_data) if os.path.exists(raw_data) else {}
        # Also harvest richest multi-ref map from any CSV carrying `all_labels`
        for fcsv in csv_files:
            for r in _read_jsonl(fcsv):
                al = r.get("all_labels")
                if "id" in r and isinstance(al, list):
                    clean = [str(x).strip() for x in al if str(x).strip()]
                    sid = int(r["id"])
                    if len(clean) > len(raw_refs_by_id.get(sid, [])):
                        raw_refs_by_id[sid] = clean

        print(f"\n⚡ ==================== WEBNLG DIRECTORY SUMMARY ({pred_dir}) ====================")
        print(f"{'Experiment File':<78} | {'N':>4} | {'C-BLEU4':>7} | {'Uncased':>7} | {'ROUGE-L':>7} | {'chrF':>6}")
        print("-" * 124)
        results = {}
        for fcsv in csv_files:
            m = _eval_one_csv(fcsv, raw_refs_by_id)
            if m is None:
                continue
            name = os.path.basename(fcsv)
            disp = name if len(name) <= 78 else ("..." + name[-75:])
            print(
                f"{disp:<78} | {m['n']:>4} | {m['corpus_bleu4_cased']:>7.2f} | "
                f"{m['corpus_bleu4_uncased']:>7.2f} | {m['rouge_l']:>7.2f} | {m['chrf']:>6.2f}"
            )
            results[name] = m
        print("=" * 124)
        return results

    if not os.path.exists(raw_data):
        print(f"❌ Error: {raw_data} not found!")
        return None

    target_csv = pred_file
    if not target_csv:
        csv_files = glob.glob('output/web_nlg/*.csv')
        if not csv_files:
            print("❌ Error: No output CSV predictions found in output/web_nlg/")
            return None
        target_csv = sorted(csv_files, key=os.path.getmtime)[-1]

    if not os.path.exists(target_csv):
        print(f"❌ Error: Prediction file '{target_csv}' not found!")
        return None

    print(f"\n⚡ ==================== FAST WEBNLG EVALUATION ====================")
    print(f"📄 Target File: {target_csv}")
    return get_accuracy_web_nlg(target_csv, raw_data_path=raw_data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Fast standardized multi-reference WebNLG evaluation.")
    parser.add_argument("--pred_file", type=str, default="", help="Path to JSONL prediction file (defaults to latest in output/web_nlg/)")
    parser.add_argument("--dir", type=str, default="", help="Evaluate and summarize all CSV prediction files inside a directory")
    parser.add_argument("--raw_data", type=str, default="dataset/web_nlg/raw_data.json", help="Path to WebNLG raw_data.json")
    args = parser.parse_args()
    fast_evaluate(pred_file=args.pred_file, pred_dir=args.dir, raw_data=args.raw_data)
