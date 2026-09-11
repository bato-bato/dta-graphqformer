import os
import glob
import json
import pandas as pd
from src.utils.evaluate import _multi_ref_sentence_bleu

def fast_evaluate():
    path = 'dataset/web_nlg/raw_data.json'
    if not os.path.exists(path):
        print(f"❌ Error: {path} not found!")
        return

    with open(path, 'r') as f:
        raw_data = json.load(f)

    # Build lookup map: id -> all_targets list
    targets_map = {}
    for idx, item in enumerate(raw_data):
        if 'all_targets' in item and item['all_targets']:
            refs = item['all_targets'].split('|')
        elif 'targets' in item and item['targets']:
            refs = item['targets'] if isinstance(item['targets'], list) else [str(item['targets'])]
        else:
            refs = [str(item.get('target', ''))]
        targets_map[idx] = [str(r).strip() for r in refs if str(r).strip()]

    # Find the latest output CSV file in output/web_nlg/
    csv_files = glob.glob('output/web_nlg/*.csv')
    if not csv_files:
        print("❌ Error: No output CSV predictions found in output/web_nlg/")
        return

    latest_csv = sorted(csv_files, key=os.path.getmtime)[-1]
    print(f"\n⚡ ==================== FAST MULTI-REF EVALUATION ====================")
    print(f"📄 Target File: {latest_csv}")

    df = pd.read_json(latest_csv, lines=True)
    acc_list = []

    for _, row in df.iterrows():
        sample_id = int(row['id'])
        pred_clean = str(row['pred']).strip().lower().replace(',', ' ').replace('.', ' ').split()
        
        # Retrieve all ground truth human references for this sample ID
        raw_refs = targets_map.get(sample_id, [str(row.get('label', ''))])
        refs_tokens = [str(r).strip().lower().replace(',', ' ').replace('.', ' ').split() for r in raw_refs if str(r).strip()]

        score = _multi_ref_sentence_bleu(refs_tokens, pred_clean)
        acc_list.append(score)

    bleu = sum(acc_list) / len(acc_list) if len(acc_list) > 0 else 0.0
    print(f"🔥 TOTAL TEST SAMPLES EVALUATED: {len(acc_list)}")
    print(f"🔥 TRUE MULTI-REFERENCE BLEU-4 SCORE: {bleu:.4f} %")
    print(f"========================================================================\n")

if __name__ == '__main__':
    fast_evaluate()
