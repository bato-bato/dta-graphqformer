import argparse
import glob
import os
from src.utils.evaluate import get_accuracy_web_nlg


def fast_evaluate(pred_file="", raw_data="dataset/web_nlg/raw_data.json"):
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
    parser.add_argument("--raw_data", type=str, default="dataset/web_nlg/raw_data.json", help="Path to WebNLG raw_data.json")
    args = parser.parse_args()
    fast_evaluate(pred_file=args.pred_file, raw_data=args.raw_data)
