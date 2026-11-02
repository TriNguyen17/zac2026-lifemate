"""Chọn mẫu lặp cho SFT v2, chỉ từ train_ids_noleak (luật 4: chỉ train, không val/test). In danh sách id, mỗi dòng một bản sao thêm.

    uv run python training/agent/make_repeat_ids.py --data ../data/lifemate/train+public_test/train \
        --out analysis/splits/sft_v2_repeat_ids.txt [--balance-copies 2] [--read-copies 1]

Hai nhóm rút từ phân tích v1 kém v0 ở app quen trên val: lời nói có điều kiện số dư (phải so số tiền với số dư) và đáp án chỉ có lệnh đọc.
"""
import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BALANCE = re.compile(r"không đủ|còn thiếu|ví đủ|đủ cả", re.I)
ASK = "sys.ask_missing_info"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ids", default=str(REPO / "analysis/splits/train_ids_noleak.txt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--balance-copies", type=int, default=2)
    ap.add_argument("--read-copies", type=int, default=1)
    args = ap.parse_args()

    ids = {line.strip() for line in open(args.ids) if line.strip()}
    val = {line.strip() for line in open(REPO / "analysis/splits/val_ids.txt") if line.strip()}
    if ids & val:
        raise SystemExit("--ids có mẫu val")
    data = Path(args.data)
    catalog = json.load(open(data / "train_tools_catalog.json", encoding="utf-8"))
    kinds = {t["name"]: t["kind"] for app in catalog["apps"] for t in app["tools"]}
    balance, read_only = [], []
    for row in map(json.loads, open(data / "train.jsonl", encoding="utf-8")):
        if row["id"] not in ids:
            continue
        calls = row["label"]["tool_calls"]
        if BALANCE.search(row["audio_text"]):
            balance.append(row["id"])
        elif calls and all(kinds.get(c["name"]) == "read" for c in calls):
            read_only.append(row["id"])
    out = balance * args.balance_copies + read_only * args.read_copies
    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"số dư {len(balance)} × {args.balance_copies}, chỉ đọc {len(read_only)} × {args.read_copies} -> {len(out)} dòng thêm, {args.out}")


if __name__ == "__main__":
    main()
