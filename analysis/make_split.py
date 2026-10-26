"""Chia train thành train/validation, có giữ riêng vài app để giả lập "app mới" như ở private test.

- Mọi mẫu có lời gọi gold vào app giữ riêng -> validation (mô hình không được học các app này).
- Thêm mẫu ngẫu nhiên (seed cố định) cho đủ khoảng 300 mẫu validation.
- Ghi riêng val_seen_ids.txt (app đã học) và val_unseen_ids.txt (app giữ riêng) để chấm từng phần.
- App giữ riêng là app chỉ có ở train, không có ở public test, cỡ vừa (20–40 mẫu).

    python3 analysis/make_split.py --root ../data/lifemate/train+public_test
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

HOLDOUT_APPS = ["medication", "library", "bike_rental", "home_security"]
VAL_SIZE = 300
SEED = 2026


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-dir", default="analysis/splits")
    args = ap.parse_args()

    root = Path(args.root)
    rows = [json.loads(line) for line in open(root / "train" / "train.jsonl", encoding="utf-8") if line.strip()]
    public_apps = {a["id"] for a in json.load(open(root / "public_test" / "public_test_tools_catalog.json", encoding="utf-8"))["apps"]}
    assert not set(HOLDOUT_APPS) & public_apps, "app giữ riêng phải là app không có ở public test"

    def called_apps(r):
        return {c["name"].split(".")[0] for c in r["label"]["tool_calls"]}

    holdout = [r["id"] for r in rows if called_apps(r) & set(HOLDOUT_APPS)]
    rest = [r["id"] for r in rows if r["id"] not in set(holdout)]
    random.Random(SEED).shuffle(rest)
    val = sorted(holdout + rest[: max(0, VAL_SIZE - len(holdout))])
    train = sorted(set(r["id"] for r in rows) - set(val))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "val_ids.txt").write_text("\n".join(val) + "\n")
    (out / "train_ids.txt").write_text("\n".join(train) + "\n")
    (out / "holdout_apps.txt").write_text("\n".join(HOLDOUT_APPS) + "\n")
    (out / "val_unseen_ids.txt").write_text("\n".join(sorted(holdout)) + "\n")
    (out / "val_seen_ids.txt").write_text("\n".join(sorted(set(val) - set(holdout))) + "\n")

    by_id = {r["id"]: r for r in rows}
    n_empty = sum(1 for i in val if not by_id[i]["label"]["tool_calls"])
    print(f"validation {len(val)} mẫu ({len(holdout)} mẫu dùng app giữ riêng, {n_empty} mẫu đáp án rỗng); train {len(train)} mẫu")
    leaked = Counter(a for i in train for a in called_apps(by_id[i]) if a in HOLDOUT_APPS)
    assert not leaked, f"app giữ riêng lọt vào train: {leaked}"


if __name__ == "__main__":
    main()
