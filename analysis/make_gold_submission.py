"""Tạo file nộp từ chính đáp án train (replay label.tool_calls trong ToolEnv). Chỉ dùng để kiểm tra bộ chấm:
chấm file này phải ra 100 điểm.

    python3 analysis/make_gold_submission.py --root ../data/lifemate/train+public_test
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="outputs/submission_gold_train.jsonl")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    sys.path.insert(0, str(root / args.split))
    from zaic_tools import ToolEnv

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(root / args.split / f"{args.split}.jsonl", encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            item = json.loads(line)
            env = ToolEnv(args.split, item["id"], root=root)
            for c in item["label"]["tool_calls"]:
                env.call(c["name"], c.get("arguments") or {})
            fout.write(json.dumps({"id": item["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()},
                                  ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} dòng -> {out}")


if __name__ == "__main__":
    main()
