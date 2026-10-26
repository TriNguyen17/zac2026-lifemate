"""Tạo file nộp "không gọi tool": mỗi mẫu có tool_calls rỗng, state_hash lấy từ ToolEnv của chính mẫu đó.

Dùng để kiểm định dạng và quy trình nộp (checklist giai đoạn 0). Chỉ dùng API công khai của zaic_tools:
mỗi mẫu đúng một ToolEnv, không gọi tool nào, không đọc <split>_environment/.

    python3 scripts/make_empty_submission.py --root ../data/lifemate/train+public_test --split public_test
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="thư mục chứa các thư mục split (vd. chứa public_test/)")
    ap.add_argument("--split", default="public_test")
    ap.add_argument("--out", default="outputs/submission_empty.jsonl")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    sys.path.insert(0, str(root / args.split))  # zaic_tools của đúng split đang chạy (luật 7)
    from zaic_tools import ToolEnv

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(root / args.split / f"{args.split}.jsonl", encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            item = json.loads(line)
            env = ToolEnv(args.split, item["id"], root=root)  # một ToolEnv cho mỗi mẫu, không gọi tool nào
            row = {"id": item["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} dòng -> {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
