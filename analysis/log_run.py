"""Ghi một lần chạy vào bảng theo dõi analysis/runs.csv: điểm val / seen / unseen, điểm public (nếu đã nộp), thời gian.

Mỗi lần nộp public hay thử một thay đổi đáng kể thì ghi một dòng (mục 6 và 14.5 của Hồ sơ chiến lược):
nhìn điểm local và điểm public cạnh nhau để biết bộ chấm local có đáng tin không.

    python3 analysis/log_run.py --root $D --submission outputs/val.jsonl --desc "agent zero-shot Qwen3-4B" \
        [--public 12.34] [--time-avg 8.1 --time-max 17.5] [--note "..."]
"""
import argparse
import csv
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scorer import read_ids, score_file  # noqa: E402

SPLITS = Path(__file__).parent / "splits"
RUNS = Path(__file__).parent / "runs.csv"
VN = ZoneInfo("Asia/Ho_Chi_Minh")  # BTC tính giờ GMT+7; WSL thường chạy giờ UTC
COLUMNS = ["thời điểm", "commit", "mô tả", "val", "seen", "unseen", "public", "giây/mẫu TB", "giây/mẫu max", "ghi chú"]


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
        return sha + ("+sửa chưa commit" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--submission", required=True, help="file chạy trên train với --ids analysis/splits/val_ids.txt")
    ap.add_argument("--desc", required=True)
    ap.add_argument("--public", type=float)
    ap.add_argument("--time-avg", type=float)
    ap.add_argument("--time-max", type=float)
    ap.add_argument("--note", default="")
    ap.add_argument("--commit", help="commit đã tạo ra file nộp, nếu khác HEAD hiện tại")
    args = ap.parse_args()

    scores = {name: score_file(args.root, "train", args.submission, read_ids(SPLITS / f"{name}_ids.txt"))[0]
              for name in ("val", "val_seen", "val_unseen")}
    row = [datetime.now(VN).strftime("%Y-%m-%d %H:%M"), args.commit or git_commit(), args.desc,
           f"{scores['val']:.2f}", f"{scores['val_seen']:.2f}", f"{scores['val_unseen']:.2f}",
           "" if args.public is None else f"{args.public:.2f}",
           "" if args.time_avg is None else f"{args.time_avg:.1f}",
           "" if args.time_max is None else f"{args.time_max:.1f}", args.note]

    new = not RUNS.exists()
    with open(RUNS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(COLUMNS)
        w.writerow(row)
    print(" | ".join(f"{c}: {v}" for c, v in zip(COLUMNS, row) if v))


if __name__ == "__main__":
    main()
