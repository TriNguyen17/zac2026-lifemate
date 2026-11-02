"""Đếm lại trên nhãn train các con số của bốn luật chặn trong lifemate/agent.py. Chỉ đọc nhãn train, không import vào code suy luận.

    uv run python analysis/block_rule_counts.py --root ../data/lifemate/train+public_test

Mỗi luật in: số lời gọi gold thuộc phạm vi luật và số lời gọi gold vi phạm (chặn nhầm), trên train_ids (nơi khai thác) và val_ids.
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lifemate.agent import ASK_TOOL, FUTURE_TIME_PARAMS, SAVE_KEYWORD, SAVE_TOOLS  # noqa: E402

SPLITS = Path(__file__).parent / "splits"


def read_ids(path):
    return [line.strip() for line in open(path) if line.strip()]


def said_words(sample):
    turns = [sample["audio_text"]] + [t.get("audio_text") or "" for t in sample.get("history") or [] if t.get("role") == "user"]
    return set(re.findall(r"\w+", unicodedata.normalize("NFC", " ".join(turns)).lower()))


def count(ids, samples, specs):
    c = Counter()
    for sid in ids:
        sample = samples[sid]
        now = datetime.fromisoformat(sample["context"]["current_time"])
        history = sample.get("history") or []
        called = set()
        for call in sample["label"]["tool_calls"]:
            name, args = call["name"], call.get("arguments") or {}
            for key, value in args.items():
                if (name, key) in FUTURE_TIME_PARAMS:
                    c["thời gian: số tham số"] += 1
                    c["thời gian: vi phạm"] += datetime.fromisoformat(value) < now
            if name in SAVE_TOOLS:
                c["lưu: số lệnh"] += 1
                c["lưu: vi phạm"] += SAVE_KEYWORD not in said_words(sample)
            if name == ASK_TOOL:
                props = specs[args["tool_name"]]["parameters"].get("properties", {})
                c["hỏi: số lời"] += 1
                c["hỏi: tham số không có trong schema"] += any(p not in props for p in args.get("params", []))
                refs = [props[p]["x-ref"].split(".")[0] for p in args.get("params", []) if "x-ref" in props.get(p, {})]
                if refs and not history:
                    c["hỏi ID, không có lịch sử: số lời"] += 1
                    c["hỏi ID, không có lịch sử: chưa đọc app nguồn"] += any(app not in called for app in refs)
            called.add(name.split(".")[0])
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    split = Path(args.root) / "train"
    samples = {r["id"]: r for r in map(json.loads, open(split / "train.jsonl", encoding="utf-8"))}
    catalog = json.load(open(split / "train_tools_catalog.json", encoding="utf-8"))
    specs = {t["name"]: t for app in catalog["apps"] for t in app["tools"]}
    for label, path in (("train_ids", SPLITS / "train_ids.txt"), ("val_ids", SPLITS / "val_ids.txt")):
        print(label)
        for key, value in sorted(count(read_ids(path), samples, specs).items()):
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
