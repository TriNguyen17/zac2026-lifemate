"""Đo agent trên transcript gold (audio_text của train), không qua ASR. Chỉ chạy trên train/validation.

    D=../data/lifemate/train+public_test
    uv run python analysis/eval_agent_gold.py --data $D/train --ids analysis/splits/val_ids.txt --out outputs/val_gold.jsonl
    python3 analysis/scorer.py --root $D --submission outputs/val_gold.jsonl --ids analysis/splits/val_ids.txt

Giống scripts/predict.py (dùng lại locate_split, set_seed, model_input của nó), chỉ khác chỗ transcript lấy từ audio_text
thay vì transcribe(): lượt cuối = item["audio_text"], lượt user trong lịch sử = turn["audio_text"] ghi vào turn["transcript"].
audio_text chỉ xuất hiện trong file này, không bao giờ trong lifemate/agent.py hay predict.py (test không có trường này).
So điểm này với điểm của predict.py để biết lỗi nằm ở ASR hay agent (mục 5, quyết định 1 của Hồ sơ chiến lược).
Ghi thêm <out>.trace.jsonl: đầu ra LLM từng lượt (agent.TRACE) để phân tích lỗi.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.predict import locate_split, model_input, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="thư mục split train, vd. ../data/lifemate/train+public_test/train")
    ap.add_argument("--split", help="chỉ cần khi --data chứa nhiều split")
    ap.add_argument("--ids", help="chỉ chạy các id trong file này (vd. analysis/splits/val_ids.txt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N mẫu đầu để thử nhanh")
    ap.add_argument("--time-limit", type=float, default=25.0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    set_seed(args.seed)
    root, split = locate_split(Path(args.data), args.split)
    if "test" in split:
        sys.exit("Chỉ đo trên train/validation: test không có audio_text và không được dùng để tinh chỉnh (luật 4).")
    split_dir = root / split
    sys.path.insert(0, str(split_dir))  # zaic_tools của chính split này (luật 7)
    from zaic_tools import ToolEnv

    from lifemate import agent

    items = [json.loads(line) for line in open(split_dir / f"{split}.jsonl", encoding="utf-8") if line.strip()]
    if args.ids:
        wanted = {line.strip() for line in open(args.ids) if line.strip()}
        items = [it for it in items if it["id"] in wanted]
    if args.limit:
        items = items[: args.limit]
    catalog = json.load(open(split_dir / f"{split}_tools_catalog.json", encoding="utf-8"))

    load_start = time.monotonic()
    agent.warmup()
    load_time = time.monotonic() - load_start

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    times, errors = [], 0
    with open(out, "w", encoding="utf-8") as fout, open(out.with_suffix(".trace.jsonl"), "w", encoding="utf-8") as ftrace:
        for n, item in enumerate(items, 1):
            start = time.monotonic()
            env = ToolEnv(split, item["id"], root=root)  # đúng một ToolEnv cho mỗi mẫu
            agent.TRACE.clear()
            try:
                x = model_input(item)
                for turn, gold in zip(x["history"], item.get("history", [])):
                    if turn.get("role") == "user":
                        turn["transcript"] = gold.get("audio_text", "")
                agent.run_agent(item["audio_text"], x["context"], x["history"], env, start + args.time_limit, catalog)
            except Exception:
                errors += 1
                print(f"[{item['id']}] lỗi, vẫn ghi dòng với các lời gọi đã chạy:\n{traceback.format_exc()}", file=sys.stderr)
            row = {"id": item["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            times.append(time.monotonic() - start)
            ftrace.write(json.dumps({"id": item["id"], "s": round(times[-1], 2), "trace": agent.TRACE},
                                    ensure_ascii=False) + "\n")
            if n % 25 == 0:
                print(f"{n}/{len(items)} mẫu, TB {sum(times) / len(times):.2f}s/mẫu", file=sys.stderr)

    lost = sum(t > 30 for t in times)
    print(f"{len(items)} dòng -> {out} | split={split} | nạp mô hình {load_time:.1f}s | lỗi {errors} | "
          f"thời gian/mẫu TB {sum(times) / max(len(times), 1):.2f}s, chậm nhất {max(times, default=0):.2f}s, "
          f"vượt 30s (mất điểm) {lost}")


if __name__ == "__main__":
    main()
