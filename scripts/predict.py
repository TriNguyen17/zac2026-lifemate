"""Chạy giải pháp trên toàn bộ một split và ghi file nộp. Đây cũng là lệnh chạy trong Docker.

    python3 scripts/predict.py                                   # mặc định: đọc /data, ghi result/submission.jsonl
    python3 scripts/predict.py --data ../data/lifemate/train+public_test/public_test --out outputs/submission.jsonl
    python3 scripts/predict.py --data ../data/lifemate/train+public_test/train --ids analysis/splits/val_ids.txt --out outputs/val.jsonl

Bám theo mục 0 của Hồ sơ chiến lược:
- Luật 11: --data có thể là thư mục split (chứa <split>_tools_catalog.json) hoặc thư mục cha của nó; tên split tự nhận
  từ file catalog, không đọc gì trong <split>_environment/.
- Luật 7: nạp zaic_tools từ chính thư mục split đó.
- Luật 2, 3: mỗi mẫu đúng một ToolEnv; dòng nộp lấy nguyên env.get_tool_calls() và env.get_state_hash().
- Luật 9: mỗi mẫu có hạn chót (mặc định 25 giây) và được bọc try/except; lỗi hay hết giờ vẫn ghi đủ một dòng.
- Luật 4: chỉ đưa id, audio, context, history (đã bỏ audio_text) vào pipeline; không bao giờ đưa label.

Mã thoát: 0 khi chạy bình thường (kể cả khi vài mẫu lỗi). 1 khi LLM không nạp được hoặc mọi mẫu đều lỗi: file kết quả vẫn
ghi đủ dòng trước khi thoát, nhưng nó gần như rỗng, nên phải báo lỗi để người chạy (vd. Test Solution của BTC) thấy log.
"""
import argparse
import json
import os
import random
import sys
import tempfile
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def locate_split(data: Path, split: str | None = None) -> tuple[Path, str]:
    """Trả (root, split) sao cho ToolEnv tìm được <root>/<split>/<split>_environment/<id>/state.json."""
    if split:
        return (data.parent, split) if data.name == split else (data, split)
    catalogs = sorted(data.glob("*_tools_catalog.json"))
    if catalogs:  # data chính là thư mục split
        split = catalogs[0].name.removesuffix("_tools_catalog.json")
        if data.name == split:
            return data.parent, split
        link_root = Path(tempfile.mkdtemp(prefix="zroot_"))
        os.symlink(data.resolve(), link_root / split)
        return link_root, split
    catalogs = sorted(data.glob("*/*_tools_catalog.json"))
    if len(catalogs) != 1:
        raise SystemExit(f"Không tìm thấy đúng một *_tools_catalog.json trong {data} (thấy {len(catalogs)}); dùng --split để chọn")
    split = catalogs[0].name.removesuffix("_tools_catalog.json")
    return data, split


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def model_input(item: dict) -> dict:
    """Chỉ giữ những gì tập test cũng có: không label, không audio_text."""
    history = [{k: v for k, v in turn.items() if k != "audio_text"} for turn in item.get("history", [])]
    return {"id": item["id"], "audio": item["audio"], "context": item["context"], "history": history}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data")
    ap.add_argument("--out", default="result/submission.jsonl")
    ap.add_argument("--split", help="chỉ cần khi --data chứa nhiều split (vd. thư mục gói dữ liệu có cả train và public_test)")
    ap.add_argument("--ids", help="chỉ chạy các id trong file này (vd. analysis/splits/val_ids.txt)")
    ap.add_argument("--time-limit", type=float, default=25.0, help="giây cho mỗi mẫu; BTC cho tối đa 30")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    set_seed(args.seed)
    root, split = locate_split(Path(args.data), args.split)
    split_dir = root / split
    sys.path.insert(0, str(split_dir))
    from zaic_tools import ToolEnv

    from lifemate import agent
    from lifemate.agent import run_agent
    from lifemate.asr import build_vocab, transcribe

    items = [json.loads(line) for line in open(split_dir / f"{split}.jsonl", encoding="utf-8") if line.strip()]
    if args.ids:
        wanted = {line.strip() for line in open(args.ids) if line.strip()}
        items = [it for it in items if it["id"] in wanted]
    # Catalog tool của split: file công khai cạnh <split>.jsonl, không thuộc <split>_environment/ (luật 1)
    catalog = json.load(open(split_dir / f"{split}_tools_catalog.json", encoding="utf-8"))

    # Nạp mô hình trước vòng lặp để thời gian nạp không bị tính vào mẫu đầu tiên (luật 9).
    # ASR: chạy thử một file audio; agent: gọi agent.warmup() nếu Phong có viết hàm đó (vd. nạp LLM/vLLM).
    load_start = time.monotonic()
    for name, warm in (("ASR", lambda: transcribe([str(split_dir / items[0]["audio"])]) if items else None),
                       ("agent", getattr(agent, "warmup", None))):
        if warm is None:
            continue
        try:
            warm()
        except Exception:
            print(f"Nạp trước {name} lỗi, sẽ nạp lại ở mẫu đầu tiên:\n{traceback.format_exc()}", file=sys.stderr)
    load_time = time.monotonic() - load_start

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    times, errors = [], 0
    with open(out, "w", encoding="utf-8") as fout:
        for item in items:
            start = time.monotonic()
            deadline = start + args.time_limit
            try:
                env = ToolEnv(split, item["id"], root=root)  # đúng một ToolEnv cho mỗi mẫu
            except Exception:
                # Không tạo được môi trường (vd. thiếu state.json): mẫu này 0 điểm, nhưng các mẫu sau vẫn chạy (luật 9)
                errors += 1
                print(f"[{item['id']}] không tạo được ToolEnv, ghi dòng rỗng:\n{traceback.format_exc()}", file=sys.stderr)
                fout.write(json.dumps({"id": item["id"], "tool_calls": [], "state_hash": ""}, ensure_ascii=False) + "\n")
                fout.flush()
                times.append(time.monotonic() - start)
                continue
            try:
                x = model_input(item)
                user_audio = [t["audio"] for t in x["history"] if t.get("role") == "user" and t.get("audio")]
                # LIFEMATE_ASR_VOCAB=1: gợi ý từ vựng cho ASR, chỉ lấy từ input của mẫu (hồ sơ, tool_results của lịch sử)
                vocab = build_vocab(x["context"], x["history"]) if os.environ.get("LIFEMATE_ASR_VOCAB") == "1" else None
                texts = transcribe([str(split_dir / p) for p in user_audio + [x["audio"]]], vocab=vocab)
                for turn, text in zip([t for t in x["history"] if t.get("role") == "user" and t.get("audio")], texts):
                    turn["transcript"] = text
                run_agent(texts[-1], x["context"], x["history"], env, deadline, catalog)
            except Exception:
                errors += 1
                print(f"[{item['id']}] lỗi, vẫn ghi dòng với các lời gọi đã chạy:\n{traceback.format_exc()}", file=sys.stderr)
            row = {"id": item["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            times.append(time.monotonic() - start)

    slow = sum(t > args.time_limit for t in times)
    lost = sum(t > 30 for t in times)  # BTC cho 0 điểm khi một mẫu vượt 30 giây
    print(f"{len(items)} dòng -> {out} | split={split} | nạp mô hình {load_time:.1f}s | lỗi {errors} | "
          f"thời gian/mẫu TB {sum(times) / max(len(times), 1):.2f}s, chậm nhất {max(times, default=0):.2f}s, "
          f"vượt {args.time_limit:g}s {slow}, vượt 30s (mất điểm) {lost}")

    # File đã ghi đủ dòng (luật 9). Nếu LLM không nạp được hoặc mọi mẫu đều lỗi thì file gần như rỗng dù đúng định dạng:
    # thoát với mã lỗi để lần chạy không bị coi là thành công.
    llm_error = getattr(agent, "_LLM_ERROR", None)
    if llm_error is not None or (items and errors == len(items)):
        reason = f"LLM không nạp được: {llm_error!r}" if llm_error is not None else "mọi mẫu đều lỗi"
        print(f"LỖI NGHIÊM TRỌNG: {reason}. File {out} đã ghi đủ {len(items)} dòng nhưng không dùng được; xem log ở trên.",
              file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
