"""Đo WER/CER của lifemate.asr.transcribe trên tập validation (chỉ dùng mẫu train).

    uv run python analysis/eval_asr.py --root ../data/lifemate/train+public_test
    uv run python analysis/eval_asr.py --root ../data/lifemate/train+public_test \
        --model openai/whisper-large-v3-turbo --out outputs/val_transcripts_turbo.jsonl

Mỗi mẫu gọi transcribe đúng như scripts/predict.py: audio các lượt user trong lịch sử + audio lượt cuối, một lần gọi.
audio_text chỉ dùng ở đây để làm câu gốc, không bao giờ đi vào lifemate/asr.py (luật 4: chỉ học/đo trên train).
Không đọc gì trong <split>_environment/ (luật 1).

Ghi ra (thư mục outputs/ không lên git):
- --out: mỗi dòng {"id", "transcript": lượt cuối, "history": [transcript các lượt user có audio trong lịch sử, theo thứ tự]}
- <out>_details.jsonl: từng câu kèm câu gốc (và gợi ý từ vựng nếu có), để xem lỗi trên máy mình
--vocab: gợi ý từ vựng dựng bằng lifemate.asr.build_vocab từ chính input của mẫu (context, tool_results của lịch sử),
giống cách predict.py sẽ truyền vào; --vocab-apps thêm tên app đã cài.

Hai cách chuẩn hóa trước khi so:
  (a) chữ thường + NFC + bỏ dấu câu
  (b) như (a) và đổi mọi chữ số sang cách đọc tiếng Việt ở cả hai bên ("25 độ" -> "hai mươi năm độ"),
      gộp các biến thể cách đọc (ngàn/nghìn, linh/lẻ, mươi mốt/tư/lăm, tỉ/tỷ)
"""
import argparse
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
SCALES = ["", "nghìn", "triệu", "tỷ"]


def _under_1000(n: int, full: bool) -> list[str]:
    """Đọc 0..999; full=True khi đứng sau một nhóm lớn hơn (vd. 'không trăm lẻ năm')."""
    h, t, u = n // 100, n // 10 % 10, n % 10
    words = [DIGITS[h], "trăm"] if h or full else []
    if t == 0:
        if u:
            words += (["lẻ"] if words else []) + [DIGITS[u]]
    elif t == 1:
        words += ["mười"] + ([DIGITS[u]] if u else [])
    else:
        words += [DIGITS[t], "mươi"] + ([DIGITS[u]] if u else [])
    return words


def number_words(digits: str) -> str:
    # Số điện thoại, mã số (có số 0 đầu hoặc quá dài): đọc từng chữ số
    if (len(digits) > 1 and digits[0] == "0") or len(digits) > 12:
        return " ".join(DIGITS[int(d)] for d in digits)
    n = int(digits)
    if n == 0:
        return "không"
    groups = []
    while n:
        groups.append(n % 1000)
        n //= 1000
    words = []
    for i in range(len(groups) - 1, -1, -1):
        if groups[i]:
            words += _under_1000(groups[i], full=bool(words)) + ([SCALES[i]] if SCALES[i] else [])
    return " ".join(words)


def _spell_numbers(s: str) -> str:
    s = re.sub(r"\d{1,3}(?:\.\d{3})+(?!\d)", lambda m: m.group().replace(".", ""), s)  # 500.000 -> 500000
    s = re.sub(r"(\d{1,2})\s*(?:h|:)\s*(\d{2})\b", r"\1 giờ \2", s)  # 8:30, 8h30
    s = re.sub(r"(\d{1,2})h\b", r"\1 giờ", s)  # 8h
    s = re.sub(r"(\d+),(\d+)", r"\1 phẩy \2", s)  # 2,5
    s = re.sub(r"(\d)\s*%", r"\1 phần trăm", s)
    s = re.sub(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])", " ", s)  # vtv3 -> vtv 3, ron95 -> ron 95
    return re.sub(r"\d+", lambda m: f" {number_words(m.group())} ", s)


VARIANTS = [
    (r"\bngàn\b", "nghìn"), (r"\blinh\b", "lẻ"), (r"\btỉ\b", "tỷ"), (r"\blăm\b", "năm"), (r"\brưởi\b", "rưỡi"),
    (r"\bmươi mốt\b", "mươi một"), (r"\bmươi tư\b", "mươi bốn"),
]


def normalize(s: str, numbers: bool) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    if numbers:
        s = _spell_numbers(s)
    s = "".join(" " if unicodedata.category(c).startswith("P") else c for c in s)
    s = " ".join(s.split())
    if numbers:
        for pattern, repl in VARIANTS:
            s = re.sub(pattern, repl, s)
    return s


def scores(pairs: list[tuple[str, str]]) -> dict:
    import jiwer

    pairs = [(r, h) for r, h in pairs if r]  # jiwer không nhận câu gốc rỗng
    refs, hyps = [r for r, _ in pairs], [h for _, h in pairs]
    return {"n": len(pairs), "wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps),
            "exact": sum(r == h for r, h in pairs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="thư mục gói dữ liệu (chứa train/)")
    ap.add_argument("--ids", default=str(REPO / "analysis/splits/val_ids.txt"))
    ap.add_argument("--model", help="đặt LIFEMATE_ASR_MODEL (mặc định theo lifemate/asr.py)")
    ap.add_argument("--out", default="outputs/val_transcripts.jsonl")
    ap.add_argument("--vocab", action="store_true", help="gợi ý từ vựng từ input của mẫu (asr.build_vocab)")
    ap.add_argument("--vocab-apps", action="store_true", help="thêm tên app đã cài (name_vi trong catalog) vào gợi ý")
    args = ap.parse_args()
    if args.model:
        os.environ["LIFEMATE_ASR_MODEL"] = args.model
    from lifemate import asr

    split_dir = Path(args.root) / "train"
    wanted = [line.strip() for line in open(args.ids) if line.strip()]
    by_id = {}
    for line in open(split_dir / "train.jsonl", encoding="utf-8"):
        item = json.loads(line)
        if item["id"] in wanted:
            by_id[item["id"]] = item
    items = [by_id[i] for i in wanted]
    catalog = json.load(open(split_dir / "train_tools_catalog.json", encoding="utf-8")) if args.vocab_apps else None

    t0 = time.monotonic()
    asr.transcribe([str(split_dir / items[0]["audio"])])  # nạp mô hình trước, không tính vào thời gian mỗi mẫu
    load_time = time.monotonic() - t0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    details_path = out.with_name(out.stem + "_details.jsonl")
    times, n_files, final_pairs, all_pairs = [], 0, [], []
    with open(out, "w", encoding="utf-8") as fout, open(details_path, "w", encoding="utf-8") as fdet:
        for k, item in enumerate(items, 1):
            turns = [t for t in item.get("history", []) if t.get("role") == "user" and t.get("audio")]
            paths = [str(split_dir / t["audio"]) for t in turns] + [str(split_dir / item["audio"])]
            refs = [t["audio_text"] for t in turns] + [item["audio_text"]]
            vocab = asr.build_vocab(item["context"], item.get("history", []), catalog) if args.vocab else None
            start = time.monotonic()
            hyps = asr.transcribe(paths, vocab=vocab)
            times.append(time.monotonic() - start)
            n_files += len(paths)
            fout.write(json.dumps({"id": item["id"], "transcript": hyps[-1], "history": hyps[:-1]}, ensure_ascii=False) + "\n")
            for j, (path, ref, hyp) in enumerate(zip(paths, refs, hyps)):
                is_final = j == len(paths) - 1
                fdet.write(json.dumps({"id": item["id"], "audio": Path(path).name, "final": is_final, "ref": ref, "hyp": hyp,
                                       "vocab": vocab}, ensure_ascii=False) + "\n")
                all_pairs.append((ref, hyp))
                if is_final:
                    final_pairs.append((ref, hyp))
            if k % 50 == 0:
                print(f"  {k}/{len(items)} mẫu, TB {sum(times) / len(times):.2f}s/mẫu", flush=True)

    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"\nMô hình {asr.MODEL} | {asr.DTYPE} | lô {asr.BATCH_SIZE} | chuẩn hóa số {'bật' if asr.NORMALIZE else 'tắt'} | "
          f"gợi ý từ vựng {'tắt' if not args.vocab else 'có tên app' if args.vocab_apps else 'không tên app'} | {gpu}")
    print(f"{len(items)} mẫu, {n_files} file audio | nạp mô hình {load_time:.1f}s | "
          f"thời gian/mẫu TB {sum(times) / len(times):.2f}s, chậm nhất {max(times):.2f}s | "
          f"TB {sum(times) / n_files:.2f}s/file")
    print(f"{'chuẩn hóa':<26}{'phạm vi':<12}{'số câu':>7}{'WER':>9}{'CER':>9}{'đúng nguyên văn':>18}")
    for label, numbers in (("(a) thường+NFC+bỏ dấu câu", False), ("(b) (a) + đọc số", True)):
        for scope, pairs in (("lượt cuối", final_pairs), ("mọi lượt", all_pairs)):
            s = scores([(normalize(r, numbers), normalize(h, numbers)) for r, h in pairs])
            print(f"{label:<26}{scope:<12}{s['n']:>7}{s['wer']:>9.1%}{s['cer']:>9.1%}{s['exact']:>11}/{s['n']}")
    print(f"-> {out} | chi tiết từng câu: {details_path}")


if __name__ == "__main__":
    main()
