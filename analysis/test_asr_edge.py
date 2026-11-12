"""Thử lifemate.asr.transcribe với audio bất thường, dựng từ audio của train_ids (không dùng val hay test, luật 4).

    LIFEMATE_ASR_MODEL=<thư mục mô hình ASR> uv run python analysis/test_asr_edge.py --data ../data/lifemate/train+public_test/train

Trong image (thư mục làm việc /app, gắn thư mục chứa train/ vào /data:ro):

    docker run --rm --network none --gpus all -v <thư mục chứa train/>:/data:ro lifemate:<tag> \
        python analysis/test_asr_edge.py --data /data/train

Train chỉ có wav 16 kHz mono dài 1–22 giây, nên các nhánh audio dài hơn 30 giây, đổi tần số lấy mẫu, stereo chưa từng chạy
trên dữ liệu thật. Script dựng từng ca từ audio train, gọi đúng transcribe như scripts/predict.py, và in bảng: có lỗi không,
số giây, WER so với câu gốc (ca dài) hoặc so với transcript của chính file gốc (ca đổi định dạng). Script đo trong analysis/,
không import vào code suy luận (luật 1). Thoát mã 1 nếu có ca lỗi hoặc ca vượt ngưỡng.
"""
import argparse
import json
import sys
import tempfile
import time
import traceback
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

SR = 16_000
LONG_WER_MAX = 0.25    # ca ghép dài: WER so với câu gốc (mô hình trên val: 12%)
FORMAT_WER_MAX = 0.15  # ca đổi định dạng: WER so với transcript của file gốc


def norm(s: str) -> list[str]:
    s = unicodedata.normalize("NFC", s).lower()
    return "".join(" " if unicodedata.category(c).startswith("P") else c for c in s).split()


def wer(ref: str, hyp: str) -> float:
    """Khoảng cách sửa theo từ chia số từ của câu gốc (không cần jiwer, để chạy được trong image)."""
    r, h = norm(ref), norm(hyp)
    if not r:
        return float(bool(h))
    row = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, row[0] = row[0], i
        for j, hw in enumerate(h, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (rw != hw))
    return row[-1] / len(r)


def resample(audio: np.ndarray, sr_to: int) -> np.ndarray:
    n = round(len(audio) * sr_to / SR)
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="thư mục split train (chứa train.jsonl và audio/)")
    ap.add_argument("--ids", default=str(REPO / "analysis/splits/train_ids.txt"))
    ap.add_argument("--out", help="ghi kết quả từng ca ra file JSON")
    args = ap.parse_args()
    data = Path(args.data)
    if "test" in data.name:
        sys.exit("Chỉ dựng ca thử từ train (luật 4).")

    from lifemate.asr import transcribe

    wanted = {line.strip() for line in open(args.ids) if line.strip()}
    items = [json.loads(line) for line in open(data / "train.jsonl", encoding="utf-8") if line.strip()]
    items = [it for it in items if it["id"] in wanted]
    # Câu lượt cuối của các mẫu đầu train_ids, theo thứ tự file: cố định, không ngẫu nhiên
    utts = [(str(data / it["audio"]), it["audio_text"]) for it in items[:60]]
    many = max(items, key=lambda it: sum(1 for t in it.get("history", []) if t.get("audio")))
    many_paths = [str(data / t["audio"]) for t in many.get("history", []) if t.get("audio")] + [str(data / many["audio"])]

    tmp = Path(tempfile.mkdtemp(prefix="asr_edge_"))
    base_path, base_ref = utts[0]
    base, sr0 = sf.read(base_path, dtype="float32")
    assert sr0 == SR and base.ndim == 1
    cases = []  # (tên, danh sách file, câu gốc để tính WER hoặc None, ngưỡng WER, so với gì)

    def add(name, audio, sr=SR, ref=None, limit=None, against="", fmt="wav", subtype="PCM_16"):
        path = tmp / f"{name}.{fmt}"
        sf.write(path, audio, sr, subtype=subtype)
        cases.append((name, [str(path)], ref, limit, against))

    gap = np.zeros(int(0.3 * SR), dtype=np.float32)
    for target in (35, 60, 120):
        parts, refs, total = [], [], 0.0
        for path, text in utts:
            a, _ = sf.read(path, dtype="float32")
            parts += [a, gap]
            refs.append(text)
            total += (len(a) + len(gap)) / SR
            if total >= target:
                break
        add(f"dài {target} s (ghép {len(refs)} câu)", np.concatenate(parts), ref=" ".join(refs), limit=LONG_WER_MAX, against="câu gốc")

    cases.append(("file gốc (mốc so sánh)", [base_path], base_ref, None, "câu gốc"))
    add("cắt còn 0,1 s", base[: int(0.1 * SR)])
    add("cắt còn 0,5 s", base[: int(0.5 * SR)])
    add("3 s im lặng", np.zeros(3 * SR, dtype=np.float32))
    add("3 s nhiễu trắng", (0.1 * np.random.default_rng(2026).standard_normal(3 * SR)).astype(np.float32))
    fmt_cases = [
        ("8 kHz", dict(audio=resample(base, 8000), sr=8000)),
        ("44,1 kHz", dict(audio=resample(base, 44100), sr=44100)),
        ("48 kHz", dict(audio=resample(base, 48000), sr=48000)),
        ("stereo", dict(audio=np.stack([base, base], axis=1))),
        ("PCM int24", dict(audio=base, subtype="PCM_24")),
        ("float32", dict(audio=base, subtype="FLOAT")),
        ("flac", dict(audio=base, fmt="flac")),
        ("rất nhỏ (x 0,01)", dict(audio=base * 0.01, subtype="FLOAT")),
        ("bị clip (x 20)", dict(audio=np.clip(base * 20, -1, 1))),
    ]
    first_fmt = len(cases)
    for name, kw in fmt_cases:
        add(name, ref="<gốc>", limit=FORMAT_WER_MAX, against="transcript file gốc", **kw)
    cases.append((f"{len(many_paths)} file một lần gọi (mẫu {many['id']})", many_paths, None, None, ""))
    cases.append((f"{2 * len(many_paths)} file một lần gọi", many_paths * 2, None, None, ""))

    transcribe([base_path])  # nạp mô hình trước, không tính vào thời gian từng ca
    rows, base_hyp, bad = [], "", 0
    for i, (name, paths, ref, limit, against) in enumerate(cases):
        seconds_audio = sum(sf.info(p).duration for p in paths)
        start = time.monotonic()
        try:
            texts = transcribe(paths)
            error = None if len(texts) == len(paths) else f"trả {len(texts)} kết quả cho {len(paths)} file"
        except Exception:
            texts, error = [], traceback.format_exc().strip().splitlines()[-1]
            print(f"[{name}] lỗi:\n{traceback.format_exc()}", file=sys.stderr)
        took = time.monotonic() - start
        hyp = " ".join(texts) if len(paths) == 1 else ""
        if name.startswith("file gốc"):
            base_hyp = hyp
        if ref == "<gốc>":
            ref = base_hyp
        w = wer(ref, hyp) if ref is not None and error is None else None
        over = w is not None and limit is not None and w > limit
        bad += bool(error) or over
        rows.append({"case": name, "files": len(paths), "audio_s": round(seconds_audio, 1), "s": round(took, 2), "error": error,
                     "wer": None if w is None else round(w, 3), "against": against, "over_limit": over,
                     "text": hyp if len(paths) == 1 else f"{sum(bool(t) for t in texts)}/{len(paths)} file có chữ"})

    print("| Ca | Số file | Audio (s) | Thời gian (s) | Lỗi | WER | So với | Transcript (rút gọn) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        w = "" if r["wer"] is None else f"{100 * r['wer']:.1f}%" + (" (vượt ngưỡng)" if r["over_limit"] else "")
        text = r["text"] if len(r["text"]) <= 90 else r["text"][:40] + " … " + r["text"][-45:]
        print(f"| {r['case']} | {r['files']} | {r['audio_s']} | {r['s']} | {r['error'] or 'không'} | {w} | {r['against']} | {text} |")
    print(f"\n{len(rows)} ca, {bad} ca lỗi hoặc vượt ngưỡng (ca dài: WER ≤ {LONG_WER_MAX:.0%} so với câu gốc; "
          f"ca đổi định dạng: WER ≤ {FORMAT_WER_MAX:.0%} so với transcript của file gốc).")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
