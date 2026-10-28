# LifeMate — Zalo AI Challenge 2026

Giải pháp của đội cho đề LifeMate: ASR tiếng Việt → LLM gọi tool → `zaic_tools`, chạy offline trong Docker.

Dữ liệu: bộ dữ liệu LifeMate của Zalo AI Challenge 2026 (nguồn: challenge.zalo.ai). Dữ liệu không nằm trong repo này.

## Cài đặt

```bash
bash setup.sh asr     # Huy — Speech
bash setup.sh agent   # Phong — Agent
bash setup.sh infer   # Trí — Platform
```

Luật thi bắt buộc: xem `CLAUDE.md` (cũng là `AGENTS.md`).

## Chạy

```bash
D=../data/lifemate/train+public_test
python3 scripts/predict.py --data $D/public_test --out outputs/submission.jsonl          # file nộp public
python3 scripts/predict.py --data $D/train --ids analysis/splits/val_ids.txt --out outputs/val.jsonl
python3 analysis/scorer.py --root $D --submission outputs/val.jsonl --ids analysis/splits/val_ids.txt
```

Trong Docker chạy `python3 scripts/predict.py` (mặc định đọc `/data`, ghi `result/submission.jsonl`).
Pipeline: `lifemate/asr.py` (`transcribe`, Huy) → `lifemate/agent.py` (`run_agent`, Phong). ASR đã có (PhoWhisper-medium, PR #1); agent đang là khung không gọi tool.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `docs/` | Kế hoạch, giải thích đề, hướng dẫn nộp code (bản sao, chỉ đọc) |
| `lifemate/` | Code giải pháp: `asr.py` (Huy), `agent.py` (Phong) |
| `scripts/` | Script chạy và nộp bài (`predict.py`, Trí) |
| `analysis/` | Phân tích và chấm local trên train (không import vào code suy luận) |
| `outputs/` | File nộp, log (không commit) |
