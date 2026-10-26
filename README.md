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

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `scripts/` | Script chạy và nộp bài |
| `analysis/` | Phân tích và chấm local trên train (không import vào code suy luận) |
| `outputs/` | File nộp, log (không commit) |
