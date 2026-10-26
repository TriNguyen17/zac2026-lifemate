# analysis/

Code phân tích và chấm điểm local trên **train**. Thư mục duy nhất được đọc nhãn train và replay lời gọi trong ToolEnv.

Không bao giờ import code trong thư mục này vào code suy luận (luật 1, mục 0 của Hồ sơ chiến lược).

## Bộ chấm local

```bash
D=../data/lifemate/train+public_test
python3 analysis/scorer.py --root $D --submission outputs/x.jsonl --ids analysis/splits/val_ids.txt --report outputs/report.jsonl
```

Chấm giống BTC: replay `tool_calls` của file nộp, so hash với đáp án, rồi tính F1 trên call (token-F1 > 0,6 cho tham số fuzzy).
`--report` ghi điểm và lý do từng mẫu để phân tích lỗi mỗi tối. Kiểm tra bộ chấm: `python3 analysis/test_scorer.py`.

| File nộp (train) | Điểm |
|---|---|
| Đáp án train (`make_gold_submission.py`) | 100,00 |
| Không gọi tool (`scripts/make_empty_submission.py --split train`) | 7,18 (toàn train) · 6,00 (val) |

Giả định chưa được BTC xác nhận: token-F1 cắt từ theo khoảng trắng.

## Phân tích lỗi mỗi tối

```bash
python3 analysis/error_report.py --root $D --submission outputs/val.jsonl --ids analysis/splits/val_ids.txt \
    [--transcripts outputs/val_transcripts.jsonl] --top 20
```

Ghi `outputs/errors_<ngày>.md`: đếm loại lỗi, rồi 20 mẫu mất nhiều điểm nhất (lỗi làm sai state lên trước) kèm câu gốc,
transcript ASR (nếu có file `{id, transcript}`), đáp án, lời gọi đã nộp và nhãn gợi ý. Cả đội điền dòng “Nguyên nhân”.

## Bảng theo dõi lần chạy (`analysis/runs.csv`)

```bash
python3 analysis/log_run.py --root $D --submission outputs/val.jsonl --desc "mô tả thay đổi" \
    [--public 12.34] [--time-avg 8.1 --time-max 17.5] [--note "..."] [--commit abc1234]
```

Mỗi dòng: thời điểm (GMT+7), commit, mô tả, điểm val / seen / unseen, điểm public, thời gian mỗi mẫu. Ghi một dòng cho
mỗi lần nộp public hoặc mỗi thay đổi đáng kể; commit file `runs.csv` để cả đội cùng xem.

## Tập validation (`analysis/splits/`)

Tạo bằng `python3 analysis/make_split.py --root $D` (seed 2026, chạy lại ra đúng các file này).

| File | Số mẫu | Ý nghĩa |
|---|---|---|
| `train_ids.txt` | 1.245 | Dùng để train |
| `val_ids.txt` | 300 | Validation, báo điểm chính |
| `val_seen_ids.txt` | 181 | Phần validation với app đã học |
| `val_unseen_ids.txt` | 119 | Phần validation với 4 app giữ riêng (`holdout_apps.txt`), giả lập app mới ở private test |

Không dùng mẫu validation để train. Báo cả ba điểm (val, seen, unseen) cho mỗi lần thử.
