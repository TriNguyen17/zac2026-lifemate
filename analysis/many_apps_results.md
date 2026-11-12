# Kết quả analysis/run_many_apps.py

Nguyên văn đầu ra của `uv run python analysis/run_many_apps.py --table outputs/kaggle/<slug>`. Kaggle T4 (fp16), commit `798a8fb`, 20 mẫu val, transcript đúng (thời gian chưa gồm ASR). Cách đo: xem docstring của `analysis/run_many_apps.py`.

## Hạn 25 s (kernel `lifemate-t4-many-apps-tl25`)

LLM: /kaggle/input/datasets/phonlm/zac2026-agent-qwen3-4b-sft-v1/merged | hạn 25 s | 20 mẫu val | ngân sách prompt 12928 token | transcript đúng, thời gian chưa gồm ASR

| Mức app | Số app (không tính sys) | Bản | Lỗi | Không lời gọi | Dừng vì giờ | Vượt 30 s | Chậm nhất (s) | Bị bớt schema | Prompt lượt đầu trước bớt (max) | Prompt lượt đầu đưa vào mô hình (min–max) | Prompt + sinh (max) | Còn đủ app đáp án | Có đề xuất tool app thêm | Điểm | So với bản gốc | Tốt hơn / kém hơn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gốc | 4–14 | 20 | 0 | 0 | 3 | 0 | 23.5 | 0 | 6058 | 2859–6058 | 6429 | 20/20 | 0 | 57.33 | +0.00 | 0 / 0 |
| 25 + sys | 25–25 | 20 | 0 | 20 | 20 | 0 | 0.7 | 0 | 10873 | 0–0 | 0 | 20/20 | 0 | 0.00 | -57.33 | 0 / 14 |
| 34 + sys | 34–34 | 20 | 0 | 12 | 16 | 0 | 21.6 | 8 | 13597 | 5368–5880 | 6387 | 20/20 | 0 | 13.33 | -44.00 | 1 / 12 |
| 40 + sys | 40–40 | 20 | 0 | 2 | 11 | 0 | 23.5 | 20 | 15380 | 5113–6026 | 6373 | 17/20 | 1 | 21.50 | -35.83 | 1 / 10 |
| 46 (cả catalog) | 45–45 | 20 | 0 | 3 | 9 | 0 | 23.6 | 20 | 16465 | 5431–6061 | 6314 | 16/20 | 3 | 21.50 | -35.83 | 1 / 10 |

“Không lời gọi” gồm cả mẫu mà đáp án cũng rỗng. “Còn đủ app đáp án” chỉ tính mẫu có đáp án khác rỗng; bản không bị bớt schema thì luôn đủ. Điểm của bản thêm app chỉ để so với bản gốc (state của env không có app thêm vào).

## Hạn 75 s (kernel `lifemate-t4-many-apps-tl75`)

LLM: /kaggle/input/datasets/phonlm/zac2026-agent-qwen3-4b-sft-v1/merged | hạn 75 s | 20 mẫu val | ngân sách prompt 12928 token | transcript đúng, thời gian chưa gồm ASR

| Mức app | Số app (không tính sys) | Bản | Lỗi | Không lời gọi | Dừng vì giờ | Vượt 30 s | Chậm nhất (s) | Bị bớt schema | Prompt lượt đầu trước bớt (max) | Prompt lượt đầu đưa vào mô hình (min–max) | Prompt + sinh (max) | Còn đủ app đáp án | Có đề xuất tool app thêm | Điểm | So với bản gốc | Tốt hơn / kém hơn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gốc | 4–14 | 20 | 0 | 0 | 0 | 0 | 25.5 | 0 | 6425 | 2859–6425 | 7025 | 20/20 | 0 | 62.33 | +0.00 | 0 / 0 |
| 25 + sys | 25–25 | 20 | 0 | 0 | 0 | 20 | 65.2 | 0 | 11780 | 8695–11780 | 12296 | 20/20 | 0 | 64.95 | +2.62 | 1 / 1 |
| 34 + sys | 34–34 | 20 | 0 | 5 | 9 | 15 | 72.8 | 8 | 13597 | 11484–12452 | 12857 | 20/20 | 1 | 22.33 | -40.00 | 1 / 11 |
| 40 + sys | 40–40 | 20 | 0 | 0 | 8 | 20 | 72.9 | 20 | 15380 | 11366–12366 | 12682 | 20/20 | 2 | 29.83 | -32.50 | 1 / 9 |
| 46 (cả catalog) | 45–45 | 20 | 0 | 1 | 11 | 20 | 72.9 | 20 | 16465 | 11637–12773 | 13089 | 20/20 | 2 | 27.33 | -35.00 | 1 / 10 |

“Không lời gọi” gồm cả mẫu mà đáp án cũng rỗng. “Còn đủ app đáp án” chỉ tính mẫu có đáp án khác rỗng; bản không bị bớt schema thì luôn đủ. Điểm của bản thêm app chỉ để so với bản gốc (state của env không có app thêm vào).

## Hạn 120 s (kernel `lifemate-t4-many-apps-tl120`, ba mức 34 / 40 / 46 app)

Kernel của Phong (`phonlm`), cùng commit `798a8fb`, chạy với `--time-limit 120 --levels 34,40,46`. Claude bên Trí tải kết quả và lập bảng ngày 13/11.

LLM: /kaggle/input/datasets/phonlm/zac2026-agent-qwen3-4b-sft-v1/merged | hạn 120 s | 20 mẫu val | ngân sách prompt 12928 token | transcript đúng, thời gian chưa gồm ASR

| Mức app | Số app (không tính sys) | Bản | Lỗi | Không lời gọi | Dừng vì giờ | Vượt 30 s | Chậm nhất (s) | Bị bớt schema | Prompt lượt đầu trước bớt (max) | Prompt lượt đầu đưa vào mô hình (min–max) | Prompt + sinh (max) | Còn đủ app đáp án | Có đề xuất tool app thêm | Điểm | So với bản gốc | Tốt hơn / kém hơn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gốc | 4–14 | 20 | 0 | 0 | 0 | 0 | 25.3 | 0 | 6425 | 2859–6425 | 7025 | 20/20 | 0 | 62.33 | +0.00 | 0 / 0 |
| 34 + sys | 34–34 | 20 | 0 | 0 | 0 | 20 | 94.2 | 8 | 13597 | 12211–12909 | 14012 | 20/20 | 2 | 44.00 | -18.33 | 2 / 6 |
| 40 + sys | 40–40 | 20 | 0 | 0 | 0 | 20 | 86.9 | 20 | 15380 | 12510–12911 | 13632 | 20/20 | 1 | 39.08 | -23.25 | 3 / 9 |
| 46 (cả catalog) | 45–45 | 20 | 0 | 1 | 0 | 20 | 92.2 | 20 | 16465 | 12336–12925 | 13837 | 20/20 | 3 | 35.08 | -27.25 | 2 / 10 |

“Không lời gọi” gồm cả mẫu mà đáp án cũng rỗng. “Còn đủ app đáp án” chỉ tính mẫu có đáp án khác rỗng; bản không bị bớt schema thì luôn đủ. Điểm của bản thêm app chỉ để so với bản gốc (state của env không có app thêm vào).

Đọc bảng: ở hạn 120 s không bản nào dừng vì giờ, nên phần điểm còn thiếu so với bản gốc (18–27 điểm) không do T4 chậm mà do prompt dài 12.200–12.900 token với 34–46 app. Ở mức 25 app (8.700–11.800 token, bảng 75 s) mô hình không kém đi. Dữ liệu SFT có chuỗi tối đa 10.240 token và nhiều nhất 18 app, nên prompt dài hơn mức đó nằm ngoài những gì mô hình đã học. Mỗi mức chỉ 20 mẫu, sai số lớn.
