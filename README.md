# LifeMate — Zalo AI Challenge 2026

Giải pháp của đội cho đề LifeMate: giọng nói tiếng Việt → ASR → LLM gọi tool trong `zaic_tools`, chạy offline trong Docker trên
một GPU.

Dữ liệu: bộ dữ liệu LifeMate của Zalo AI Challenge 2026 (nguồn: **challenge.zalo.ai**, điều 4.1 thể lệ). Dữ liệu và trọng số mô
hình không nằm trong repo này.

## Kết quả (05/11/2026, bản cuối: ASR 2 epoch + SFT v1 + luật chặn)

| | Điểm |
|---|---|
| Validation local, 300 mẫu (181 app đã thấy / 119 app chưa thấy), cả pipeline, Kaggle T4, 75 giây/mẫu | 50,86 (55,21 / 44,23) |
| Public test (lần nộp 4) | 45,65 |

SFT v0 được 47,06 ở public, 50,76 (59,03 / 38,18) ở val. Đội vẫn chọn v1 + luật chặn vì nhóm app chưa thấy hơn 6 điểm,
mà private test có app mới. Mọi lần đo ở `analysis/runs.csv`.

## Cách hoạt động

1. **ASR** (`lifemate/asr.py`): PhoWhisper-medium đã gộp LoRA, fp16, greedy (`num_beams=1`, `do_sample=False`,
   `temperature=0`). Nhận dạng audio lượt cuối và audio các lượt user trong lịch sử trong một lần gọi.
2. **Agent** (`lifemate/agent.py`): Qwen3-4B-Instruct-2507 đã gộp LoRA SFT v1, chạy bằng vLLM (fp16, greedy, `seed=2026`,
   `max_model_len=16384`, prefix cache). Prompt: system prompt cố định, schema của `sys.ask_missing_info` và các tool thuộc app
   đã cài, lịch sử hội thoại kèm `tool_results` (nén dần khi prompt quá dài), câu nói lượt cuối. Vòng lặp tối đa 8 lượt sinh:
   LLM đề xuất lời gọi → `env.validate` (sai thì cho sửa một lần) → luật chặn → `env.call` → đưa kết quả lại cho LLM. Dừng
   khi LLM trả lời "XONG", ngay sau `sys.ask_missing_info`, khi hết giờ, khi lời gọi vẫn sai schema sau lần sửa, hoặc khi luật
   chặn yêu cầu dừng (bảng ở mục Luật chặn). Luật chặn quyết định trước `env.call` nên lời gọi bị chặn không vào ToolEnv.
3. **Thời gian**: mỗi mẫu có hạn 25 giây (BTC cho 30). `warmup()` đo tốc độ prefill và sinh trên chính GPU đang chạy; trước
   mỗi lượt sinh, agent ước thời gian (nhân hệ số an toàn 1,05) và dừng nếu không kịp.
4. **File nộp** (`scripts/predict.py`): mỗi mẫu đúng một `ToolEnv`; `tool_calls` lấy nguyên từ `env.get_tool_calls()`,
   `state_hash` từ `env.get_state_hash()`. Mẫu lỗi vẫn được ghi một dòng.

## Luật chặn

Các luật đang bật trong bản cuối, mỗi luật là một cờ ở đầu `lifemate/agent.py`:

| Cờ | Áp dụng khi | Xử lý |
|---|---|---|
| `BLOCK_AFTER_ASK` | vừa gọi `sys.ask_missing_info` | dừng mẫu, lời hỏi luôn là lời gọi cuối |
| `BLOCK_READ_IN_HISTORY` | lệnh đọc đã có kết quả trong lịch sử | không gọi, báo LLM dùng lại kết quả |
| `BLOCK_DUPLICATE_READ` | lệnh đọc trùng với lệnh đã gọi trong mẫu | không gọi, báo LLM dùng lại kết quả |
| `STOP_AFTER_READ_IN_BATCH` | LLM đề xuất nhiều lời gọi trong một lượt | sau lệnh đọc thì ngắt lượt, để LLM xem kết quả rồi mới dùng ID |
| `BLOCK_PAST_TIME` | lệnh đặt lịch có thời gian đã qua, chỉ xét 12 cặp (tool, tham số) đã thấy trong train | dừng mẫu |
| `BLOCK_ASK_BAD_PARAM` | lời hỏi về tham số không có trong schema của tool | không gọi, báo LLM |
| `BLOCK_SAVE_NO_KEYWORD` | `news.save`, `maps.save_place` mà người dùng không nói "lưu" (hoặc "luôn" ở lượt cuối, vì ASR hay nghe nhầm) | không gọi, báo LLM |

Với hai luật `BLOCK_ASK_BAD_PARAM` và `BLOCK_SAVE_NO_KEYWORD`, nếu LLM đã được báo mà vẫn đề xuất lời gọi bị chặn thì dừng mẫu.

Ba luật `BLOCK_PAST_TIME`, `BLOCK_ASK_BAD_PARAM`, `BLOCK_SAVE_NO_KEYWORD` được kiểm trên nhãn train: không lời gọi gold nào của
`train_ids` hay val vi phạm (`analysis/block_rule_counts.py`). Cả pipeline trên val, giới hạn 75 giây: 50,28 → 50,86
(+0,58 ± 0,81). Số này có phần lạc quan vì ý tưởng luật đến từ việc xem lỗi trên val. Luật thứ tư `BLOCK_ASK_ID_NO_READ` còn code
nhưng đang tắt, vì không tăng điểm (+0,00 trên transcript đúng). Test không cần GPU: `analysis/test_block_rules.py`.

## Mô hình

| Thành phần | Mô hình gốc | Giấy phép | Tham số | Fine-tune |
|---|---|---|---|---|
| ASR | `vinai/PhoWhisper-medium` | BSD-3-Clause | 0,764B | LoRA r 32 (q/k/v/out_proj, fc1, fc2 của encoder và decoder), 2 epoch, gộp vào trọng số |
| Agent | `Qwen/Qwen3-4B-Instruct-2507` | Apache-2.0 | 4,022B | QLoRA r 16, alpha 32, lr 2e-4, 2 epoch, chuỗi tối đa 10.240 token, gộp vào trọng số fp16 |
| **Cả hệ** | | | **4,786B** | LLM < 5B, cả hệ < 6B (luật 6) |

Cả hai mô hình gốc công bố trước 26/10/2026. Bản đã fine-tune nằm ở repo Hugging Face private của đội
(`zac2026-lifemate/asr-phowhisper-medium-lora`, `zac2026-lifemate/agent-qwen3-4b-sft-v1`).

## Dữ liệu train

- Chỉ dùng tập **train** của BTC. Tách `analysis/splits/`: `train_ids.txt` (1.245 mẫu) để học, `val_ids.txt` (300 mẫu) chỉ để
  đo; 4 app (`holdout_apps.txt`) chỉ dùng ở val để giả lập app mới của test: mẫu học không gọi chúng và schema của chúng bị bỏ
  khỏi prompt học. 38 mẫu `train_ids` vẫn có lịch sử gọi tool của 4 app này: SFT v0 còn học chúng; SFT v1 và câu khuôn TTS
  cho ASR từ nay bỏ (`train_ids_noleak.txt`, 1.207 mẫu), còn mô hình ASR đang dùng (2 epoch) vẫn học đủ `train_ids`.
- Không dùng public/private test để train hay tinh chỉnh (luật 4).
- Dữ liệu SFT agent (`training/agent/build_sft.py`): mỗi mẫu thành một hội thoại nhiều lượt dựng bằng đúng hàm dựng prompt của
  `lifemate/agent.py`, với lời gọi và kết quả tool gold; loss chỉ tính trên các lượt trả lời yêu cầu cuối. **Bản dùng là v1**
  (1.207 mẫu), so với v0 có thêm hai thứ:
  50% mẫu dùng transcript chia đôi (dưới đây) thay câu gốc, cả lượt cuối lẫn lịch sử; 30% mẫu function masking (đổi tên tool
  và tên tham số có mô tả thành chuỗi ngẫu nhiên, giữ nguyên mô tả, để mô hình đọc mô tả khi gặp app lạ).
- Dữ liệu tổng hợp chỉ dùng lúc phát triển (luật 5):
  - Audio TTS cho ASR: câu lấy từ `train_ids`, thay tên / địa điểm / số ngẫu nhiên (`training/asr/synth_text.py`), đọc bằng
    VieNeu-TTS-v3-Turbo (Apache-2.0).
  - Transcript "chia đôi" cho SFT: mỗi nửa `train_ids` do ASR chỉ học nửa kia nhận dạng, để agent học trên transcript có
    lỗi ASR thật.
- **SFT v2 đã thử nhưng không dùng:** v1 thêm 204 dòng lặp (mẫu có điều kiện số dư ×2, mẫu chỉ đọc ×1), tổng 1.411 dòng. So với v1,
  cùng luật chặn, giới hạn 75 giây (tổng, app đã thấy / app chưa thấy): transcript đúng 62,03 (65,56 / 56,66) so với 64,33
  (69,22 / 56,89); cả pipeline 50,19 (56,59 / 40,47) so với 50,86 (55,21 / 44,23). v2 không cao hơn và kém ở app chưa thấy nên
  đội dừng ở v1. Code dựng dữ liệu v2 chỉ nằm ở nhánh `phong/sft-v2-data`, không có trong `main` và image.

## Train lại

Các script chạy trên Kaggle T4 (kernel private), đóng gói code của commit hiện tại:

```bash
# ASR: PhoWhisper-medium + LoRA, 2 epoch, xuất bản đã gộp
uv run python training/asr/kaggle_asr.py --model vinai/PhoWhisper-medium --train-args "--epochs 2" --save-merged
# Transcript chia đôi cho SFT (chạy thêm bản đổi vai a/b)
uv run python training/asr/kaggle_asr.py --model vinai/PhoWhisper-medium --slug lifemate-asr-oof-a \
    --train-args "--ids analysis/splits/oof_fold_a.txt --epochs 2" --eval-ids analysis/splits/oof_fold_b.txt
# SFT agent: dựng dữ liệu bằng chính prompt của lifemate/agent.py, QLoRA, gộp, đo trên val
uv run python training/agent/kaggle_sft.py --build-args "--keep-holdout-refs" --train-args "--epochs 2" --save-merged   # v0
uv run python training/agent/kaggle_sft.py --asr-dataset mattmoon31/zac2026-asr-oof-transcripts \
    --build-args "--asr-frac 0.5 --mask-frac 0.3" --train-args "--epochs 2" --save-merged --eval-args "--time-limit 75" \
    --slug lifemate-agent-sft-v1                                                                                  # v1
```

### SFT v1 không cần Kaggle

Cần GPU NVIDIA (đỉnh 4,7 GB trên T4 với QLoRA 4-bit), trình biên dịch C, tập train của BTC, và mạng để cài thư viện và tải
`Qwen/Qwen3-4B-Instruct-2507`. Transcript chia đôi có sẵn trong image ở `training_data/asr_oof_train.jsonl`
(sha256 `44ed0364…`). Image chỉ có sẵn thư viện suy luận và không có tập train nên phải chạy container có mạng (bỏ
`--network none`) và gắn tập train vào.

```bash
# Image đặt các biến này cho suy luận offline; bước train cần tải Qwen gốc
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE LIFEMATE_LLM
# Môi trường riêng: nhóm agent (Unsloth) xung đột với nhóm infer của suy luận, nên không sync đè .venv
UV_PROJECT_ENVIRONMENT=.venv-train uv sync --frozen --extra agent
D=<thư mục chứa train/ của BTC>
# Dựng dữ liệu bằng prompt của lifemate/agent.py: 1.207 mẫu, sha256 của train.jsonl là 0cc6e2bc…
.venv-train/bin/python training/agent/build_sft.py --data $D/train --out outputs/sft/v1/train.jsonl \
    --asr training_data/asr_oof_train.jsonl --asr-frac 0.5 --mask-frac 0.3
# QLoRA 2 epoch, rồi gộp vào Qwen fp16 gốc trên CPU; mô hình ra ở outputs/ft/agent-sft-v1/merged
.venv-train/bin/python training/agent/sft_lora.py --data outputs/sft/v1/train.jsonl --out outputs/ft/agent-sft-v1 --epochs 2
```

- Tham số mặc định của `sft_lora.py` là bộ đã dùng: r 16, alpha 32, lr 2e-4, tích lũy 16 câu/bước, chuỗi tối đa 10.240 token, seed 2026.
- Mô hình đang dùng được train trên Kaggle T4 bằng đúng hai script này qua `training/agent/kaggle_sft.py`: 144 bước, khoảng
  8,1 giờ, `eval_loss` cuối 0,0531 trên 60 dòng giữ lại, mô hình gộp 4.022.468.096 tham số.
- Nếu đổi `lifemate/agent.py`, `sft_lora.py` sẽ dừng và yêu cầu chạy lại `build_sft.py`, để dữ liệu luôn khớp prompt lúc suy luận.

## Chạy

Trên máy (môi trường `infer`):

```bash
D=../data/lifemate/train+public_test
uv run python scripts/predict.py --data $D/public_test --out outputs/submission.jsonl
uv run python scripts/predict.py --data $D/train --ids analysis/splits/val_ids.txt --out outputs/val.jsonl
uv run python analysis/scorer.py --root $D --submission outputs/val.jsonl --ids analysis/splits/val_ids.txt
```

Docker (trọng số đặt trong `../models/`, xem đầu `Dockerfile`):

```bash
docker build --build-context models=../models -t lifemate:v1 .
docker run --rm --network none --gpus all -v <thư mục chứa private_test/>:/data:ro -v $(pwd)/result:/app/result lifemate:v1
```

- Lệnh mặc định đọc `/data`, ghi `result/submission.jsonl`. `/data` là thư mục split (chứa `<split>_tools_catalog.json`) hoặc
  thư mục chứa nó đều chạy được; tên split tự nhận từ file catalog. Kiểu thứ nhất cần ghi được `/tmp` (symlink cho `ToolEnv`).
- `zaic_tools` nạp từ chính thư mục split (luật 7). Không đọc gì trong `<split>_environment/` ngoài việc tạo `ToolEnv`.
- Image có sẵn mọi thư viện và trọng số, không cần mạng (luật 5).

Đo trên Kaggle T4: `uv run python scripts/kaggle_t4.py --split train --ids analysis/splits/val_ids.txt ...` (xem đầu file).

## Giấy phép thư viện

`scripts/check_licenses.py` rà mọi gói Python trong image: 201 gói, 178 gói giấy phép OSI (Apache-2.0, MIT, BSD, ...), 23 gói là
thư viện CUDA của NVIDIA (cuBLAS, cuDNN, NCCL, ...) theo giấy phép của NVIDIA, cần để chạy PyTorch và vLLM trên GPU.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `lifemate/` | Code suy luận: `asr.py`, `agent.py` |
| `scripts/` | `predict.py` (tạo file nộp), `kaggle_t4.py` (đo trên Kaggle T4), `check_licenses.py` |
| `training/asr/`, `training/agent/` | Fine-tune ASR, dựng dữ liệu và SFT agent |
| `analysis/` | Chia train/val, chấm điểm local, phân tích lỗi (chỉ trên train, không import vào code suy luận) |
| `docs/` | Kế hoạch và tài liệu của đội |
| `Dockerfile` | Image nộp bài |

Luật thi bắt buộc của đội: `CLAUDE.md` (cũng là `AGENTS.md`).

## Đội

Nguyễn Minh Trí (Platform, trưởng nhóm), Nguyễn Trần Đan Huy (Speech), Lâm Hải Phong (Agent).
