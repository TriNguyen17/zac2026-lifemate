# LifeMate — Zalo AI Challenge 2026

Giải pháp của đội cho đề LifeMate: giọng nói tiếng Việt → ASR → LLM gọi tool trong `zaic_tools`, chạy offline trong Docker trên
một GPU.

Dữ liệu: bộ dữ liệu LifeMate của Zalo AI Challenge 2026 (nguồn: **challenge.zalo.ai**, điều 4.1 thể lệ). Dữ liệu và trọng số mô
hình không nằm trong repo này.

## Kết quả (05/11/2026, bản cuối: ASR 2 epoch + SFT v1 + luật chặn)

| | Điểm |
|---|---|
| Validation local, 300 mẫu (181 app đã thấy / 119 app chưa thấy), cả pipeline, Kaggle T4, 75 giây/mẫu | 50,86 (55,21 / 44,23) |
| Như trên, ở giới hạn thật 25 giây/mẫu | 44,18 (45,45 / 42,26) |
| Public test (lần nộp 4) | 45,65 |

SFT v0 được 47,06 ở public, 50,76 (59,03 / 38,18) ở val. Đội vẫn chọn v1 + luật chặn vì nhóm app chưa thấy hơn 6 điểm,
mà private test có app mới. Mọi lần đo ở `analysis/runs.csv`.

## Cách hoạt động

1. **ASR** (`lifemate/asr.py`): PhoWhisper-medium đã gộp LoRA (bản 2 epoch), fp16, greedy (`num_beams=1`, `do_sample=False`,
   một giá trị `temperature=0`, không có dãy temperature dự phòng). Nhận dạng audio lượt cuối và audio các lượt user trong
   lịch sử trong một lần gọi, theo lô 4 file (`LIFEMATE_ASR_BATCH=4` trong image). Audio dài hơn 30 giây được cắt ở
   chỗ lặng thành các đoạn 10–30 giây, nhận dạng từng đoạn rồi nối lại (long-form theo timestamp của Whisper bỏ sót câu ở
   giữa file; thử bằng `analysis/test_asr_edge.py`). Gợi ý từ vựng (`LIFEMATE_ASR_VOCAB=1`) và chuẩn hóa số (`LIFEMATE_ASR_NORMALIZE=1`) có code nhưng tắt (mục ASR).
2. **Agent** (`lifemate/agent.py`): Qwen3-4B-Instruct-2507 đã gộp LoRA SFT v1, chạy bằng vLLM (fp16, greedy, `seed=2026`,
   `max_model_len=16384`, prefix cache). Prompt: system prompt cố định, schema của `sys.ask_missing_info` và các tool thuộc app
   đã cài, lịch sử hội thoại kèm `tool_results` (nén dần khi prompt quá dài), câu nói lượt cuối. Vòng lặp tối đa 8 lượt sinh:
   LLM đề xuất lời gọi → `env.validate` (sai thì cho sửa một lần) → luật chặn → `env.call` → đưa kết quả lại cho LLM. Dừng
   khi LLM trả lời "XONG", ngay sau `sys.ask_missing_info`, khi hết giờ, khi lời gọi vẫn sai schema sau lần sửa, hoặc khi luật
   chặn yêu cầu dừng (bảng ở mục Luật chặn). Luật chặn quyết định trước `env.call` nên lời gọi bị chặn không vào ToolEnv.

   Người dùng cài rất nhiều app: nếu bỏ hết lịch sử mà prompt lượt đầu vẫn dài hơn 12.928 token (`PROMPT_BUDGET`), agent bỏ
   schema của từng app, ít liên quan nhất trước (`trim_tools`), cho tới khi vừa cả token lẫn giờ. App có trong lịch sử giữ lâu
   nhất, rồi tới app có từ khớp lời người dùng; `sys.ask_missing_info` không bao giờ bị bỏ; luật chặn vẫn dùng đủ schema. Cài đủ
   46 app của train, 93,1% mẫu `train_ids` còn đủ app của đáp án (bỏ ngẫu nhiên: 60,1%; `analysis/trim_recall.py`). Train và val
   nhiều nhất 18 app (tối đa 7.890 token khi bỏ lịch sử) nên chưa mẫu nào vào nhánh này, prompt của chúng không đổi. Gần trần
   16.384 thì số token sinh tối đa giảm cho vừa thay vì dừng. Test không cần GPU: `analysis/test_prompt_overflow.py`.
3. **Thời gian**: mỗi mẫu có hạn 25 giây (BTC cho 30). `warmup()` đo tốc độ prefill và sinh trên chính GPU đang chạy; trước
   mỗi lượt sinh, agent ước thời gian (nhân hệ số an toàn 1,05) và dừng nếu không kịp. Bản cuối trên Kaggle T4, 300 mẫu val:
   trung bình 14,2 giây/mẫu, chậm nhất 23,8 giây, không mẫu nào quá 25 giây, không lỗi. Trên T4, giới hạn 25 giây cho điểm
   thấp hơn giới hạn 75 giây (44,18 so với 50,86) vì agent phải dừng sớm hơn; máy chấm (A30 hoặc RTX 5090) nhanh hơn T4.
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

### ASR

WER lượt cuối trên 300 mẫu val (181 app đã thấy / 119 app chưa thấy), Kaggle T4, fp16. Đo bằng
`analysis/eval_asr.py --root <thư mục dữ liệu>` (mặc định `analysis/splits/val_ids.txt`): mỗi mẫu gọi `transcribe` như
`scripts/predict.py` (audio lịch sử và lượt cuối một lần), so với `audio_text` sau khi đưa về chữ thường, NFC, bỏ dấu câu.

| Mô hình | WER (đã thấy / chưa thấy) | CER | Thời gian ASR mỗi mẫu, TB / chậm nhất |
|---|---|---|---|
| PhoWhisper-medium gốc | 28,7% (28,3 / 29,1) | 16,7% | 2,19 / 5,9 s |
| **PhoWhisper-medium + LoRA 2 epoch (dùng)** | **12,0% (10,2 / 14,6)** | **7,1%** | 1,89 / 4,5 s |

Thời gian trên đo khi chỉ chạy ASR với lô 16. Trong pipeline dùng lô 4: ở mẫu train nhiều audio nhất (13 file) ASR chiếm khoảng
2,3 GB, đủ chạy chung GPU với vLLM trên T4. Tên riêng là chỗ ASR còn sai nhiều nhất: 21% số lần xuất hiện trong câu gốc
(mọi lượt); riêng lượt cuối 13% ở app đã thấy và 25% ở app chưa thấy.

Đã thử nhưng không dùng (WER cùng cách đo):

- PhoWhisper-large + LoRA 1 epoch: 12,3%, nhưng cả hệ 5,57B tham số (gần trần 6B) và ASR chiếm 4,6 GB ở mẫu 13 file.
- Thêm 4.000 câu audio TTS khi fine-tune (mục Dữ liệu train): 11,4%, tên riêng không giảm, cả pipeline 49,65 so với 50,76.
- Gợi ý từ vựng lấy từ input của mẫu (`LIFEMATE_ASR_VOCAB=1`): tên riêng sai 22% → 19% nhưng WER 12,0% → 12,1% và điểm cả
  pipeline giảm (19,49 so với 20,83, cùng agent bản G1).
- Chuẩn hóa số đọc bằng chữ sang chữ số (`LIFEMATE_ASR_NORMALIZE=1`): với mô hình LoRA thì WER xấu đi.
- Mô hình khác khi chưa fine-tune: whisper-large-v3-turbo 33,9%, Qwen3-ASR-0.6B 34,5% (kém PhoWhisper-medium gốc);
  Qwen3-ASR-1.7B thực tế 2,04B tham số nên cả hệ vượt 6B.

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
- Transcript "chia đôi" cho SFT (đang dùng): mỗi nửa `train_ids` do ASR chỉ học nửa kia nhận dạng, để agent học trên
  transcript có lỗi ASR thật (cách tạo ở mục Train lại).
- **Audio TTS cho ASR đã thử nhưng không dùng:** câu lấy từ `train_ids_noleak.txt`, thay tên / địa điểm / số ngẫu nhiên
  (`training/asr/synth_text.py`), đọc bằng VieNeu-TTS-v3-Turbo (Apache-2.0, 25 giọng có sẵn của ba miền). Thêm 4.000 câu khi
  fine-tune: WER 12,0% → 11,4%, chữ số sai giảm khoảng 1/4 nhưng tên riêng không giảm, cả pipeline 49,65 so với 50,76 (trong
  mức nhiễu). Mô hình ASR cuối chỉ học audio thật. Code TTS vẫn giữ (`kaggle_asr.py --tts-texts`, `--synth-from`); TTS chỉ
  dùng lúc phát triển và không có trong image (luật 5).
- **SFT v2 đã thử nhưng không dùng:** v1 thêm 204 dòng lặp (mẫu có điều kiện số dư ×2, mẫu chỉ đọc ×1), tổng 1.411 dòng. So với v1,
  cùng luật chặn, giới hạn 75 giây (tổng, app đã thấy / app chưa thấy): transcript đúng 62,03 (65,56 / 56,66) so với 64,33
  (69,22 / 56,89); cả pipeline 50,19 (56,59 / 40,47) so với 50,86 (55,21 / 44,23). v2 không cao hơn và kém ở app chưa thấy nên
  đội dừng ở v1. Code dựng dữ liệu v2 chỉ nằm ở nhánh `phong/sft-v2-data`, không có trong `main` và image.

## Train lại

Các script chạy trên Kaggle T4 (kernel private), đóng gói code của commit hiện tại:

```bash
# ASR: PhoWhisper-medium + LoRA, 2 epoch, xuất bản đã gộp (đúng các cờ của mô hình đang dùng)
uv run python training/asr/kaggle_asr.py --model vinai/PhoWhisper-medium \
    --train-args "--epochs 2 --eval-every 40 --batch 8 --accum 2" --save-merged
# Transcript chia đôi cho SFT: hai kernel đổi vai, mỗi kernel học một nửa train_ids rồi nhận dạng nửa kia (val_oof.jsonl)
uv run python training/asr/kaggle_asr.py --model vinai/PhoWhisper-medium --slug lifemate-asr-oof-a \
    --train-args "--ids analysis/splits/oof_fold_a.txt --epochs 2" --eval-ids analysis/splits/oof_fold_b.txt
uv run python training/asr/kaggle_asr.py --model vinai/PhoWhisper-medium --slug lifemate-asr-oof-b \
    --train-args "--ids analysis/splits/oof_fold_b.txt --epochs 2" --eval-ids analysis/splits/oof_fold_a.txt
# SFT agent: dựng dữ liệu bằng chính prompt của lifemate/agent.py, QLoRA, gộp, đo trên val
uv run python training/agent/kaggle_sft.py --build-args "--keep-holdout-refs" --train-args "--epochs 2" --save-merged   # v0
uv run python training/agent/kaggle_sft.py --asr-dataset mattmoon31/zac2026-asr-oof-transcripts \
    --build-args "--asr-frac 0.5 --mask-frac 0.3" --train-args "--epochs 2" --save-merged --eval-args "--time-limit 75" \
    --slug lifemate-agent-sft-v1                                                                                  # v1
```

Transcript chia đôi: `oof_fold_a.txt` / `oof_fold_b.txt` (622 / 623 mẫu) chia `train_ids` theo seed 2026; mỗi kernel dùng
đúng công thức ASR ở trên nhưng chỉ học một nửa, rồi nhận dạng nửa kia như `scripts/predict.py` (lịch sử và lượt cuối), nên
transcript có lỗi ASR thật (WER lượt cuối 12,3% và 12,2%). Hai file `val_oof.jsonl` (`{id, transcript, history}`) nối lại
thành `asr_oof_train.jsonl`, 1.245 dòng, thêm trường `fold` chỉ để tra cứu; bản dùng cho SFT v1 có trong image ở
`training_data/asr_oof_train.jsonl` (sha256 `44ed0364…`). Chỉ dùng `train_ids`, không dùng val hay test.

### ASR không cần Kaggle

Cần GPU NVIDIA (đỉnh 4,0 GB trên T4 với fp16), tập train của BTC, và mạng để cài thư viện và tải `vinai/PhoWhisper-medium`.
Image chỉ có thư viện suy luận (không có `peft`, `audiomentations`), nên cài nhóm `asr` vào môi trường riêng; trong image thì
chạy container có mạng và gắn tập train vào, như phần SFT bên dưới.

```bash
# Image đặt các biến này cho suy luận offline; bước train cần tải PhoWhisper gốc
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE LIFEMATE_ASR_MODEL
UV_PROJECT_ENVIRONMENT=.venv-asr uv sync --frozen --extra asr
D=<thư mục chứa train/ của BTC>
# LoRA 2 epoch trên audio thật của train_ids; cuối bước tự gộp LoRA vào trọng số gốc: outputs/ft/asr-medium/merged
.venv-asr/bin/python training/asr/finetune_asr.py --root $D --out outputs/ft/asr-medium --model vinai/PhoWhisper-medium \
    --epochs 2 --eval-every 40 --batch 8 --accum 2
# Đo trên 300 mẫu val bằng bản vừa gộp
LIFEMATE_ASR_MODEL=outputs/ft/asr-medium/merged .venv-asr/bin/python analysis/eval_asr.py --root $D
```

- Siêu tham số (mặc định của `finetune_asr.py` cùng các cờ trên, đúng bản đang dùng): LoRA r 32, alpha 64, dropout 0,05 trên
  q/k/v/out_proj, fc1, fc2 của cả encoder và decoder (34,6M tham số học); AdamW lr 5e-4, weight decay 0,01; lr tăng tuyến tính
  trong 5% số bước đầu rồi giảm tuyến tính về 0; 8 câu × tích lũy 2 = 16 câu/bước, 2 epoch = 480 bước; fp16 autocast, gradient
  checkpointing, cắt gradient ở 1,0; seed 2026.
- Dữ liệu: audio lượt cuối và audio các lượt user trong lịch sử của `train_ids`, nhãn `audio_text`. 1.185 mẫu (3.847 câu) để
  học, 60 mẫu (238 câu) giữ làm dev; cứ 40 bước đo loss trên dev và giữ checkpoint dev tốt nhất (bản đang dùng: bước 480, 0,233).
- Tăng cường dữ liệu (audiomentations): nhiễu Gauss SNR 15–40 dB (xác suất 0,3), đổi tốc độ 0,9–1,1 (0,3), đổi cao độ ±2 nửa
  cung (0,2), đổi âm lượng ±6 dB (0,3).
- Gộp LoRA: `merge_and_unload()` rồi lưu fp16 safetensors kèm processor, 763.857.920 tham số như mô hình gốc; thư mục
  `merged/` chính là `models/asr/` trong image. Gộp một adapter có sẵn: `kaggle_asr.py --adapter-from <kernel>`.
- Mô hình đang dùng được train trên Kaggle T4 bằng đúng script này qua `kaggle_asr.py` (commit `d9c5289`; torch 2.13.0+cu129,
  transformers 5.19.0, peft 0.21.2): 480 bước, 87 phút, đỉnh 4,0 GB.
- Đã chạy thử lại 20 bước trên Kaggle T4 từ `main` (`ed8d761`), thêm `--max-steps 20 --warmup 1.2` để lr của 20 bước đầu giống
  bản 2 epoch: loss dev ở bước 0 là 2,7550 (trùng), loss train ở bước 10 / 20 là 2,4435 / 1,1645, log bản đang dùng là
  2,4435 / 1,1641.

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
- Đã chạy thử lại đúng khối lệnh này trên một Kaggle T4 sạch từ `main` (`0abd252`, code đóng bằng `git archive`), chỉ thêm
  `--max-steps 20 --warmup 8` vào `sft_lora.py` để lr của 9 bước đầu giống bản 144 bước: mọi lệnh chạy xong; `build_sft.py` ra
  1.207 dòng, sha256 `0cc6e2bc…` (trùng); loss train bước 1–2 trùng log bản đang dùng, bước 3–9 lệch tối đa 0,0011 (bước 4:
  0,7342 so với 0,7331); từ bước 10 lr khác vì lịch cosine tính theo `max_steps`. Khoảng 200 giây/bước, đỉnh 4,65 GB, bản gộp
  4.022.468.096 tham số.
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
docker build --build-context models=../models -t lifemate:v3 .
docker run --rm --network none --gpus '"device=0"' -v <thư mục chứa private_test/>:/data:ro -v $(pwd)/result:/result \
    lifemate:v3 /bin/bash /code/predict.sh
```

- Cấu trúc trong image theo hướng dẫn Docker của BTC: code ở `/code`. `predict.sh` đọc `/data`, ghi `/result/submission.jsonl`
  (tự tạo `/result`), mỗi dòng có thêm `time` (mili giây của mẫu), và in thời gian nạp mô hình, thời gian dự đoán ra stdout.
  `predict_notebook.ipynb` (mở bằng `start_jupyter.sh`, cổng 9777, mật khẩu `zac2026`) dùng lại đúng các hàm của
  `scripts/predict.py` và ghi `/result/jupyter_submission.jsonl`. `training_code/` gom mã nguồn và dữ liệu train.
- `/data` là thư mục chứa thư mục split (vd. `/data/private_test/`) hoặc chính thư mục split (chứa
  `<split>_tools_catalog.json`); tên split tự nhận từ file catalog. Kiểu thứ hai cần ghi được `/tmp` (symlink cho `ToolEnv`).
- `predict.py` thoát mã 1 nếu LLM không nạp được hoặc mọi mẫu đều lỗi (file kết quả vẫn ghi đủ dòng).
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
