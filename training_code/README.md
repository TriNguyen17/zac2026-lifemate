# training_code — tái tạo bước train của LifeMate

Thư mục này gom mã nguồn và dữ liệu train theo yêu cầu của BTC. Ba mục dưới đây là liên kết tới các thư mục cùng cấp trong
`/code`, vì các script train dùng chung `lifemate/agent.py` (dựng prompt giống hệt lúc suy luận) và `analysis/splits/`:

| Mục | Nội dung |
|---|---|
| `training/` | `asr/` (fine-tune PhoWhisper-medium bằng LoRA, gộp trọng số, tạo transcript chia đôi), `agent/` (dựng dữ liệu SFT, QLoRA cho Qwen3-4B, gộp trọng số) |
| `analysis/` | chia train / validation (`splits/`), bộ chấm điểm local, các bài test và script đo |
| `training_data/` | dữ liệu đội tự sinh để train: `asr_oof_train.jsonl` (transcript ASR chia đôi của `train_ids`, sha256 `44ed0364…`) |

Hướng dẫn đầy đủ nằm ở `/code/README.md`: mục "Mô hình", "Dữ liệu train" và "Train lại" (lệnh chạy trên Kaggle T4 và lệnh chạy
thẳng không cần Kaggle cho cả ASR lẫn agent, kèm siêu tham số, seed và số đo để đối chiếu).

Tóm tắt:

- **Dữ liệu:** chỉ tập train của BTC (không có trong image; gắn vào khi train). Không dùng public hay private test.
- **Mô hình gốc** (không nằm trong image, tải từ Hugging Face khi train): `vinai/PhoWhisper-medium` (BSD-3-Clause) và
  `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0).
- **Mô hình đã fine-tune** dùng lúc suy luận nằm sẵn ở `/code/models/asr` và `/code/models/llm`.
- **Seed:** 2026 cho cả train lẫn suy luận.
- **Môi trường train:** image chỉ cài thư viện suy luận. Bước train cần mạng: `uv sync --frozen --extra asr` hoặc
  `uv sync --frozen --extra agent` vào một môi trường riêng, đúng phiên bản trong `/code/uv.lock`.
