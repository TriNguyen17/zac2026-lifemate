# Hướng dẫn nộp code — đội LifeMate (ZAC 2026)

Gửi Huy (ASR) và Phong (Agent). Cập nhật 28/10/2026, bản 4. Bản này nằm trong repo ở `docs/`: chạy `git pull` để lấy bản mới nhất, không cần chờ Trí gửi file.

**Tóm tắt:** mỗi người làm trên **một nhánh git riêng**, chỉ sửa **file của mình**, push lên repo GitHub chung rồi mở Pull Request. Trí kéo code về, chấm trên tập validation, ghép hai phần và nộp. **Không gửi dữ liệu, transcript hay file lớn qua Zalo hoặc git.**

---

## 1. Cài đặt (làm một lần)

```bash
# Repo private của đội — chấp nhận lời mời GitHub trước
git clone https://github.com/TriNguyen17/zac2026-lifemate.git lifemate
cd lifemate
bash setup.sh asr      # Huy
bash setup.sh agent    # Phong
uv run hf auth login   # token Write của bạn trên Hugging Face
```

**28/10 — cả đội chuyển sang torch và vLLM bản CUDA 12.9** (trước là CUDA 13). Lý do: BTC chưa cho biết driver của máy chấm; CUDA 13 cần driver NVIDIA ≥ 580, còn CUDA 12.9 chạy được trên driver cũ hơn nhiều. Sau khi `git pull` (hoặc merge `main` vào nhánh của bạn), cài lại một lần, máy sẽ tải lại torch khoảng 3 GB:

```bash
uv sync --extra asr --extra dev      # Huy
uv sync --extra agent --extra dev    # Phong
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # phải thấy 2.13.0+cu129 True
```

Nếu merge báo xung đột ở `uv.lock`: giữ cả hai phần thay đổi trong `pyproject.toml`, rồi chạy `uv lock` để tạo lại `uv.lock` (không sửa tay `uv.lock`).

**Dữ liệu** đặt ở thư mục **bên cạnh** repo, đúng đường dẫn này (mọi lệnh trong repo đều dùng nó):

```
<thư mục làm việc>/
├── lifemate/                               ← repo code
└── data/lifemate/train+public_test/        ← giải nén gói dữ liệu BTC vào đây
    ├── train/
    └── public_test/
```

Dữ liệu nằm trong Kaggle Dataset **private** của đội: `mattmoon31/zac2026-lifemate-data` (Trí thêm bạn làm collaborator; nhận lời mời trên Kaggle trước). Tải về máy:

```bash
mkdir -p ../data/lifemate/train+public_test
uv run kaggle datasets download mattmoon31/zac2026-lifemate-data -p ../data/lifemate/train+public_test --unzip
ls ../data/lifemate/train+public_test     # phải thấy train/ và public_test/
```

Trong notebook Kaggle: bấm **Add Input → Your Datasets / Shared with you → zac2026-lifemate-data**, dữ liệu nằm ở `/kaggle/input/datasets/mattmoon31/zac2026-lifemate-data/` (Kaggle bản cũ: `/kaggle/input/zac2026-lifemate-data/`).

| Ai | Cần phần nào |
|---|---|
| Phong (Agent) | `train.jsonl`, `*_tools_catalog.json`, `*_environment/`, `zaic_tools/` — khoảng 40 MB, **chưa cần audio** |
| Huy (ASR) | Toàn bộ, gồm `audio/` (khoảng 1,1 GB) |

Không sửa gì trong gói dữ liệu, không tải lại lên nơi khác, không chia sẻ dataset cho ai ngoài đội.

Luật thi bắt buộc nằm trong `CLAUDE.md` (bản giống hệt: `AGENTS.md`) — **đọc trước khi viết code**. Nếu dùng AI để code, cho AI đọc file đó trước.

---

## 2. Mỗi người sửa đúng một file

`scripts/predict.py` gọi đúng 2 hàm dưới đây. Đừng đổi tên hàm hay tham số, đừng sửa `predict.py` — cần đổi gì thì nhắn Trí.

### Huy — `lifemate/asr.py`

```python
def transcribe(paths: list[str]) -> list[str]:
    """Nhận danh sách file .wav, trả danh sách câu chữ CÙNG THỨ TỰ."""
```

- Giải mã greedy, **chỉ** `temperature=0` (không dùng dãy fallback) — luật 10.
- Nạp mô hình một lần (biến toàn cục), không nạp lại mỗi lần gọi.
- Mô hình chỉ đọc từ cache/thư mục cục bộ, không gọi Internet — luật 5.

### Phong — `lifemate/agent.py`

```python
def run_agent(transcript: str, context: dict, history: list[dict], env, deadline: float, catalog: dict) -> None:
    """Đọc yêu cầu, gọi tool qua env. Không cần trả về gì."""
```

- `catalog` là nội dung `<split>_tools_catalog.json`; chỉ đưa cho LLM các tool có trong `context["installed_apps"]`.
- Chỉ dùng `env.validate(...)` và `env.call(...)`. **Không** gọi `env.get_state()`, không đọc `state.json` — luật 1.
- Muốn chặn một lời gọi thì chặn **trước** khi `env.call` — luật 3.
- Trước mỗi bước kiểm tra `time.monotonic() < deadline`, hết giờ thì dừng — luật 9.
- LLM: temperature 0, `max_model_len=16384` — luật 10.
- Viết thêm hàm `warmup() -> None` (không tham số) để nạp LLM một lần. `scripts/predict.py` gọi hàm này **trước** khi bắt đầu tính giờ từng mẫu, nên thời gian nạp mô hình không bị tính vào mẫu đầu tiên (luật 9).
- Đo agent trên **transcript gold**: train có trường `audio_text`. Chỉ dùng nó trong script đánh giá riêng của bạn (đặt trong `analysis/`), **không** đưa vào `predict.py` hay `agent.py`, vì test không có trường này.

---

## 3. Quy trình nộp code

```bash
# 1. Lấy code mới nhất và tạo nhánh của bạn
git checkout main && git pull
git checkout -b huy/asr-zeroshot          # Phong: phong/agent-zeroshot

# 2. Làm việc, thêm thư viện nếu cần (luôn qua uv, không pip install)
uv add --optional asr <tên-gói>           # Phong: --optional agent

# 3. Kiểm tra chạy được trên tập validation (300 mẫu)
D=../data/lifemate/train+public_test
uv run python scripts/predict.py --data $D/train --ids analysis/splits/val_ids.txt --out outputs/val.jsonl
uv run python analysis/scorer.py --root $D --submission outputs/val.jsonl --ids analysis/splits/val_ids.txt

# 4. Commit và push
git status                                # kiểm tra KHÔNG có data/, outputs/, file .wav, checkpoint
git add lifemate/asr.py pyproject.toml uv.lock
git commit -m "ASR zero-shot với PhoWhisper-medium"
git push -u origin huy/asr-zeroshot
```

Sau đó vào GitHub → **Compare & pull request**, chép mẫu dưới đây vào phần mô tả, rồi nhắn Trí qua Zalo.

### Mẫu mô tả Pull Request

```
Người làm: Huy / Phong
Nhánh: ...
Thay đổi: (1–3 dòng, vd. dùng PhoWhisper-medium, greedy, temperature=0)
Mô hình + giấy phép: (vd. vinai/PhoWhisper-medium, BSD-3-Clause)
Kết quả:
  - Huy: WER = ..., CER = ... trên ... mẫu (train/val)
  - Phong: điểm validation = ... (seen ..., unseen ...) trên transcript gold
Thời gian: TB ... giây/mẫu, chậm nhất ... giây (máy/GPU: ...)
Thư viện mới: (nếu có)
Đã kiểm theo 11 luật trong CLAUDE.md: có / chưa
Ghi chú: ...
```

### Đo trên Kaggle T4 bằng một lệnh

Thời gian đo trên Kaggle T4 là số chính thức của đội (T4 chậm hơn máy chấm). Không cần tạo notebook hay lưu token GitHub trên Kaggle: lệnh dưới đây đóng gói code ở **commit hiện tại của nhánh bạn**, đẩy một kernel **private** lên tài khoản Kaggle của bạn (GPU T4, gắn sẵn dataset của đội), cài đúng thư viện như Docker, chạy `predict.py` rồi tải kết quả về `outputs/kaggle/<tên kernel>/`.

```bash
git commit ...                                   # Kaggle chạy đúng commit HEAD, nên commit trước
uv run python scripts/kaggle_t4.py --split train --ids analysis/splits/val_ids.txt --slug lifemate-t4-val-<tên bạn> --no-smoke
uv run python analysis/scorer.py --root ../data/lifemate/train+public_test \
    --submission outputs/kaggle/lifemate-t4-val-<tên bạn>/submission.jsonl --ids analysis/splits/val_ids.txt
```

Cần sẵn: đã nhận lời mời vào dataset `mattmoon31/zac2026-lifemate-data`, `uv run kaggle config view` ra đúng tài khoản của bạn, và tài khoản Kaggle đã xác minh số điện thoại (để dùng GPU và Internet). Mỗi lần chạy mất khoảng 4 phút đầu để cài thư viện và tải mô hình; ví dụ 28/10, 634 mẫu public chỉ có ASR mất 26 phút tổng cộng. Dòng tổng kết thời gian nằm trong `predict.log` và `run_info.json`; chép số đó vào mô tả Pull Request.

---

## 4. File lớn và dữ liệu

| Thứ | Để ở đâu | Không để ở |
|---|---|---|
| Code, `pyproject.toml`, `uv.lock` | GitHub (nhánh của bạn) | — |
| Checkpoint, LoRA adapter | Repo **private** trong org Hugging Face `zac2026-lifemate` | git, Zalo, Drive công khai |
| Dữ liệu thi, audio, transcript | Chỉ trên máy của bạn / Kaggle Dataset private của đội | git, HF công khai, Zalo, W&B |
| File kết quả, log | `outputs/` (git đã chặn) | git |
| Ghi chú, log dài cần chia sẻ | Thư mục `noi-bo/` trên Drive đội (Trí chia sẻ) | link công khai |

Dữ liệu thi có tên, số điện thoại, địa chỉ → **không bao giờ** để công khai (luật 4.3, 4.5).

---

## 5. Mốc thời gian gần nhất

| Ngày | Việc |
|---|---|
| 28/10 | ✅ Huy: ASR zero-shot đã merge vào `main` (PR #1, WER 28,7% / CER 16,7% lượt cuối). Phong: agent zero-shot trên transcript gold, thêm `warmup()`, push nhánh + mở Pull Request |
| 29/10 | Trí chấm agent của Phong, rồi chấm cả pipeline ASR → agent trên validation |
| 30/10 | Trí chạy public test, **nộp lần đầu (G1)** |
| 31/10 → 6/11 | Giai đoạn 2: Huy giảm WER (mô hình lớn hơn, chuẩn hóa số, fine-tune); Phong LoRA + nén schema. Mục tiêu tốc độ: mục 7 của `docs/Ho-so-chien-luoc.md` |

Phân vân điều gì có vi phạm luật không → hỏi Trí **trước** khi làm.
