# Docker của giải pháp LifeMate (mục 7, 9 và 17 của Hồ sơ chiến lược).
# BTC gắn dữ liệu chấm vào /data (thư mục /data/private_test/), chạy lệnh mặc định, lấy kết quả ở result/submission.jsonl;
# container chạy offline, nên mọi thư viện và trọng số mô hình phải nằm sẵn trong image. Theo BTC (hỏi đáp 3/11), image cũng
# chứa toàn bộ mã nguồn, tài liệu và dữ liệu đội tự sinh để tái tạo được cả bước train.
#
# Trọng số và dữ liệu tự sinh lấy từ thư mục models/ của workspace (ngoài repo, không commit), truyền vào bằng build context "models":
#   models/asr-phowhisper-medium-lora-e2/merged  = HF zac2026-lifemate/asr-phowhisper-medium-lora, thư mục merged/ (2 epoch)
#   models/agent-qwen3-4b-sft-v1/merged          = HF zac2026-lifemate/agent-qwen3-4b-sft-v1, thư mục merged/
#   models/training_data/                        = transcript chia đôi của train_ids (Kaggle mattmoon31/zac2026-asr-oof-transcripts)
#
#   docker build --build-context models=../models -t lifemate:v1 .
#   docker run --rm --network none --gpus all -v <thư mục chứa private_test/>:/data:ro -v $(pwd)/result:/app/result lifemate:v1
# Ghim digest của base (bản lifemate:g2 build ngày 5/11): tag python:3.11-slim-bookworm đổi theo thời gian, build lại ở máy khác
# (vd. máy thuê GPU) phải ra đúng base này
FROM python:3.11-slim-bookworm@sha256:6cbe849bdc876ecd413a4a09a919a0d861d908589de9eba61e886c29af793a07

COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /usr/local/bin/uv
# Triton (vLLM dùng) cần trình biên dịch C lúc chạy
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1

# Thư viện suy luận đúng phiên bản trong uv.lock (nhóm infer); làm trước khi chép code để cache lại khi chỉ sửa code.
# Cache của uv để ngoài image (--mount): bản khung giữ cache trong image, thừa 8,2 GB.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project --extra infer

# Trọng số mô hình, trước phần code để sửa code không phải chép lại ~9 GB. Lô ASR 4 như các lần đo trên Kaggle T4.
COPY --from=models asr-phowhisper-medium-lora-e2/merged/ models/asr/
COPY --from=models agent-qwen3-4b-sft-v1/merged/ models/llm/
ENV LIFEMATE_ASR_MODEL=/app/models/asr LIFEMATE_LLM=/app/models/llm LIFEMATE_ASR_BATCH=4

# Dữ liệu đội tự sinh để train (BTC yêu cầu nộp kèm)
COPY --from=models training_data/ training_data/

# Code suy luận (lifemate/, scripts/predict.py) và code để tái tạo bước train (training/, analysis/: chia dữ liệu, chấm điểm,
# dựng dữ liệu SFT). Code suy luận không import analysis/ (luật 1).
COPY README.md CLAUDE.md ./
COPY lifemate/ lifemate/
COPY scripts/ scripts/
COPY training/ training/
COPY analysis/ analysis/

ENV PATH="/app/.venv/bin:$PATH"
# Tắt bộ lấy mẫu top-k/top-p của FlashInfer: trên GPU Ampere/Blackwell vLLM chọn nó rồi lúc khởi động chạy thử một lượt lấy mẫu
# ngẫu nhiên, FlashInfer phải biên dịch kernel bằng nvcc mà image không có, nên vLLM không khởi động được (thử trên RTX 5070
# sm_120 ngày 5/11). Agent luôn greedy (temperature 0) nên không đi qua bộ lấy mẫu này: tắt không đổi đầu ra.
ENV VLLM_USE_FLASHINFER_SAMPLER=0
CMD ["python", "scripts/predict.py", "--data", "/data", "--out", "result/submission.jsonl"]
