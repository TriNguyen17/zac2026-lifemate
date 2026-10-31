# Docker của giải pháp LifeMate (mục 7 và 9 của Hồ sơ chiến lược).
# BTC gắn thư mục private test vào /data, chạy lệnh mặc định, lấy kết quả ở result/submission.jsonl; container chạy với
# --network none, nên mọi thư viện và trọng số mô hình phải nằm sẵn trong image.
#
# Trọng số lấy từ thư mục models/ của workspace (ngoài repo, không commit), truyền vào bằng build context tên "models":
#   models/asr-phowhisper-medium-lora-e2/merged  = HF zac2026-lifemate/asr-phowhisper-medium-lora, thư mục merged/ (2 epoch)
#   models/agent-qwen3-4b-sft-v0/merged          = HF zac2026-lifemate/agent-qwen3-4b-sft-v0, thư mục merged/
#
#   docker build --build-context models=../models -t lifemate:sft-v0 .
#   docker run --rm --network none --gpus all -v <thư mục public_test>:/data:ro -v $(pwd)/outputs/docker:/app/result lifemate:sft-v0
FROM python:3.11-slim-bookworm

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
COPY --from=models agent-qwen3-4b-sft-v0/merged/ models/llm/
ENV LIFEMATE_ASR_MODEL=/app/models/asr LIFEMATE_LLM=/app/models/llm LIFEMATE_ASR_BATCH=4

# Chỉ chép code suy luận; analysis/ (đọc nhãn train) không bao giờ vào image (luật 1)
COPY lifemate/ lifemate/
COPY scripts/predict.py scripts/predict.py

ENV PATH="/app/.venv/bin:$PATH"
CMD ["python", "scripts/predict.py", "--data", "/data", "--out", "result/submission.jsonl"]
