# Docker khung của giải pháp LifeMate (mốc "Docker khung" trước 3/11, xem mục 7 và 9 của Hồ sơ chiến lược).
# BTC gắn thư mục private test vào /data, chạy lệnh mặc định, lấy kết quả ở result/submission.jsonl; container chạy với
# --network none, nên mọi thư viện và (sau này) trọng số mô hình phải nằm sẵn trong image.
#
#   docker build -t lifemate:khung .
#   docker run --rm --network none --gpus all -v <thư mục public_test>:/data:ro -v $(pwd)/outputs/docker:/app/result lifemate:khung
FROM python:3.11-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /usr/local/bin/uv
# Triton (vLLM dùng) cần trình biên dịch C lúc chạy
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1

# Thư viện suy luận đúng phiên bản trong uv.lock (nhóm infer); làm trước khi chép code để cache lại khi chỉ sửa code
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --extra infer

# Chỉ chép code suy luận; analysis/ (đọc nhãn train) không bao giờ vào image (luật 1)
COPY lifemate/ lifemate/
COPY scripts/predict.py scripts/predict.py
# Trọng số mô hình: thêm ở giai đoạn 3, vd. COPY models/ models/ (tải bằng hf download --local-dir, không dùng cache mạng)

ENV PATH="/app/.venv/bin:$PATH"
CMD ["python", "scripts/predict.py", "--data", "/data", "--out", "result/submission.jsonl"]
