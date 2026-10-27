#!/usr/bin/env bash
# Cài môi trường LifeMate theo vai trò. Dùng: bash setup.sh asr|agent|infer
set -euo pipefail
ROLE="${1:?Chọn vai: asr (Huy) | agent (Phong) | infer (Trí)}"
case "$ROLE" in asr|agent|infer) ;; *) echo "Vai không hợp lệ: $ROLE"; exit 1 ;; esac

# 1. Cài uv nếu máy chưa có
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. Thư viện Python theo vai, đúng phiên bản trong uv.lock (uv tự tải Python 3.11 nếu cần)
uv sync --extra "$ROLE" --extra dev

# 3. Tải sẵn mô hình vào cache Hugging Face để lúc làm việc không phải chờ tải
case "$ROLE" in
  asr)   MODELS="vinai/PhoWhisper-medium openai/whisper-large-v3-turbo" ;;
  agent) MODELS="Qwen/Qwen3-4B-Instruct-2507" ;;
  infer) MODELS="Qwen/Qwen3-4B-Instruct-2507 vinai/PhoWhisper-medium" ;;
esac
for m in $MODELS; do uv run hf download "$m"; done

# 4. Context7 cho Claude Code (cần Node.js; đã thêm rồi thì bỏ qua)
if command -v claude >/dev/null; then
  # --scope user: dùng được ở mọi thư mục; nếu mở Claude bằng cấu hình riêng thì chạy với CLAUDE_CONFIG_DIR tương ứng
  claude mcp add --scope user context7 -- npx -y @upstash/context7-mcp || true
fi

echo "Xong. Làm tay một lần: uv run hf auth login | đặt ~/.kaggle/kaggle.json | gh auth login"
