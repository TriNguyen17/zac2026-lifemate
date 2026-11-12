# LifeMate — Zalo AI Challenge 2026

## Luật thi bắt buộc (vi phạm có thể khiến cả đội bị loại hoặc mất điểm)
Nếu một yêu cầu có thể vi phạm điều nào dưới đây, dừng lại và cảnh báo trước khi viết hay chạy code.
1. Code suy luận không đọc, chép hay phân tích file nào trong `<split>_environment/` (kể cả `state.json`). Dữ liệu app chỉ lấy qua tool của zaic_tools: chỉ dùng `env.call`, `env.validate`, `env.get_tool_calls`, `env.get_state_hash`; không gọi `env.get_state()` và không đọc thuộc tính nội bộ của env. Code chấm điểm trên train nằm riêng trong `analysis/` và không được import vào code suy luận.
2. Mỗi mẫu đúng một ToolEnv. Code suy luận không tạo ToolEnv thứ hai, không dùng Simulator/Executor/replay để chạy thử trước.
3. `tool_calls` trong file nộp = nguyên `env.get_tool_calls()`, `state_hash` = `env.get_state_hash()`. Không thêm, bớt, sửa hay sắp xếp lại (BTC chấm bằng cách replay `tool_calls`). Luật lọc phải chặn trước khi gọi `env.call`. `env.validate` dùng thoải mái (không chạy, không ghi log).
4. Không dùng mẫu public/private test (audio, transcript, context, lịch sử, kết quả tool) để train hay tinh chỉnh, kể cả nhãn giả. Không sửa tay đáp án hay viết luật riêng cho từng mẫu test.
5. Không gọi API hay Internet khi suy luận; Docker phải chạy với `--network none`. LLM/TTS bên ngoài chỉ dùng sinh dữ liệu lúc phát triển.
6. Chỉ dùng thư viện và mô hình giấy phép OSI, công bố trước 26/10/2026; LLM dưới 5B, cả hệ dưới 6B tham số.
7. Không sửa zaic_tools. Luôn nạp zaic_tools từ thư mục của split đang chạy (`<split>/zaic_tools`), không cài bằng pip.
8. Không đăng dữ liệu hay code lên nơi công khai; repo, HF, Kaggle đều private; không commit `data/` hay `*_environment/`.
9. Mỗi mẫu phải xong trong 30 giây; quá giờ hoặc lỗi là 0 điểm. Bọc từng mẫu trong try/except, giới hạn thời gian (dừng vòng lặp agent ở ~25 giây), luôn ghi đủ một dòng cho mỗi mẫu bằng `env.get_tool_calls()` và `env.get_state_hash()` tại lúc dừng.
10. Tất định: cố định seed Python/NumPy/PyTorch, greedy (temperature 0) cho cả LLM và ASR; Whisper chỉ truyền `temperature=0` (không dùng dãy fallback). vLLM `max_model_len=16384` (luật: ngữ cảnh LLM tối đa 16.384 token).
11. Không gán cứng tên split hay đường dẫn: BTC gắn thư mục private test vào `/data`, chạy `/bin/bash /code/predict.sh` và lấy kết quả ở `/result/submission.jsonl` (hướng dẫn Docker của BTC). Tự nhận split từ `*_tools_catalog.json`; `ToolEnv` cần `<root>/<split>/<split>_environment/<id>/state.json`.

## Tài liệu đội
- `docs/` chứa bản sao kế hoạch của đội (`Ho-so-chien-luoc.md`: luật, phân công, timeline, checklist), giải thích đề (`LifeMate-de-hieu.md`), hướng dẫn nộp code (`HUONG_DAN_NOP_CODE.md`) và các thay đổi mới nhất cho Huy và Phong (`CAP_NHAT.md`, mục mới ở trên cùng: đọc file này trước tiên). Đọc khi cần bối cảnh; không sửa trực tiếp, tài liệu gốc do Trí cập nhật rồi push lại.
- Trí cập nhật `docs/` trên `main` mỗi khi kế hoạch thay đổi. **Luôn đọc bản mới nhất trên GitHub**, kể cả khi đang ở nhánh khác: chạy `git fetch -q origin` rồi đọc bằng `git show origin/main:docs/<tên file>` (chỉ đọc, không đổi nhánh hay file đang sửa). Làm việc này ở đầu mỗi phiên và trước khi làm một bước mới; nếu thấy luật, phân công hay mốc thời gian đổi so với lần trước thì báo người dùng.

## Môi trường
- Môi trường quản lý bằng uv. Chạy Python bằng `uv run ...`; thêm thư viện bằng `uv add` rồi commit `uv.lock`.
- Extras: `asr` (Huy, Speech), `agent` (Phong, Agent), `infer` (Docker, Trí), `dev` (cả đội). `agent` và `infer` không cài chung.
- Mô hình đã tải sẵn trong cache Hugging Face: Qwen/Qwen3-4B-Instruct-2507 (LLM), vinai/PhoWhisper-medium và openai/whisper-large-v3-turbo (ASR). Không tải lại.
- Tra tài liệu vLLM, Unsloth, Transformers bằng Context7 trước khi viết code dùng chúng.
