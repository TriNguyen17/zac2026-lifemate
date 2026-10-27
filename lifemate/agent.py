"""Agent gọi tool — phần của Phong (vai B).

Hợp đồng (mục 6 của Hồ sơ chiến lược): run_agent(transcript, context, history, env, deadline, catalog).
- transcript: câu nói lượt hiện tại (ASR). history: các lượt trước; lượt user có "transcript" (ASR), lượt assistant có
  "text", "tool_calls", "tool_results". context: current_time, timezone, location, user_profile, installed_apps.
- catalog: nội dung <split>_tools_catalog.json ({"apps": [{"id", "tools": [{"name", "kind", "description", "parameters"}]}]});
  chỉ đưa cho LLM các tool có trong context["installed_apps"].
- Chỉ dùng env.validate(...) và env.call(...) (luật 1). Không gọi env.get_state() hay đọc thuộc tính nội bộ của env.
- Luật chặn lời gọi phải quyết định TRƯỚC khi env.call (luật 3); không cần trả về gì, script tự lấy env.get_tool_calls().
- Kiểm tra time.monotonic() < deadline trước mỗi bước và dừng khi hết giờ (luật 9).
Bản hiện tại là khung: không gọi tool nào (giống file nộp thử 5,99 điểm).
"""


def run_agent(transcript: str, context: dict, history: list[dict], env, deadline: float, catalog: dict) -> None:
    return None
