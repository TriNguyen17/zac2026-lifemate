"""Test bốn luật chặn của lifemate/agent.py bằng LLM và env giả, không cần GPU. Chạy: uv run python analysis/test_block_rules.py"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lifemate import agent  # noqa: E402

CATALOG = {"apps": [
    {"id": "sys", "tools": [{"name": "sys.ask_missing_info", "kind": "meta", "parameters": {"type": "object", "properties": {
        "tool_name": {"type": "string"}, "params": {"type": "array"}}}}]},
    {"id": "contacts", "tools": [{"name": "contacts.search", "kind": "read", "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}}}}]},
    {"id": "ewallet", "tools": [{"name": "ewallet.transfer", "kind": "write", "parameters": {"type": "object", "properties": {
        "contact_id": {"type": "string", "x-ref": "contacts.contacts"}, "amount": {"type": "integer"}}}}]},
    {"id": "news", "tools": [{"name": "news.save", "kind": "write", "parameters": {"type": "object", "properties": {
        "article_id": {"type": "string"}}}}]},
    {"id": "reminders", "tools": [{"name": "reminders.create", "kind": "write", "parameters": {"type": "object", "properties": {
        "content": {"type": "string"}, "time": {"type": "string"}}}}]},
    {"id": "fitness", "tools": [{"name": "fitness.log_workout", "kind": "write", "parameters": {"type": "object", "properties": {
        "time": {"type": "string"}}}}]},
]}
CONTEXT = {"current_time": "2026-11-02T09:00:00+07:00", "installed_apps": {
    app["id"]: {"tools": [t["name"] for t in app["tools"]]} for app in CATALOG["apps"]}}


class FakeEnv:
    def __init__(self):
        self.called = []

    def validate(self, name, args):
        return {"ok": True}

    def call(self, name, args):
        self.called.append((name, args))
        return {"ok": True}


class FakeLLM:
    last_cached = 0

    def __init__(self, turns):
        self.turns = list(turns)
        self.messages = None

    def encode(self, messages, tools):
        self.messages = messages
        return [1]

    def generate(self, ids, max_new):
        out = self.turns.pop(0) if self.turns else "XONG"
        return out, 10

    def cached_tokens(self, ids):
        return 0

    def prefill_seconds(self, ids):
        return 0.0

    def decode_seconds(self, n_ctx):
        return 0.001


def tc(name, **args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"


def run(turns, transcript="câu nói", history=None):
    env, llm = FakeEnv(), FakeLLM(turns)
    agent.get_llm = lambda: llm
    agent.build_prompt = lambda *a, **k: ([], [1])
    agent.run_agent(transcript, CONTEXT, history or [], env, time.monotonic() + 60, CATALOG)
    return env.called, llm


def test_past_time_stops_before_call():
    called, _ = run([tc("reminders.create", content="x", time="2026-11-01T08:00:00+07:00"), tc("news.save", article_id="a")],
                    transcript="lưu giúp")
    assert called == []


def test_future_time_and_log_tool_pass():
    called, _ = run([tc("reminders.create", content="x", time="2026-11-03T08:00:00+07:00")])
    assert [c[0] for c in called] == ["reminders.create"]
    called, _ = run([tc("fitness.log_workout", time="2026-11-01T08:00:00+07:00")])
    assert [c[0] for c in called] == ["fitness.log_workout"]


def test_ask_unknown_param_blocked_then_llm_continues():
    called, llm = run([tc("sys.ask_missing_info", tool_name="contacts.search", params=["chat_id"]), tc("contacts.search", query="An")],
                      history=[{"role": "user", "transcript": "a"}])
    assert [c[0] for c in called] == ["contacts.search"]
    assert "không có tham số chat_id" in json.dumps(llm.messages, ensure_ascii=False)


def test_ask_valid_param_passes():
    called, _ = run([tc("sys.ask_missing_info", tool_name="ewallet.transfer", params=["amount"])])
    assert [c[0] for c in called] == ["sys.ask_missing_info"]


def test_ask_id_without_read():
    ask = tc("sys.ask_missing_info", tool_name="ewallet.transfer", params=["contact_id"])
    called, _ = run([ask])  # cờ mặc định tắt: cho hỏi
    assert [c[0] for c in called] == ["sys.ask_missing_info"]
    agent.BLOCK_ASK_ID_NO_READ = True
    try:
        called, _ = run([ask, tc("contacts.search", query="An"), ask])  # không lịch sử, chưa đọc: chặn; đọc rồi: cho hỏi
        assert [c[0] for c in called] == ["contacts.search", "sys.ask_missing_info"]
        called, _ = run([ask], history=[{"role": "user", "transcript": "a"}])  # có lịch sử: ID có thể đã nằm trong đó
        assert [c[0] for c in called] == ["sys.ask_missing_info"]
    finally:
        agent.BLOCK_ASK_ID_NO_READ = False


def test_repeat_after_warning_stops():
    ask = tc("sys.ask_missing_info", tool_name="contacts.search", params=["chat_id"])
    called, _ = run([ask, ask, tc("contacts.search", query="An")])
    assert called == []


def test_save_needs_keyword():
    called, _ = run([tc("news.save", article_id="a") + tc("news.save", article_id="b"), tc("contacts.search", query="An")],
                    transcript="có tin gì mới không")
    assert [c[0] for c in called] == ["contacts.search"]  # cả hai lệnh cùng lượt chỉ tính một lần báo
    called, _ = run([tc("news.save", article_id="a")], transcript="LƯU bài đó giúp")
    assert [c[0] for c in called] == ["news.save"]
    called, _ = run([tc("news.save", article_id="a")], transcript="luôn bài đó giúp")  # ASR nghe "lưu" thành "luôn"
    assert [c[0] for c in called] == ["news.save"]
    called, _ = run([tc("news.save", article_id="a")], transcript="ừ làm đi",
                    history=[{"role": "user", "transcript": "lưu bài đó nhé"}])
    assert [c[0] for c in called] == ["news.save"]
    called, _ = run([tc("news.save", article_id="a")], transcript="ừ làm đi",  # "luôn" trong lịch sử không tính
                    history=[{"role": "user", "transcript": "xem luôn tin mới nhé"}])
    assert called == []


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
