"""Test chống tràn ngữ cảnh của lifemate/agent.py, không cần GPU: LLM và env giả, tokenizer Qwen thật, catalog train.

    HF_HUB_OFFLINE=1 uv run python analysis/test_prompt_overflow.py

Dựng ngữ cảnh tổng hợp từ catalog train với 18, 25, 30, 40, 46 app, có và không có lịch sử dài. Không dùng gì của public test
(luật 4, buổi Zoom 3/11). Đặt LIFEMATE_TRAIN nếu thư mục train không nằm ở ../data/lifemate/train+public_test/train.
"""
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lifemate import agent  # noqa: E402

TRAIN = Path(os.environ.get("LIFEMATE_TRAIN", REPO.parent / "data/lifemate/train+public_test/train"))
assert "test" not in TRAIN.name  # luật 4
CATALOG = json.load(open(TRAIN / "train_tools_catalog.json", encoding="utf-8"))
APPS = {a["id"]: a for a in CATALOG["apps"]}
NON_SYS = [a for a in APPS if a != "sys"]
BASE = {k: v for k, v in json.loads(open(TRAIN / "train.jsonl", encoding="utf-8").readline())["context"].items()
        if k != "installed_apps"}
LIMIT = agent.MAX_MODEL_LEN - agent.MIN_NEW_TOKENS
ASK = agent.ASK_TOOL
SIZES = (18, 25, 30, 40, 46)
_TOK = []


def tok():
    if not _TOK:
        from transformers import AutoTokenizer
        _TOK.append(AutoTokenizer.from_pretrained(agent.MODEL))
    return _TOK[0]


class FakeEnv:
    def __init__(self):
        self.called = []

    def validate(self, name, args):
        return {"ok": True}

    def call(self, name, args):
        self.called.append((name, args))
        return {"ok": True}


class TokenLLM:
    """Encode bằng tokenizer thật. Tốc độ mặc định tức thời; speed=(a, b, c) theo mô hình thời gian của _LLMBackend."""
    encode = agent._LLMBackend.encode
    last_cached = 0

    def __init__(self, turns=(), speed=(0.0, 0.0, 1e-4)):
        self.tok = tok()
        self.turns = list(turns)
        self.speed = speed
        self.calls = []

    def generate(self, ids, max_new_tokens=agent.MAX_NEW_TOKENS, ignore_eos=False):
        self.calls.append((list(ids), max_new_tokens))
        return (self.turns.pop(0) if self.turns else "XONG"), 1

    def cached_tokens(self, ids):
        return 0

    def prefill_seconds(self, ids):
        a, b, _ = self.speed
        return a * len(ids) + b * len(ids) ** 2

    def decode_seconds(self, n_ctx):
        return self.speed[2]

    def text(self, ids):
        return self.tok.decode(ids)


class SizedLLM(TokenLLM):
    """Bỏ qua nội dung: encode trả về độ dài lần lượt theo sizes (hết danh sách thì giữ độ dài cuối)."""

    def __init__(self, sizes, turns=()):
        self.tok = None
        self.turns = list(turns)
        self.speed = (0.0, 0.0, 1e-4)
        self.calls = []
        self.sizes = list(sizes)

    def encode(self, messages, tools):
        n = self.sizes.pop(0) if len(self.sizes) > 1 else self.sizes[0]
        return [0] * n


def tc(name, **args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"


def context_for(apps, catalog=None):
    catalog = catalog or CATALOG
    by_id = {a["id"]: a for a in catalog["apps"]}
    return dict(BASE, installed_apps={a: {"tools": [t["name"] for t in by_id[a]["tools"]]} for a in [*apps, "sys"]})


def pick_apps(n, how):
    if how == "catalog":
        return NON_SYS[:n]
    if how == "random":
        return random.Random(2026 + n).sample(NON_SYS, min(n, len(NON_SYS)))
    size = {a: sum(len(json.dumps(t, ensure_ascii=False)) for t in APPS[a]["tools"]) for a in NON_SYS}
    return sorted(NON_SYS, key=lambda a: -size[a])[:n]


def long_history(apps, rounds=10, chars=6000):
    """Lịch sử dài: mỗi lượt có một lời gọi đọc với kết quả lớn, đúng dạng history mà predict.py truyền vào."""
    reads = [t["name"] for a in apps for t in APPS[a]["tools"] if t["kind"] == "read"]
    history = []
    for i in range(rounds):
        name = reads[i % len(reads)]
        history += [{"role": "user", "transcript": f"Yêu cầu số {i} của người dùng"},
                    {"role": "assistant", "text": f"Dạ xong việc {i} ạ.", "tool_calls": [{"name": name, "arguments": {}}],
                     "tool_results": [{"ok": True, "rows": ["bản ghi " + str(i) * 8] * (chars // 18)}]}]
    return history


def run(apps, transcript="Bật đèn phòng khách giúp tôi", history=(), turns=(), llm=None, limit=3600.0, catalog=None):
    llm = llm or TokenLLM(turns)
    env = FakeEnv()
    agent.get_llm = lambda: llm
    t0 = time.perf_counter()
    agent.run_agent(transcript, context_for(apps, catalog), list(history), env, time.monotonic() + limit, catalog or CATALOG)
    return llm, env, time.perf_counter() - t0


def trimmed():
    return [t for t in agent.TRACE if "trimmed_tools" in t]


def tool_names_in(llm, ids, names):
    text = llm.text(ids)
    return {n for n in names if f'"{n}"' in text}


ALL_NAMES = [t["name"] for a in CATALOG["apps"] for t in a["tools"]]


def test_every_size_fits_without_error():
    print(f"  {'app':>3} {'chọn app':<8} {'lịch sử':<7} {'token':>6} {'tool':>4} {'max_new':>7} {'giây':>5} bớt")
    for n in SIZES:
        for how in ("catalog", "random", "largest"):
            apps = pick_apps(n, how)
            for label, history in (("không", []), ("dài", long_history(apps))):
                llm, _, seconds = run(apps, history=history)
                ids, max_new = llm.calls[0]
                names = tool_names_in(llm, ids, ALL_NAMES)
                print(f"  {n:>3} {how:<8} {label:<7} {len(ids):>6} {len(names):>4} {max_new:>7} {seconds:>5.2f} {'có' if trimmed() else ''}")
                assert len(ids) <= LIMIT and max_new >= agent.MIN_NEW_TOKENS
                assert ASK in names
                if trimmed():
                    assert len(ids) <= agent.PROMPT_BUDGET
    assert run(pick_apps(46, "catalog"))[0] and trimmed(), "46 app phải vào nhánh bớt schema"
    assert run(pick_apps(18, "largest"))[0] and not trimmed(), "18 app không được bớt schema"


def test_no_train_sample_reaches_trim():
    """Cả 1.545 mẫu train (gồm val): bỏ hết lịch sử mà prompt vẫn trong ngân sách, nên nhánh bớt schema không chạy."""
    llm = TokenLLM()
    sizes = {}
    for item in map(json.loads, open(TRAIN / "train.jsonl", encoding="utf-8")):
        tools = [agent.to_function(t) for t in agent.tools_for(item["context"], CATALOG)]
        sizes[item["id"]] = len(agent.build_prompt(llm, item["audio_text"], item["context"], [], tools)[1])
    print(f"  {len(sizes)} mẫu, không lịch sử: lớn nhất {max(sizes.values())} token, ngân sách {agent.PROMPT_BUDGET}")
    assert max(sizes.values()) <= agent.PROMPT_BUDGET


def test_no_trim_keeps_every_tool():
    apps = pick_apps(18, "largest")
    llm, _, _ = run(apps)
    expected = {t["name"] for a in [*apps, "sys"] for t in APPS[a]["tools"]}
    assert tool_names_in(llm, llm.calls[0][0], ALL_NAMES) == expected


def test_schema_stays_trimmed_on_later_steps():
    llm, env, _ = run(NON_SYS, transcript="Xem giúp tôi số dư tài khoản ngân hàng", turns=[tc("banking.get_balance")])
    assert trimmed() and env.called == [("banking.get_balance", {})]
    first, second = (tool_names_in(llm, ids, ALL_NAMES) for ids, _ in llm.calls[:2])
    assert first == second and len(first) < len(ALL_NAMES)
    assert len(llm.calls[1][0]) <= LIMIT


def test_keeps_ask_history_and_matching_apps():
    history = [{"role": "user", "transcript": "Gọi cho mẹ"},
               {"role": "assistant", "text": "", "tool_calls": [{"name": "phone.get_recent", "arguments": {}},
                                                                {"name": ASK, "arguments": {"tool_name": "fuel_price.get", "params": ["x"]}}],
                "tool_results": [{"ok": True}, {"ok": True}]}]
    # Thuê xe đạp và đặt giữ sách: hai app ở cuối catalog, nên đứng cuối nếu bớt theo thứ tự catalog
    llm, _, _ = run(NON_SYS, transcript="Thuê giúp tôi một xe đạp rồi đặt giữ cuốn sách đó", history=history)
    assert trimmed()
    names = {n.split(".")[0] for n in tool_names_in(llm, llm.calls[0][0], ALL_NAMES)}
    assert {"sys", "phone", "fuel_price", "bike_rental", "library"} <= names, names
    assert len(names) < len(APPS)


def test_read_in_history_allowed_only_after_trim():
    history = [{"role": "user", "transcript": "Xem số dư"},
               {"role": "assistant", "text": "Dạ.", "tool_calls": [{"name": "banking.get_balance", "arguments": {}}],
                "tool_results": [{"ok": True, "balance": 1}]}]
    turn = [tc("banking.get_balance")]
    _, env, _ = run(NON_SYS, history=history, turns=turn)
    assert trimmed() and env.called == [("banking.get_balance", {})], "đã bỏ lịch sử thì phải được đọc lại"
    _, env, _ = run(["banking", "contacts"], history=history, turns=turn)
    assert not trimmed() and env.called == [], "chưa bớt schema thì luật đọc lại giữ nguyên"


def test_kinds_and_specs_stay_full_after_trim():
    transcript = "Bật đèn phòng khách giúp tôi"
    specs = agent.tools_for(context_for(NON_SYS), CATALOG)
    llm, _, _ = run(NON_SYS, transcript=transcript)
    seen = tool_names_in(llm, llm.calls[0][0], ALL_NAMES)
    dropped = [t for t in specs if t["name"] not in seen]
    read = next(t["name"] for t in dropped if t["kind"] == "read")
    write = next(t["name"] for t in dropped if t["kind"] == "write")
    _, env, _ = run(NON_SYS, transcript=transcript, turns=[tc(read), tc(read)])
    assert env.called == [(read, {})], "lệnh đọc trùng của app đã bớt vẫn phải bị chặn (kinds đầy đủ)"
    _, env, _ = run(NON_SYS, transcript=transcript, turns=[tc(ASK, tool_name=write, params=["khong_co_tham_so_nay"])])
    assert env.called == [] and any("blocked_rule" in t for t in agent.TRACE), "hỏi tham số không có của app đã bớt vẫn bị chặn (specs đầy đủ)"


def test_max_new_shrinks_to_fit_context():
    near = agent.MAX_MODEL_LEN - 100
    llm, _, _ = run(["banking"], llm=SizedLLM([1000, near], turns=[tc("banking.get_balance")]))
    assert [m for _, m in llm.calls] == [agent.MAX_NEW_TOKENS, 100]
    edge = agent.MAX_MODEL_LEN - agent.MIN_NEW_TOKENS
    llm, _, _ = run(["banking"], llm=SizedLLM([1000, edge], turns=[tc("banking.get_balance")]))
    assert [m for _, m in llm.calls] == [agent.MAX_NEW_TOKENS, agent.MIN_NEW_TOKENS]
    llm, _, _ = run(["banking"], llm=SizedLLM([1000, edge + 1], turns=[tc("banking.get_balance")]))
    assert len(llm.calls) == 1 and agent.TRACE[-1].get("stop") == "context"


def test_time_alone_does_not_trim():
    """Vừa token mà không kịp giờ (chuyện thường ngày trên T4): giữ đúng hành vi cũ, không bớt schema."""
    llm, _, _ = run(pick_apps(18, "largest"), limit=0.5, llm=TokenLLM(speed=(1.0, 0.0, 1e-4)))
    assert not trimmed() and not llm.calls and agent.TRACE[-1].get("stop") == "time"


def test_overflow_trims_until_time_fits():
    """Tốc độ T4 đo trong warmup kernel 25 s (prefill 2.048 token 2,32 s, 8.192 token 28,98 s; sinh 13 token/giây, hệ số 1,05)."""
    b = (28.98 / 8192 - 2.32 / 2048) / (8192 - 2048)
    a = 2.32 / 2048 - b * 2048
    llm, _, _ = run(NON_SYS, limit=22.0, llm=TokenLLM(speed=(1.05 * a, 1.05 * b, 1.05 / 13.2)))
    assert trimmed() and llm.calls, "phải còn sinh được trong giờ"
    ids, max_new = llm.calls[0]
    print(f"  T4, còn 22 s: giữ {len(tool_names_in(llm, ids, ALL_NAMES))} tool, {len(ids)} token, max_new {max_new}")
    assert len(ids) < agent.PROMPT_BUDGET and max_new >= agent.MIN_NEW_TOKENS


def test_huge_context_stops_without_error():
    ctx_profile = {"ghi_chu": "hồ sơ rất dài " * 12000}
    llm = TokenLLM()
    agent.get_llm = lambda: llm
    context = dict(context_for(NON_SYS), user_profile=ctx_profile)
    agent.run_agent("Bật đèn", context, [], FakeEnv(), time.monotonic() + 3600, CATALOG)
    assert not llm.calls and agent.TRACE[-1].get("stop") == "context"
    assert any(t.get("trimmed_tools") == 1 for t in agent.TRACE), "chỉ còn sys.ask_missing_info"


def weird_catalog():
    weird = {"id": "app_la", "tools": [
        {"name": "app_la.thieu_parameters", "kind": "read", "description": "Thiếu parameters"},
        {"name": "app_la.parameters_none", "kind": "read", "description": "d", "parameters": None},
        {"name": "app_la.parameters_list", "kind": "read", "description": "d", "parameters": [1]},
        {"name": "app_la.thieu_kind", "description": "Thiếu kind", "parameters": {"type": "object", "properties": {}}},
        {"name": "app_la.thieu_mo_ta", "kind": "write", "parameters": {"type": "object", "properties": {}}},
        {"name": "app_la.mo_ta_none", "description": None, "parameters": {"x-one-of": [["a"], ["b"]], "properties": {}}},
        {"name": "app_la.one_of_long", "kind": "write", "description": "d", "parameters": {"type": "object", "x-one-of": [["a", ["b", "c"]], ["d"]],
                                                                                         "properties": {"a": {"type": "string"}}}},
        {"name": "app_la.one_of_so", "kind": "write", "description": "d", "parameters": {"x-one-of": [[1, 2], "z"], "properties": {}}},
        {"name": "app_la.one_of_int", "kind": "write", "description": "d", "parameters": {"x-one-of": 5, "properties": {}}},
        {"name": "app_la.xref_none", "kind": "write", "description": "d", "parameters": {"properties": {
            "id": {"type": "string", "x-ref": "contacts.contacts", "description": None}}}},
        {"name": "app_la.xref_so", "kind": "write", "description": "d", "parameters": {"properties": {"id": {"x-ref": "y.z", "description": 7}}}},
        {"name": "app_la.enum_dai", "kind": "write", "description": "Enum dài", "parameters": {"type": "object", "properties": {
            "loai": {"type": "string", "enum": [f"gia_tri_{i}" for i in range(12000)]}}}},
    ]}
    return {"apps": [*CATALOG["apps"][:-1], weird, CATALOG["apps"][-1]]}


def test_flat_one_of_text_unchanged():
    fn = agent.to_function(next(t for t in APPS["contacts"]["tools"] if t["name"] == "contacts.update"))["function"]
    assert fn["description"].endswith(". Cần một trong: phone | email"), fn["description"]


def test_weird_schemas_do_not_break():
    catalog = weird_catalog()
    for tool in catalog["apps"][-2]["tools"]:
        fn = agent.to_function(tool)
        assert fn["function"]["name"] == tool["name"] and json.dumps(fn)
    assert "a+['b', 'c'] | d" in agent.to_function(catalog["apps"][-2]["tools"][6])["function"]["description"]
    # App lạ có enum rất dài đẩy prompt vượt ngân sách dù chỉ cài vài app; không khớp lời nói thì bị bớt
    llm, _, _ = run(["banking", "contacts", "app_la"], catalog=catalog, transcript="Xem số dư tài khoản ngân hàng")
    assert trimmed()
    ids, max_new = llm.calls[0]
    names = tool_names_in(llm, ids, [t["name"] for a in catalog["apps"] for t in a["tools"]])
    assert "banking.get_balance" in names and "app_la.enum_dai" not in names and len(ids) <= agent.PROMPT_BUDGET
    # Bỏ riêng tool enum dài thì mọi schema lạ còn lại vẫn qua được chat template thật
    lean = {"apps": [*CATALOG["apps"][:-1], {"id": "app_la", "tools": catalog["apps"][-2]["tools"][:-1]}, CATALOG["apps"][-1]]}
    llm, _, _ = run(["banking", "app_la"], catalog=lean)
    assert not trimmed()
    assert {t["name"] for t in lean["apps"][-2]["tools"]} <= tool_names_in(llm, llm.calls[0][0], [t["name"] for t in lean["apps"][-2]["tools"]])


def test_rank_does_not_depend_on_hash_seed():
    code = (f"import json, sys; sys.path.insert(0, {str(REPO)!r})\n"
            "from lifemate import agent\n"
            f"cat = json.load(open({str(TRAIN / 'train_tools_catalog.json')!r}, encoding='utf-8'))\n"
            "ctx = {'installed_apps': {a['id']: {'tools': [t['name'] for t in a['tools']]} for a in cat['apps']}}\n"
            "specs = agent.tools_for(ctx, cat)\n"
            "for s in ('Bật đèn phòng khách và đặt báo thức sáu giờ', 'Chuyển tiền cho mẹ rồi nhắn tin báo mẹ', 'thời tiết mai thế nào, đặt xe đi sân bay'):\n"
            "    print(agent.rank_apps(specs, s, []))\n")
    outs = {subprocess.run([sys.executable, "-c", code], env=dict(os.environ, PYTHONHASHSEED=seed), check=True,
                           capture_output=True, text=True).stdout for seed in ("1", "2", "3")}
    assert len(outs) == 1, outs


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
            print("ok", name)
    print("Qua hết")
