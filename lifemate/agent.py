"""Agent gọi tool — phần của Phong (vai B).

Hợp đồng (mục 6 của Hồ sơ chiến lược): run_agent(transcript, context, history, env, deadline, catalog).
- transcript: câu nói lượt hiện tại (ASR). history: các lượt trước; lượt user có "transcript" (ASR), lượt assistant có
  "text", "tool_calls", "tool_results". context: current_time, timezone, location, user_profile, installed_apps.
- catalog: nội dung <split>_tools_catalog.json ({"apps": [{"id", "tools": [{"name", "kind", "description", "parameters"}]}]});
  chỉ đưa cho LLM các tool có trong context["installed_apps"].
- Chỉ dùng env.validate(...) và env.call(...) (luật 1). Không gọi env.get_state() hay đọc thuộc tính nội bộ của env.
- Luật chặn lời gọi phải quyết định TRƯỚC khi env.call (luật 3); không cần trả về gì, script tự lấy env.get_tool_calls().
- Kiểm tra time.monotonic() < deadline trước mỗi bước và dừng khi hết giờ (luật 9).

Bản zero-shot: Qwen3-4B-Instruct-2507, định dạng <tool_call> gốc của chat template Qwen, greedy, fp16.
vLLM nếu cài được (Docker, Kaggle), không thì Transformers (môi trường agent; LIFEMATE_LLM_4BIT=1 để debug trên GPU 8 GB).
Vòng lặp: LLM đề xuất lời gọi → env.validate (sai thì cho sửa một lần) → luật chặn → env.call → đưa kết quả lại cho LLM.
Các cờ BLOCK_* bật/tắt từng luật chặn (mục 14.2) để đo trên validation.
"""
import json
import os
import random
import re
import time
import unicodedata
from datetime import datetime, timedelta

MODEL = os.environ.get("LIFEMATE_LLM", "Qwen/Qwen3-4B-Instruct-2507")
SEED = 2026
MAX_MODEL_LEN = 16384           # luật 10
MAX_NEW_TOKENS = 384            # một lượt sinh: vài <tool_call> hoặc chữ "XONG"
MIN_NEW_TOKENS = 48             # còn ít giờ hơn mức đủ sinh một <tool_call> thì dừng
DECODE_TPS = 12.0               # token/giây khi sinh trên T4 ở ngữ cảnh 10K (mục 7 Hồ sơ); máy chấm A30 nhanh hơn
KV_SPARE_TOKENS = 1024          # KV cache = MAX_MODEL_LEN + phần dư, không chiếm theo % GPU để chừa chỗ cho ASR
GMU_MARGIN_BYTES = 1 << 30      # chừa cho CUDA context của tiến trình vLLM khi tính gpu_memory_utilization
STEP_RESERVE = 3072             # token chừa cho các bước trong mẫu (lời gọi + kết quả tool)
MAX_STEPS = 8                   # số lượt sinh tối đa mỗi mẫu (mục 5, quyết định 3)
RESULT_CHARS = 4000             # cắt kết quả tool trong mẫu trước khi đưa lại cho LLM
HISTORY_RESULT_CHARS = (None, 2000, 600, 200)  # nén dần tool_results của lịch sử khi prompt quá dài
ASK_TOOL = "sys.ask_missing_info"
TRACE: list[dict] = []          # vết từng lượt sinh của mẫu gần nhất, chỉ để phân tích lỗi (analysis/eval_agent_gold.py)

BLOCK_AFTER_ASK = True          # 217/217 mẫu train: ask_missing_info luôn là lời gọi cuối
BLOCK_READ_IN_HISTORY = True    # 0/11 mẫu train gọi lại get_status khi lịch sử đã có kết quả
BLOCK_DUPLICATE_READ = True     # train không có mẫu nào lặp lệnh đọc y hệt (không áp cho lệnh ghi)
STOP_AFTER_READ_IN_BATCH = True  # LLM gọi nhiều tool một lượt: sau lệnh đọc thì dừng lượt đó để LLM xem kết quả rồi mới dùng ID

SYSTEM_PROMPT = """Bạn là LifeMate, trợ lý giọng nói tiếng Việt điều khiển các ứng dụng trên điện thoại của người dùng bằng cách gọi tool. Chỉ các lời gọi tool được chấm điểm; mọi lời gọi thừa hoặc sai đều bị trừ điểm.

Cách trả lời mỗi lượt: hoặc gọi tool (một hay nhiều khối <tool_call>), hoặc khi đã xong việc thì chỉ viết đúng một từ: XONG

Quy tắc:
1. Không gọi tool nào, trả lời XONG ngay, khi: không ứng dụng nào đã cài làm được yêu cầu; người dùng tự hủy giữa câu ("à thôi khỏi", "thôi không cần"); người dùng bảo đừng làm gì ("đừng tắt đèn, cứ để đó"); hoặc lời nói không phải một yêu cầu. Khi đó gọi cả tool đọc cũng là sai.
2. ID (device_id, contact_id, event_id, bill_id, account_id...) phải lấy từ kết quả tool trong cuộc trò chuyện này, kể cả kết quả ở các lượt trước. Không bao giờ đoán ID. Lịch sử đã có kết quả cần thiết thì dùng lại, không gọi lại tool đọc đó.
3. Chỉ gọi tool đọc khi cần: để lấy ID cho tool ghi, để kiểm tra điều kiện, hoặc khi người dùng hỏi thông tin. Không gọi tool đọc để kiểm tra lại trước khi tạo mới (ví dụ không xem danh sách báo thức hay nhắc nhở trước khi tạo). Tool đọc dạng danh sách (list, get_status, get_balance...) gọi với arguments {} trừ khi bắt buộc phải lọc.
4. Thiếu thông tin bắt buộc mà không suy ra được (kể cả khi tìm thấy nhiều kết quả không biết chọn cái nào, hoặc không tìm thấy): gọi sys.ask_missing_info với tool_name là tool định gọi và params là tên các tham số bắt buộc còn thiếu, đúng tên trong schema; đây luôn là lời gọi cuối cùng. Yêu cầu gồm nhiều việc thì làm xong các việc đủ thông tin trước, hỏi sau cùng.
5. Người dùng tự sửa lời ("5 giờ, à không, 5 rưỡi") thì dùng giá trị nói sau cùng.
6. Ngày giờ theo ISO 8601 có múi giờ, ví dụ "2026-11-11T05:30:00+07:00"; ngày đơn "2026-11-28". "Mai", "tối nay", "thứ Sáu tuần này" tính từ thời điểm hiện tại. Số tiền là số nguyên đồng, ví dụ "năm trăm nghìn" là 500000.
7. Yêu cầu có điều kiện ("nếu mai mưa thì..."): gọi tool đọc để kiểm tra trước; điều kiện sai thì dừng, không làm phần hành động.
8. Ô văn bản tự do (nội dung tin nhắn, tiêu đề, ghi chú, địa chỉ): chép gần nguyên văn lời người dùng, không thêm thắt. "Nhà", "công ty" là địa chỉ trong hồ sơ người dùng. Tham số tùy chọn (nhãn, ghi chú, phương thức thanh toán, bộ lọc...) chỉ điền khi người dùng nói rõ, không tự thêm.
9. Tạo nhiều mục thì tạo theo đúng thứ tự người dùng nói. Kết quả có "done": false hoặc "ok": false thì đừng lặp lại y hệt lời gọi đó."""

_WEEKDAYS = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


def nfc(text) -> str:
    return unicodedata.normalize("NFC", text or "")


def _dumps(obj, limit=None) -> str:
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return s if limit is None or len(s) <= limit else s[:limit] + "…(cắt bớt)"


def _nfc_deep(obj):
    if isinstance(obj, str):
        return nfc(obj)
    if isinstance(obj, list):
        return [_nfc_deep(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _nfc_deep(v) for k, v in obj.items()}
    return obj


# ---------- Catalog → function cho chat template Qwen ----------

def _clean(node):
    """Bỏ khóa x-* (x-ref thành lời nhắc trong description nếu chưa có)."""
    if isinstance(node, list):
        return [_clean(v) for v in node]
    if not isinstance(node, dict):
        return node
    out = {k: _clean(v) for k, v in node.items() if not k.startswith("x-")}
    if "x-ref" in node and "lấy từ" not in out.get("description", ""):
        out["description"] = (out.get("description", "") + " (ID lấy từ kết quả tool đọc, không đoán)").strip()
    return out


def to_function(tool: dict) -> dict:
    params = tool.get("parameters") or {"type": "object", "properties": {}}
    desc = tool.get("description", "")
    kind = {"read": "đọc", "write": "ghi"}.get(tool.get("kind"))
    if kind:
        desc = f"({kind}) {desc}"
    if params.get("x-one-of"):
        groups = " | ".join("+".join(g) if isinstance(g, list) else str(g) for g in params["x-one-of"])
        desc += f". Cần một trong: {groups}"
    return {"type": "function", "function": {"name": tool["name"], "description": desc, "parameters": _clean(params)}}


def tools_for(context: dict, catalog: dict) -> list[dict]:
    """Tool được phép cho một mẫu: sys.ask_missing_info trước (giống nhau mọi mẫu, tốt cho prefix cache), rồi tool
    của app đã cài theo thứ tự catalog để các mẫu cài cùng app đầu dùng chung prefix."""
    installed = {t if isinstance(t, str) else t.get("name")
                 for spec in (context.get("installed_apps") or {}).values() for t in spec.get("tools", [])}
    ask, others = [], []
    for app in catalog.get("apps", []):
        for tool in app.get("tools", []):
            if tool["name"] == ASK_TOOL:
                ask.append(tool)
            elif tool["name"] in installed:
                others.append(tool)
    return ask + others


# ---------- LLM: nạp một lần, greedy ----------

_LLM = None
_LLM_ERROR = None


def _set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


class _LLMBackend:
    def __init__(self, model: str):
        from transformers import AutoTokenizer
        _set_seed(SEED)
        self.tok = AutoTokenizer.from_pretrained(model)
        backend = os.environ.get("LIFEMATE_LLM_BACKEND", "auto")
        if backend in ("auto", "vllm"):
            try:
                from vllm import LLM, SamplingParams
            except ImportError:
                if backend == "vllm":
                    raise
            else:
                self.kind = "vllm"
                # ASR nạp trước và dùng chung GPU: gpu_memory_utilization=0.8 làm Whisper hết bộ nhớ trên T4 (70/300
                # mẫu, 28/10). Đặt KV cache đúng cỡ cần cho một chuỗi 16K, chạy một chuỗi mỗi lần, prefill theo khúc
                # 4096 token để giảm bộ nhớ activation; phần còn lại của GPU để cho ASR.
                # vLLM 0.32 vẫn đòi bộ nhớ trống lúc khởi động >= gpu_memory_utilization × tổng (mặc định 0,92) dù đã
                # đặt kv_cache_memory_bytes (gmu khi đó không quyết định cỡ KV cache); ASR nạp trước nên T4 chỉ còn
                # 12,7/14,6 GiB trống và vLLM không khởi động được (Kaggle 28/10, cả 300 mẫu). Lấy gmu theo bộ nhớ trống.
                import torch
                from transformers import AutoConfig
                cfg = AutoConfig.from_pretrained(model)
                head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
                kv_bytes = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * 2  # K và V, fp16
                free, total = torch.cuda.mem_get_info()
                self.llm = LLM(model=model, dtype="half", max_model_len=MAX_MODEL_LEN, seed=SEED,
                               enable_prefix_caching=True, max_num_seqs=1, max_num_batched_tokens=4096,
                               kv_cache_memory_bytes=kv_bytes * (MAX_MODEL_LEN + KV_SPARE_TOKENS),
                               gpu_memory_utilization=min(0.9, (free - GMU_MARGIN_BYTES) / total))
                self.sampling = lambda n: SamplingParams(temperature=0, max_tokens=n, seed=SEED)
                return
        import torch
        from transformers import AutoModelForCausalLM
        kw = {"dtype": torch.float16, "device_map": "auto"}
        if os.environ.get("LIFEMATE_LLM_4BIT") == "1":  # chỉ để debug trên GPU nhỏ, không dùng làm điểm chính thức
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        self.kind = "hf"
        self.model = AutoModelForCausalLM.from_pretrained(model, **kw).eval()

    def encode(self, messages: list[dict], tools: list[dict]) -> list[int]:
        text = self.tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def generate(self, ids: list[int], max_new_tokens: int = MAX_NEW_TOKENS) -> tuple[str, int]:
        """Trả về (văn bản sinh ra, số token sinh ra)."""
        if self.kind == "vllm":
            from vllm.inputs import TokensPrompt
            out = self.llm.generate(TokensPrompt(prompt_token_ids=ids), self.sampling(max_new_tokens), use_tqdm=False)
            return out[0].outputs[0].text, len(out[0].outputs[0].token_ids)
        import torch
        inputs = torch.tensor([ids], device=self.model.device)
        with torch.no_grad():
            out = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
                                      max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, len(ids):], skip_special_tokens=True), out.shape[1] - len(ids)


def get_llm() -> _LLMBackend:
    """Nạp LLM một lần. Nạp hỏng thì các mẫu sau báo lỗi ngay thay vì nạp lại: vLLM nạp mất 70–165 giây, không kịp
    trong giờ của một mẫu, và mỗi lần nạp hỏng còn giữ lại bộ nhớ GPU (Kaggle 28/10: 75 mẫu quá 30 giây vì nạp lại)."""
    global _LLM, _LLM_ERROR
    if _LLM_ERROR is not None:
        raise RuntimeError(f"LLM đã nạp hỏng ở lần đầu, không nạp lại: {_LLM_ERROR!r}") from None
    if _LLM is None:
        try:
            _LLM = _LLMBackend(MODEL)
        except Exception as e:
            _LLM_ERROR = e
            raise
    return _LLM


def warmup() -> None:
    """Nạp LLM và chạy thử prompt ngắn, prompt dài, prompt trúng prefix cache để biên dịch kernel trước vòng lặp."""
    llm = get_llm()
    filler = "Bật đèn phòng khách, tắt quạt phòng ngủ, đặt báo thức sáu giờ sáng mai. " * 400
    for text in ("Xin chào", filler + "Tắt đèn", filler + "Bật đèn"):
        ids = llm.encode([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}], [])
        llm.generate(ids[: MAX_MODEL_LEN - 64], max_new_tokens=16)


# ---------- Prompt ----------

def _context_block(context: dict) -> str:
    lines = []
    now = context.get("current_time")
    try:
        t = datetime.fromisoformat(now)
        tomorrow = t + timedelta(days=1)
        lines.append(f"Thời điểm hiện tại: {now} ({_WEEKDAYS[t.weekday()]}); ngày mai: {tomorrow.date()} "
                     f"({_WEEKDAYS[tomorrow.weekday()]})")
    except (TypeError, ValueError):
        lines.append(f"Thời điểm hiện tại: {now}")
    if context.get("timezone"):
        lines.append(f"Múi giờ: {context['timezone']}")
    if context.get("location"):
        lines.append(f"Vị trí: {_dumps(context['location'])}")
    if context.get("user_profile"):
        lines.append(f"Hồ sơ người dùng: {_dumps(context['user_profile'])}")
    return "\n".join(lines)


def _history_messages(history: list[dict], result_chars) -> list[dict]:
    msgs = []
    for turn in history:
        if turn.get("role") == "user":
            msgs.append({"role": "user", "content": nfc(turn.get("transcript") or turn.get("text") or "")})
        elif turn.get("role") == "assistant":
            calls = [c for c in turn.get("tool_calls") or [] if isinstance(c, dict) and "name" in c]
            results = turn.get("tool_results") or []
            if calls:
                msgs.append({"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {"name": c["name"], "arguments": c.get("arguments") or {}}}
                    for c in calls]})
                for i in range(len(calls)):
                    msgs.append({"role": "tool", "content": _dumps(results[i] if i < len(results) else {}, result_chars)})
            msgs.append({"role": "assistant", "content": nfc(turn.get("text") or "")})
    return msgs


def _user_turn_starts(history: list[dict]) -> list[int]:
    return [i for i, t in enumerate(history) if t.get("role") == "user"]


def build_prompt(llm, transcript, context, history, tools) -> tuple[list[dict], list[int]]:
    """Dựng prompt vừa ngữ cảnh 16K: nén tool_results của lịch sử, rồi bỏ dần các lượt cũ nhất (không cắt schema)."""
    budget = MAX_MODEL_LEN - MAX_NEW_TOKENS - STEP_RESERVE
    final = {"role": "user", "content": f"{_context_block(context)}\n\nNgười dùng nói: {nfc(transcript)}"}
    starts = [0] + _user_turn_starts(history)[1:] + [len(history)]
    for start in starts:
        for chars in HISTORY_RESULT_CHARS:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, *_history_messages(history[start:], chars), final]
            ids = llm.encode(msgs, tools)
            if len(ids) <= budget:
                return msgs, ids
    return msgs, ids


# ---------- Đọc đầu ra ----------

def parse_tool_calls(text: str) -> list[dict]:
    """Đọc các khối <tool_call>{"name":..., "arguments":...}</tool_call> của Qwen."""
    calls = []
    for raw in _TOOL_CALL_RE.findall(text or ""):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        name, args = obj.get("name"), obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                continue
        if isinstance(name, str) and isinstance(args, dict):
            calls.append({"name": name, "arguments": _nfc_deep(args)})
    return calls


def _key(name: str, args: dict) -> str:
    return name + json.dumps(args or {}, sort_keys=True, ensure_ascii=False)


# ---------- Vòng lặp ----------

def run_agent(transcript: str, context: dict, history: list[dict], env, deadline: float, catalog: dict) -> None:
    """Đọc yêu cầu, gọi tool qua env. Không cần trả về gì."""
    history = history or []
    tool_specs = tools_for(context, catalog)
    kinds = {t["name"]: t.get("kind") for t in tool_specs}
    tools = [to_function(t) for t in tool_specs]
    llm = get_llm()
    messages, ids = build_prompt(llm, transcript, context, history, tools)
    TRACE.clear()
    TRACE.append({"prompt_tokens": len(ids)})

    history_reads = {_key(c["name"], c.get("arguments")) for t in history if t.get("role") == "assistant"
                     for c in t.get("tool_calls") or [] if isinstance(c, dict) and kinds.get(c.get("name")) == "read"}
    done_reads: set[str] = set()
    retried = False
    gen_time = 0.0

    for _ in range(MAX_STEPS):
        # Không bắt đầu lượt sinh mới nếu lượt trước cho thấy sẽ vượt hạn chót, và chỉ cho sinh số token kịp xong
        # trước hạn chót theo tốc độ đo được (một lượt sinh dài không ngắt giữa chừng được; luật 9)
        remaining = deadline - time.monotonic()
        max_new = min(MAX_NEW_TOKENS, int((remaining - 1.0) * DECODE_TPS))
        if remaining <= gen_time or max_new < MIN_NEW_TOKENS or len(ids) + max_new > MAX_MODEL_LEN:
            return
        t0 = time.monotonic()
        out, n_out = llm.generate(ids, max_new)
        calls = parse_tool_calls(out)
        gen_time = time.monotonic() - t0
        TRACE.append({"out": out, "s": round(gen_time, 2), "n": n_out, "max_new": max_new})
        if not calls:  # XONG, hoặc không đọc được lời gọi nào
            return

        executed, feedback = [], []
        for call in calls:
            name, args = call["name"], call["arguments"]
            # Kiểm tra schema trước khi chạy (mục 14.1): validate không ghi log; sai thì cho LLM sửa một lần
            v = env.validate(name, args)
            if not v.get("ok", False):
                TRACE.append({"invalid": call, "error": v.get("error")})
                if retried:
                    return
                retried = True
                executed.append(call)
                feedback.append({"ok": False, "error": v.get("error"), "note": "lời gọi chưa được thực hiện. Gọi lại cho đúng "
                                 "schema, tự suy ra giá trị từ lời người dùng và thời điểm hiện tại; chỉ hỏi lại khi "
                                 "người dùng thật sự không nói"})
                break
            # Luật chặn (mục 14.2): quyết định TRƯỚC env.call, lời gọi bị chặn không bao giờ vào log (luật 3)
            key = _key(name, args)
            if kinds.get(name) == "read" and ((BLOCK_READ_IN_HISTORY and key in history_reads)
                                              or (BLOCK_DUPLICATE_READ and key in done_reads)):
                TRACE.append({"blocked": call})
                executed.append(call)
                feedback.append({"ok": False, "note": "kết quả lệnh đọc này đã có ở trên, dùng lại, không gọi lại"})
                continue
            if time.monotonic() >= deadline:
                return
            result = env.call(name, args)
            executed.append(call)
            feedback.append(result)
            if name == ASK_TOOL and BLOCK_AFTER_ASK:
                return
            if kinds.get(name) == "read":
                done_reads.add(key)
                if STOP_AFTER_READ_IN_BATCH:
                    break

        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in executed]})
        messages.extend({"role": "tool", "content": _dumps(r, RESULT_CHARS)} for r in feedback)
        ids = llm.encode(messages, tools)
