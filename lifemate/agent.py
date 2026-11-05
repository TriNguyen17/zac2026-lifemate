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
Giờ cho mỗi lượt sinh: warmup() đo tốc độ prefill và sinh trên GPU đang chạy; trước mỗi lượt, ước thời gian prefill phần
prompt chưa có trong prefix cache rồi chỉ cho sinh số token kịp xong trước hạn chót (bước đầu nén lịch sử nếu cần).
Cài quá nhiều app: bỏ hết lịch sử mà prompt vẫn vượt PROMPT_BUDGET thì bớt schema theo từng app (trim_tools).
"""
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timedelta

MODEL = os.environ.get("LIFEMATE_LLM", "Qwen/Qwen3-4B-Instruct-2507")
SEED = 2026
MAX_MODEL_LEN = 16384           # luật 10
MAX_NEW_TOKENS = 384            # một lượt sinh: vài <tool_call> hoặc chữ "XONG"
MIN_NEW_TOKENS = 48             # còn ít giờ hơn mức đủ sinh một <tool_call> thì dừng
PLAN_NEW_TOKENS = 96            # chọn độ nén lịch sử ở bước đầu sao cho còn giờ sinh khoảng hai lời gọi tool
TIME_MARGIN = 1.0               # giây chừa trước hạn chót cho mỗi lượt sinh
SPEED_SAFETY = 1.05             # nhân thời gian ước lượng cho phần sai số của phép đo trong warmup()
SPEED_POINTS = (2048, 8192)     # warmup() đo prefill và sinh ở hai độ dài ngữ cảnh này trên GPU đang chạy
DECODE_PROBE = 32               # số token sinh khi đo tốc độ sinh
CACHE_BLOCK = 16                # vLLM chỉ dùng lại KV của các khối đủ 16 token
KV_SPARE_TOKENS = 1024          # KV cache = MAX_MODEL_LEN + phần dư, không chiếm theo % GPU để chừa chỗ cho ASR
GMU_MARGIN_BYTES = 1 << 30      # chừa cho CUDA context của tiến trình vLLM khi tính gpu_memory_utilization
STEP_RESERVE = 3072             # token chừa cho các bước trong mẫu (lời gọi + kết quả tool)
PROMPT_BUDGET = MAX_MODEL_LEN - MAX_NEW_TOKENS - STEP_RESERVE   # prompt lượt đầu dài hơn mức này thì nén lịch sử, rồi bớt schema
MAX_STEPS = 8                  # số lượt sinh tối đa mỗi mẫu (mục 5, quyết định 3)
RESULT_CHARS = 4000             # cắt kết quả tool trong mẫu trước khi đưa lại cho LLM
HISTORY_RESULT_CHARS = (None, 2000, 600, 200)  # nén dần tool_results của lịch sử khi prompt quá dài
ASK_TOOL = "sys.ask_missing_info"
TRACE: list[dict] = []          # vết từng lượt sinh của mẫu gần nhất, chỉ để phân tích lỗi (analysis/eval_agent_gold.py)

BLOCK_AFTER_ASK = True          # 217/217 mẫu train: ask_missing_info luôn là lời gọi cuối
BLOCK_READ_IN_HISTORY = True    # 0/11 mẫu train gọi lại get_status khi lịch sử đã có kết quả
BLOCK_DUPLICATE_READ = True     # train không có mẫu nào lặp lệnh đọc y hệt (không áp cho lệnh ghi)
STOP_AFTER_READ_IN_BATCH = True  # LLM gọi nhiều tool một lượt: sau lệnh đọc thì dừng lượt đó để LLM xem kết quả rồi mới dùng ID
# Bốn luật dưới đây đếm trên nhãn train_ids bằng analysis/block_rule_counts.py; không có lời gọi gold nào của train_ids hay val vi phạm
BLOCK_PAST_TIME = True          # lệnh đặt lịch mà thời gian đã qua: dừng mẫu (0/361 tham số thời gian gold đã qua)
BLOCK_ASK_BAD_PARAM = True      # hỏi tham số không có trong schema của tool (0/186 lời hỏi gold)
BLOCK_ASK_ID_NO_READ = False    # tắt vì +0,00 trên gold v1 (mục 14.2). Chưa có lịch sử, chưa đọc app nguồn của ID mà đã hỏi ID (0/38 lời hỏi ID gold không có lịch sử)
BLOCK_SAVE_NO_KEYWORD = True    # người dùng không nói "lưu" mà gọi lệnh lưu (0/27 lệnh lưu gold)
# Chỉ các cặp (tool, tham số) đã thấy trong train, từ 5 lần trở lên và chưa lần nào ở quá khứ; lệnh ghi nhật ký (log_taken,
# log_workout) có thời gian đã qua là đúng nên không thuộc danh sách
FUTURE_TIME_PARAMS = {
    ("alarm.create", "time"), ("alarm.update", "time"), ("calendar.create_event", "start"), ("calendar.create_event", "end"),
    ("calendar.update_event", "start"), ("calendar.update_event", "end"), ("door_lock.grant_guest_code", "valid_until"),
    ("learning.schedule_lesson", "time"), ("reminders.create", "time"), ("ride_hailing.book", "schedule_time"),
    ("tasks.add", "due"), ("video_meeting.create", "start"),
}
SAVE_TOOLS = {"news.save", "maps.save_place"}
SAVE_KEYWORD = "lưu"
# ASR hay nghe "lưu" thành "luôn" (2/5 lần mất chữ này ở transcript chia đôi của train_ids). Từ này rất hay gặp nên chỉ xét ở lượt hiện tại
SAVE_KEYWORD_ASR = "luôn"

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
    if "x-ref" in node:
        note = out.get("description") if isinstance(out.get("description"), str) else ""
        if "lấy từ" not in note:
            out["description"] = (note + " (ID lấy từ kết quả tool đọc, không đoán)").strip()
    return out


def to_function(tool: dict) -> dict:
    """Catalog của app mới có thể có schema lạ (thiếu trường, x-one-of lồng nhau): một lỗi ở đây làm mọi mẫu cài app đó không có lời gọi nào."""
    params = tool.get("parameters")
    if not params or not isinstance(params, dict):
        params = {"type": "object", "properties": {}}
    desc = str(tool.get("description") or "")
    kind = {"read": "đọc", "write": "ghi"}.get(tool.get("kind"))
    if kind:
        desc = f"({kind}) {desc}"
    one_of = params.get("x-one-of")
    if one_of and isinstance(one_of, list):
        groups = " | ".join("+".join(map(str, g)) if isinstance(g, list) else str(g) for g in one_of)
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
        # Mô hình thời gian một lượt sinh, mặc định theo số đo T4 (mục 7 Hồ sơ: prefill 10K token chưa cache 42 giây; sinh
        # 19 token/giây ở ngữ cảnh ngắn, 12 token/giây ở 10K); warmup() đo lại trên GPU đang chạy.
        # Prefill u token mới sau p token đã cache: a·u + b·u·(u + 2p) giây. Sinh một token ở ngữ cảnh n: c + d·n giây.
        self.prefill_a, self.prefill_b = 42.0 / 10000, 0.0
        self.decode_c, self.decode_d = 1 / 19, (1 / 12 - 1 / 19) / 10000
        self.last_seq: list[int] = []   # prompt + đầu ra của lượt sinh gần nhất: phần còn trong prefix cache của vLLM
        self.last_cached = None         # số token vLLM báo đã lấy từ cache ở lượt gần nhất (chỉ để ghi vết)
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
                self.sampling = lambda n, ignore_eos: SamplingParams(temperature=0, max_tokens=n, seed=SEED,
                                                                     ignore_eos=ignore_eos)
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

    def generate(self, ids: list[int], max_new_tokens: int = MAX_NEW_TOKENS, ignore_eos: bool = False) -> tuple[str, int]:
        """Trả về (văn bản sinh ra, số token sinh ra). ignore_eos chỉ dùng khi đo tốc độ sinh."""
        if self.kind == "vllm":
            from vllm.inputs import TokensPrompt
            out = self.llm.generate(TokensPrompt(prompt_token_ids=ids), self.sampling(max_new_tokens, ignore_eos),
                                    use_tqdm=False)
            gen = out[0].outputs[0]
            self.last_seq = list(ids) + list(gen.token_ids)
            self.last_cached = getattr(out[0], "num_cached_tokens", None)
            return gen.text, len(gen.token_ids)
        import torch
        inputs = torch.tensor([ids], device=self.model.device)
        with torch.no_grad():
            out = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
                                      max_new_tokens=max_new_tokens, min_new_tokens=max_new_tokens if ignore_eos else 0,
                                      pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, len(ids):], skip_special_tokens=True), out.shape[1] - len(ids)

    def cached_tokens(self, ids: list[int]) -> int:
        """Số token đầu của ids ước còn trong prefix cache: phần chung với chuỗi vừa chạy, làm tròn xuống theo khối.
        Ước thấp (vLLM có thể còn giữ khối của các mẫu trước) nên thời gian ước lượng nghiêng về an toàn."""
        if self.kind != "vllm":
            return 0
        n = 0
        for a, b in zip(ids, self.last_seq):
            if a != b:
                break
            n += 1
        return min(n, len(ids) - 1) // CACHE_BLOCK * CACHE_BLOCK

    def prefill_seconds(self, ids: list[int]) -> float:
        p = self.cached_tokens(ids)
        u = len(ids) - p
        return SPEED_SAFETY * (self.prefill_a * u + self.prefill_b * u * (u + 2 * p))

    def decode_seconds(self, n_ctx: int) -> float:
        """Giây để sinh một token ở ngữ cảnh n_ctx token."""
        return SPEED_SAFETY * (self.decode_c + self.decode_d * n_ctx)

    def measure_speed(self) -> dict:
        """Đo tốc độ prefill (prompt chưa cache) và tốc độ sinh ở hai độ dài ngữ cảnh trên GPU đang chạy, rồi khớp mô hình
        thời gian. Gọi sau khi kernel đã biên dịch. Mỗi prompt đo mở đầu khác nhau để không trúng prefix cache."""
        pre, dec = [], []
        for n in SPEED_POINTS:
            text = f"Đo tốc độ {n}. " + " ".join(f"Câu {i}: bật đèn phòng {i}, đặt báo thức {i % 24} giờ." for i in range(n // 8))
            ids = self.tok(text, add_special_tokens=False)["input_ids"][:n]
            t0 = time.monotonic()
            self.generate(ids, 1)
            t1 = time.monotonic()
            self.generate(ids, DECODE_PROBE + 1, ignore_eos=True)  # vLLM: prompt đã cache; Transformers: prefill lại
            t2 = time.monotonic()
            base = t1 - t0 if self.kind == "hf" else 0.0
            pre.append((len(ids), t1 - t0))
            dec.append((len(ids), (t2 - t1 - base) / (DECODE_PROBE + 1)))
        (n1, s1), (n2, s2) = pre
        self.prefill_b = max(0.0, (s2 / n2 - s1 / n1) / (n2 - n1))  # s/n = a + b·n
        self.prefill_a = max(1e-6, s1 / n1 - self.prefill_b * n1)
        (m1, d1), (m2, d2) = dec
        self.decode_d = max(0.0, (d2 - d1) / (m2 - m1))
        self.decode_c = max(1e-4, d1 - self.decode_d * m1)
        return {"prefill_s": {n: round(s, 2) for n, s in pre}, "decode_tok_s": {n: round(1 / d, 1) for n, d in dec}}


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
    """Nạp LLM, chạy thử prompt ngắn, prompt dài, prompt trúng prefix cache để biên dịch kernel trước vòng lặp, rồi đo
    tốc độ prefill và sinh trên GPU đang chạy để run_agent tính giờ cho từng lượt sinh."""
    llm = get_llm()
    filler = "Bật đèn phòng khách, tắt quạt phòng ngủ, đặt báo thức sáu giờ sáng mai. " * 400
    for text in ("Xin chào", filler + "Tắt đèn", filler + "Bật đèn"):
        ids = llm.encode([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}], [])
        llm.generate(ids[: MAX_MODEL_LEN - 64], max_new_tokens=16)
    print(f"[agent] tốc độ đo trong warmup: {llm.measure_speed()}", file=sys.stderr)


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


def _prompt_fits(llm, ids: list[int], deadline) -> bool:
    """Prompt nằm trong ngân sách token và (nếu có deadline) kịp prefill phần chưa cache rồi sinh PLAN_NEW_TOKENS token."""
    return len(ids) <= PROMPT_BUDGET and (deadline is None or llm.prefill_seconds(ids) + PLAN_NEW_TOKENS
                                          * llm.decode_seconds(len(ids)) <= deadline - time.monotonic() - TIME_MARGIN)


def build_prompt(llm, transcript, context, history, tools, deadline=None) -> tuple[list[dict], list[int]]:
    """Dựng prompt vừa ngữ cảnh 16K: nén tool_results của lịch sử, rồi bỏ dần các lượt cũ nhất (không cắt schema).
    Có deadline thì prompt còn phải kịp prefill phần chưa cache và sinh PLAN_NEW_TOKENS token trước hạn chót.
    Kết quả dài hơn PROMPT_BUDGET nghĩa là đã bỏ hết lịch sử mà vẫn vượt: run_agent bớt schema bằng trim_tools."""
    final = {"role": "user", "content": f"{_context_block(context)}\n\nNgười dùng nói: {nfc(transcript)}"}
    starts = [0] + _user_turn_starts(history)[1:] + [len(history)]
    for start in starts:
        for chars in HISTORY_RESULT_CHARS:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, *_history_messages(history[start:], chars), final]
            ids = llm.encode(msgs, tools)
            if _prompt_fits(llm, ids, deadline):
                return msgs, ids
    return msgs, ids


def _app_of(tool_name: str) -> str:
    return tool_name.split(".")[0]


def _words(text) -> set[str]:
    return set(re.findall(r"\w+", nfc(text).lower()))


def rank_apps(tool_specs: list[dict], transcript: str, history: list[dict]) -> list[str]:
    """Các app đã cài, liên quan nhất trước. App có trong lịch sử (kể cả app được hỏi qua sys.ask_missing_info) đứng đầu, rồi
    tới app khớp lời người dùng (lượt này và các lượt trước): mỗi từ trong lời nói có mặt trong tên hoặc mô tả tool của app được
    cộng 1/số app chứa từ đó, nên từ phổ biến ít tác dụng. Bằng điểm thì giữ thứ tự catalog."""
    vocab: dict[str, set[str]] = {}
    for tool in tool_specs:
        if tool["name"] != ASK_TOOL:
            text = f"{tool['name']} {tool.get('description') or ''}".replace(".", " ").replace("_", " ")
            vocab.setdefault(_app_of(tool["name"]), set()).update(_words(text))
    said = _words(transcript)
    in_history = set()
    for turn in history:
        if turn.get("role") == "user":
            said |= _words(turn.get("transcript") or turn.get("text"))
        for call in turn.get("tool_calls") or []:
            if isinstance(call, dict) and isinstance(call.get("name"), str):
                in_history.add(_app_of(call["name"]))
                args = call.get("arguments")
                if call["name"] == ASK_TOOL and isinstance(args, dict):
                    in_history.add(_app_of(str(args.get("tool_name"))))
    apps_with = Counter(word for words in vocab.values() for word in words)
    # sorted: tổng số thực không được phụ thuộc thứ tự băm của set, kết quả phải giống nhau mọi lần chạy (luật 10)
    score = {app: sum(1 / apps_with[word] for word in sorted(said & words)) for app, words in vocab.items()}
    return sorted(vocab, key=lambda app: (app not in in_history, -score[app]))


def trim_tools(llm, messages: list[dict], tool_specs: list[dict], transcript: str, history: list[dict],
               deadline=None) -> tuple[list[dict], list[int]]:
    """Bớt schema cho mẫu cài quá nhiều app. Chỉ gọi khi build_prompt đã bỏ hết lịch sử mà prompt vẫn vượt PROMPT_BUDGET token
    (train và val nhiều nhất 18 app, bỏ hết lịch sử còn tối đa 7.890 token, nên không mẫu nào vào đây và prompt của chúng không đổi).

    Bỏ nguyên từng app, từ cuối rank_apps lên, tới khi vừa cả token lẫn giờ (_prompt_fits): vừa token mà không kịp prefill thì
    mô hình vẫn không sinh được gì. Giữ nguyên mô tả của các app còn lại để schema đúng dạng lúc train. sys.ask_missing_info
    không bao giờ bị bỏ. Chỉ đổi danh sách tool đưa vào prompt; luật chặn vẫn dùng danh sách đầy đủ. Trả về (tools, ids)."""
    kept = rank_apps(tool_specs, transcript, history)
    while True:
        tools = [to_function(t) for t in tool_specs if t["name"] == ASK_TOOL or _app_of(t["name"]) in kept]
        ids = llm.encode(messages, tools)
        if not kept or _prompt_fits(llm, ids, deadline):
            return tools, ids
        kept.pop()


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


def _past_time_param(name: str, args: dict, now) -> str | None:
    """Tên tham số thời gian đã qua của lệnh đặt lịch, không có thì None. Giá trị không đọc được thì không chặn."""
    try:
        now_t = datetime.fromisoformat(now)
    except (TypeError, ValueError):
        return None
    for key, value in args.items():
        if (name, key) in FUTURE_TIME_PARAMS and isinstance(value, str):
            try:
                t = datetime.fromisoformat(value)
            except ValueError:
                continue
            if (t if t.tzinfo else t.replace(tzinfo=now_t.tzinfo)) < now_t:
                return key
    return None


def _ask_rule_note(args: dict, specs: dict, history: list[dict], called_apps: set[str]) -> str | None:
    """Lý do chặn một lời sys.ask_missing_info, đưa lại cho LLM; không chặn thì None."""
    tool = args.get("tool_name")
    if tool not in specs:
        return None
    params = args.get("params") if isinstance(args.get("params"), list) else []
    props = (specs[tool].get("parameters") or {}).get("properties") or {}
    installed_apps = {name.split(".")[0] for name in specs}
    if BLOCK_ASK_BAD_PARAM:
        unknown = [str(p) for p in params if p not in props]
        if unknown:
            return (f"lời hỏi chưa được thực hiện: {tool} không có tham số {', '.join(unknown)}. "
                    "Gọi thẳng tool cần dùng, tự suy ra giá trị từ lời người dùng và kết quả tool")
    if BLOCK_ASK_ID_NO_READ and not history:
        for p in params:
            ref = props.get(p, {}).get("x-ref") if isinstance(props.get(p), dict) else None
            app = ref.split(".")[0] if isinstance(ref, str) else None
            if app in installed_apps and app not in called_apps:
                return (f"lời hỏi chưa được thực hiện: chưa tra cứu {p}. Gọi tool đọc của app {app} để tìm trước, "
                        "chỉ hỏi lại khi kết quả không xác định được")
    return None


# ---------- Vòng lặp ----------

def run_agent(transcript: str, context: dict, history: list[dict], env, deadline: float, catalog: dict) -> None:
    """Đọc yêu cầu, gọi tool qua env. Không cần trả về gì."""
    history = history or []
    tool_specs = tools_for(context, catalog)
    kinds = {t["name"]: t.get("kind") for t in tool_specs}
    tools = [to_function(t) for t in tool_specs]
    llm = get_llm()
    messages, ids = build_prompt(llm, transcript, context, history, tools, deadline)
    TRACE.clear()
    TRACE.append({"prompt_tokens": len(ids)})
    history_in_prompt = history
    if len(ids) > PROMPT_BUDGET:
        tools, ids = trim_tools(llm, messages, tool_specs, transcript, history, deadline)
        history_in_prompt = []  # lịch sử đã bị bỏ hết: mô hình không thấy kết quả cũ thì phải được đọc lại
        TRACE.append({"trimmed_tools": len(tools), "prompt_tokens": len(ids)})

    history_reads = {_key(c["name"], c.get("arguments")) for t in history_in_prompt if t.get("role") == "assistant"
                     for c in t.get("tool_calls") or [] if isinstance(c, dict) and kinds.get(c.get("name")) == "read"}
    done_reads: set[str] = set()
    retried = False
    specs = {t["name"]: t for t in tool_specs}
    said_now = set(re.findall(r"\w+", nfc(transcript).lower()))
    said = said_now.union(*(re.findall(r"\w+", nfc(t.get("transcript") or t.get("text")).lower())
                            for t in history if t.get("role") == "user"))
    called_apps: set[str] = set()
    rule_warned = False             # LLM đã được báo một lần mà vẫn đề xuất lời gọi bị chặn thì dừng mẫu

    for _ in range(MAX_STEPS):
        # Chỉ cho sinh số token kịp xong trước hạn chót: trừ thời gian prefill phần prompt chưa có trong prefix cache,
        # theo tốc độ warmup() đo trên GPU đang chạy (một lượt sinh không ngắt giữa chừng được; luật 9)
        remaining = deadline - time.monotonic() - TIME_MARGIN
        prefill_s = llm.prefill_seconds(ids)
        time_new = int((remaining - prefill_s) / llm.decode_seconds(len(ids)))
        # Gần hết 16K thì sinh ít token hơn thay vì dừng; không đủ chỗ cho một <tool_call> mới dừng
        max_new = min(MAX_NEW_TOKENS, time_new, MAX_MODEL_LEN - len(ids))
        if max_new < MIN_NEW_TOKENS:
            TRACE.append({"stop": "time" if time_new < MIN_NEW_TOKENS else "context", "remaining": round(remaining, 2),
                          "est_prefill": round(prefill_s, 2)})
            return
        cached_est = llm.cached_tokens(ids)
        t0 = time.monotonic()
        out, n_out = llm.generate(ids, max_new)
        calls = parse_tool_calls(out)
        TRACE.append({"out": out, "s": round(time.monotonic() - t0, 2), "n": n_out, "max_new": max_new,
                      "prompt": len(ids), "cached_est": cached_est, "cached": llm.last_cached,
                      "est_prefill": round(prefill_s, 2)})
        if not calls:  # XONG, hoặc không đọc được lời gọi nào
            return

        executed, feedback = [], []
        step_warned = False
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
            if BLOCK_PAST_TIME and _past_time_param(name, args, context.get("current_time")):
                TRACE.append({"blocked_rule": call, "rule": "past_time"})
                return
            note = None
            if name == ASK_TOOL:
                note = _ask_rule_note(args, specs, history, called_apps)
            elif BLOCK_SAVE_NO_KEYWORD and name in SAVE_TOOLS and SAVE_KEYWORD not in said and SAVE_KEYWORD_ASR not in said_now:
                note = "lời gọi chưa được thực hiện: người dùng không yêu cầu lưu. Không gọi lệnh này, làm tiếp việc còn lại nếu có"
            if note:
                TRACE.append({"blocked_rule": call, "rule": note})
                if rule_warned:
                    return
                step_warned = True
                executed.append(call)
                feedback.append({"ok": False, "note": note})
                continue
            if time.monotonic() >= deadline:
                return
            result = env.call(name, args)
            called_apps.add(name.split(".")[0])
            executed.append(call)
            feedback.append(result)
            if name == ASK_TOOL and BLOCK_AFTER_ASK:
                return
            if kinds.get(name) == "read":
                done_reads.add(key)
                if STOP_AFTER_READ_IN_BATCH:
                    break
        rule_warned = rule_warned or step_warned

        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in executed]})
        messages.extend({"role": "tool", "content": _dumps(r, RESULT_CHARS)} for r in feedback)
        ids = llm.encode(messages, tools)
