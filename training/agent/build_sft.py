"""Dựng dữ liệu SFT cho agent từ quỹ đạo gold của train (chỉ train_ids). Code train, không phải code suy luận.

    D=../data/lifemate/train+public_test
    uv run python training/agent/build_sft.py --data $D/train --out outputs/sft/v0/train.jsonl --keep-holdout-refs  # v0
    uv run python training/agent/build_sft.py --data $D/train --out outputs/sft/v1/train.jsonl \
        --asr outputs/kaggle-datasets/asr-oof/asr_oof_train.jsonl --asr-frac 0.5 --mask-frac 0.3                  # v1

Prompt dựng bằng chính lifemate/agent.py: build_prompt (SYSTEM_PROMPT, khối ngữ cảnh, lịch sử, nén lịch sử khi quá dài),
tools_for + to_function cho schema, và _LLMBackend.encode (chat template Qwen, tokenize=False) để render, nên định dạng lúc
train giống hệt lúc suy luận. Đổi prompt trong agent.py thì chạy lại script này.
- Lượt assistant = các lời gọi gold, ngắt lượt sau mỗi lệnh đọc (giống STOP_AFTER_READ_IN_BATCH), lệnh ghi liền nhau gom một lượt.
- Kết quả tool = tool_results gold qua agent._dumps(..., RESULT_CHARS), như kết quả env.call agent đưa lại cho LLM
  (30/10: replay 2.828 lời gọi gold của train_ids trong ToolEnv cho kết quả trùng hệt tool_results, nên không cần replay).
- Kết thúc bằng "XONG", trừ khi lời gọi cuối là sys.ask_missing_info (agent dừng ngay sau lệnh hỏi). Đáp án rỗng -> "XONG" ngay.
- Transcript = audio_text (gold), giống analysis/eval_agent_gold.py. --asr (transcript chia đôi của ASR, Kaggle Dataset
  mattmoon31/zac2026-asr-oof-transcripts): --asr-frac mẫu dùng transcript ASR thay câu gốc, cả lượt cuối lẫn các lượt user
  trong lịch sử (giống predict.py); nhãn giữ nguyên. Mỗi nửa train_ids do mô hình ASR chỉ học nửa kia nhận dạng, nên có
  lỗi như lúc chạy thật (WER 12,2-12,3%).
- --mask-frac: function masking (Hammer, arXiv 2410.04587) cho một phần mẫu, xem Masker.
- --profile-frac: đổi hồ sơ người dùng cho một phần mẫu, xem swap_profile (train chỉ có 20 cụm địa chỉ, 40% mẫu chung một địa chỉ).
- --repeat-ids: thêm bản sao các mẫu khó (mỗi dòng trong file = một bản sao); mỗi bản sao tự chọn lại ASR / masking / hồ sơ.
- Bỏ schema của app giữ riêng (holdout_apps.txt) khỏi danh sách tool, để app của val unseen vẫn là app mô hình chưa thấy;
  bỏ luôn 38 mẫu mà lịch sử gọi tool của app giữ riêng hay lệnh hỏi nhắc tool của chúng (v0 còn giữ, --keep-holdout-refs).
- Mẫu nào dùng ASR, mẫu nào masking: chọn ngẫu nhiên độc lập theo --seed, nên chạy lại (trên máy hay Kaggle) ra cùng file.

Mỗi dòng ra: {id, text, spans, n_tokens, n_train_tokens, n_turns, kind, asr, masked}. spans = các đoạn ký tự [start, end) tính loss: các
lượt assistant trả lời yêu cầu cuối, từ sau "<|im_start|>assistant\\n" tới hết "<|im_end|>"; lượt assistant trong lịch sử
không tính loss. Bên trainer: tokenize text với add_special_tokens=False, token nằm trong span thì giữ nhãn, còn lại -100.

Luật 4: chỉ đọc train.jsonl của split train, chỉ lấy id trong --ids; dừng nếu có id nào thuộc val_ids.txt. Không đọc
<split>_environment/. Kiểm tra từng mẫu, sai là dừng: gold không gọi app giữ riêng; mọi lời gọi gold có trong danh sách
tool; token prompt agent đưa vào LLM ở mỗi bước là tiền tố của token hội thoại đầy đủ; cuối span trùng ranh giới token;
n_tokens <= --max-tokens. File ra chứa dữ liệu train: để trong outputs/ hoặc Kaggle Dataset private, không đưa lên git (luật 8).
"""
import argparse
import hashlib
import json
import random
import re
import statistics
import string
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from lifemate import agent as A  # noqa: E402

END = "<|im_end|>"


class Encoder:
    """Thay LLM trong agent.build_prompt (deadline=None chỉ cần encode): dùng đúng _LLMBackend.encode, không nạp mô hình."""
    encode = A._LLMBackend.encode

    def __init__(self, tok):
        self.tok = tok

    def render(self, messages: list[dict], tools: list[dict], generation: bool) -> str:
        return self.tok.apply_chat_template(messages, tools=tools, add_generation_prompt=generation, tokenize=False)


def read_ids(path) -> list[str]:
    return [line.strip() for line in open(path) if line.strip()]


class Masker:
    """Function masking cho một mẫu: đổi tên tool thành chuỗi ngẫu nhiên (tool cùng app chung một tiền tố giả, giữ dạng
    app.tool) và đổi tên tham số có mô tả, giữ nguyên mọi mô tả, để mô hình chọn tool và điền tham số theo mô tả thay vì nhớ
    tên (app chưa thấy ở val unseen và test). Tham số không có mô tả (82/249 trong catalog train) hoặc mô tả chỉ là gợi ý định
    dạng (45/249, vd. start/end chỉ ghi "ISO-8601 ...") giữ tên thật: tên là manh mối nghĩa duy nhất của chúng.
    Đổi đồng bộ ở schema, lời gọi gold, lời gọi trong lịch sử, tên tool nhắc trong mô tả ("lấy từ
    smart_home.get_status"), tên tham số nhắc trong mô tả cấp tool ("Bắt buộc một trong: contact_id hoặc phone_number") và
    đối số tool_name / params của sys.ask_missing_info. sys.ask_missing_info giữ tên thật (SYSTEM_PROMPT gọi đúng tên nó);
    kết quả tool giữ nguyên."""

    def __init__(self, tools: list[dict], rng: random.Random):
        self.rng, self.used = rng, set()
        self.names, self.params, apps = {}, {}, {}  # tên thật -> tên giả
        for f in tools:
            name = f["function"]["name"]
            if name != A.ASK_TOOL:
                app = name.split(".")[0]
                apps.setdefault(app, self._fresh())
                self.names[name] = f"{apps[app]}.{self._fresh()}"
        self.schemas = {f["function"]["name"]: f["function"]["parameters"] for f in tools}
        self.tool_re = self._word_re(self.names)
        self.tools = [self._function(f) for f in tools]

    def _fresh(self) -> str:
        while True:
            s = self.rng.choice(string.ascii_lowercase) + "".join(
                self.rng.choices(string.ascii_lowercase + string.digits, k=self.rng.randint(3, 7)))
            if s not in self.used:
                self.used.add(s)
                return s

    @staticmethod
    def _word_re(names):
        names = sorted(names, key=len, reverse=True)
        return re.compile(r"(?<![\w.])(" + "|".join(map(re.escape, names)) + r")(?![\w])") if names else None

    # Phần chỉ nói định dạng trong mô tả tham số; bỏ đi mà không còn chữ nào thì mô tả không cho biết nghĩa của tham số
    FORMAT_ONLY = re.compile(r"ISO-8601(?: đầy đủ giây và offset múi giờ)?|YYYY-MM-DD|HH:MM|ví dụ \S+|[Gg]iữ nguyên chuỗi"
                             r"|[Ss]ố nguyên(?:, không dấu chấm(?: hay|,) phẩy(?: hay đơn vị)?)?"
                             r"|\(ID lấy từ kết quả tool đọc, không đoán\)")

    def _pname(self, name: str, spec) -> str:
        desc = spec.get("description") if isinstance(spec, dict) else None
        if isinstance(desc, str) and re.search(r"\w\w", self.FORMAT_ONLY.sub("", desc)):
            return self.params.setdefault(name, self._fresh())
        return name

    def _text(self, s: str, pattern=None, mapping=None) -> str:
        if self.tool_re:
            s = self.tool_re.sub(lambda m: self.names[m.group(1)], s)
        return pattern.sub(lambda m: mapping[m.group(1)], s) if pattern else s

    def _schema(self, node):
        if isinstance(node, list):
            return [self._schema(v) for v in node]
        if not isinstance(node, dict):
            return node
        props = node.get("properties") if isinstance(node.get("properties"), dict) else {}
        out = {}
        for k, v in node.items():
            if k == "properties" and props:
                out[k] = {self._pname(p, spec): self._schema(spec) for p, spec in props.items()}
            elif k == "required" and isinstance(v, list):
                out[k] = [self._pname(p, props.get(p)) for p in v]
            elif k == "description" and isinstance(v, str):
                out[k] = self._text(v)
            else:
                out[k] = self._schema(v)
        return out

    def _function(self, f: dict) -> dict:
        fn = f["function"]
        if fn["name"] == A.ASK_TOOL:
            return f
        params = self._schema(fn["parameters"])
        top = {p: self.params[p] for p, spec in (fn["parameters"].get("properties") or {}).items()
               if self._pname(p, spec) != p}
        desc = self._text(fn["description"], self._word_re(top), top)
        return {"type": "function", "function": {"name": self.names[fn["name"]], "description": desc, "parameters": params}}

    def _args(self, node, value):
        if isinstance(value, dict) and isinstance(node, dict) and isinstance(node.get("properties"), dict):
            props = node["properties"]
            return {self._pname(k, props.get(k)): self._args(props.get(k), v) for k, v in value.items()}
        if isinstance(value, list) and isinstance(node, dict) and isinstance(node.get("items"), dict):
            return [self._args(node["items"], v) for v in value]
        return value

    def call(self, name: str, args: dict) -> tuple[str, dict]:
        if name == A.ASK_TOOL:
            target, missing = args.get("tool_name"), args.get("params")
            props = (self.schemas.get(target) or {}).get("properties") or {}
            args = dict(args, tool_name=self.names.get(target, target))
            if isinstance(missing, list):
                args["params"] = [self._pname(p, props.get(p)) if isinstance(p, str) else p for p in missing]
            return name, args
        return self.names.get(name, name), self._args(self.schemas.get(name), args)

    def history(self, history: list[dict]) -> list[dict]:
        out = []
        for turn in history:
            if turn.get("role") == "assistant" and turn.get("tool_calls"):
                calls = []
                for c in turn["tool_calls"]:
                    if isinstance(c, dict) and "name" in c:
                        name, args = self.call(c["name"], c.get("arguments") or {})
                        c = dict(c, name=name, arguments=args)
                    calls.append(c)
                turn = dict(turn, tool_calls=calls)
            out.append(turn)
        return out


FAKE_CITIES = ["Hải Phòng", "Nha Trang", "Vinh", "Quy Nhơn", "Vũng Tàu", "Đà Lạt", "Thái Nguyên", "Nam Định", "Long Xuyên",
               "Biên Hòa", "Thanh Hóa", "Hạ Long", "Pleiku", "Rạch Giá", "Tuy Hòa", "Bắc Ninh"]
FAKE_DISTRICTS = ["Phường Tân An", "Phường Hòa Bình", "Phường An Phú", "Phường Thắng Lợi", "Phường Đông Hải", "Phường Tân Lập",
                  "Phường Phú Hòa", "Phường Quang Trung"]
FAKE_STREETS = ["Hai Bà Trưng", "Lý Thái Tổ", "Điện Biên Phủ", "Võ Thị Sáu", "Phan Chu Trinh", "Ngô Quyền", "Hùng Vương",
                "Lê Thánh Tông", "Tô Hiến Thành", "Nguyễn Thái Học", "Hoàng Diệu", "Yết Kiêu"]
FAKE_PLACES = ["Tòa nhà Sao Mai", "Công ty Minh Long", "Trường THPT Lê Quý Đôn", "Bệnh viện Hồng Phúc", "Xưởng may Thành Công",
               "Khách sạn Biển Đông", "Siêu thị Tân Phát", "Văn phòng Đại Việt"]
FAKE_TITLES = ["Anh", "Chị", "Em", "Cô", "Chú", "Bác", "Ông"]
FAKE_GIVEN = ["Tâm", "Dũng", "Quyên", "Sơn", "Trang", "Đức", "Yến", "Tùng", "Ngân", "Kiên", "Thư", "Hưng"]


def fake_profile(rng: random.Random) -> dict:
    """Hồ sơ mới ghép từ danh sách viết tay ở trên, không lấy từ dữ liệu test (luật 4)."""
    city = rng.choice(FAKE_CITIES)
    return {"name": f"{rng.choice(FAKE_TITLES)} {rng.choice(FAKE_GIVEN)}",
            "home_address": f"{rng.randint(2, 199)} {rng.choice(FAKE_STREETS)}, {rng.choice(FAKE_DISTRICTS)}, {city}",
            "work_address": f"{rng.choice(FAKE_PLACES)}, {rng.choice(FAKE_DISTRICTS)}, {city}", "city": city}


def profile_pairs(old: dict, new: dict) -> list[tuple[str, str]]:
    """Cặp (chuỗi cũ, chuỗi mới), dài trước ngắn sau. Ngoài nguyên giá trị còn đổi từng đoạn của địa chỉ, và tên đường bỏ số nhà
    ("Láng Hạ" trong near của gold). Tên gọi rời ("Nam") không đổi: dễ trùng từ khác (Việt Nam, Nam Từ Liêm)."""
    pairs = [(old["name"], new["name"]), (old["city"], new["city"])]
    for key in ("home_address", "work_address"):
        pairs.append((old[key], new[key]))
        segs_old = [x.strip() for x in old[key].split(",")]
        segs_new = [x.strip() for x in new[key].split(",")]
        for i, seg in enumerate(segs_old):
            if seg == old["city"]:
                continue
            target = segs_new[min(i, len(segs_new) - 1)]
            pairs.append((seg, target))
            pairs.append((re.sub(r"^(?:số\s+)?[\d/]+\s+", "", seg), re.sub(r"^\d+\s+", "", target)))
    # Đoạn quá ngắn dễ khớp nhầm giữa từ khác; tên và thành phố luôn đổi dù ngắn ("Huế")
    whole = {old["name"].lower(), old["city"].lower()}
    seen, out = set(), []
    for a, b in sorted(pairs, key=lambda x: -len(x[0])):
        if (len(a) >= 4 or a.lower() in whole) and a.lower() not in seen:
            seen.add(a.lower())
            out.append((a, b))
    return out


def swap_profile(obj, pairs: list[tuple[str, str]]):
    """Đổi đồng bộ hồ sơ trong mọi chuỗi của mẫu (context, lời nói, lịch sử, lời gọi và kết quả gold), không phân biệt hoa thường để
    bắt cả transcript ASR. Nhãn vẫn nhất quán vì cả câu hỏi lẫn đáp án cùng đổi; schema tool không qua hàm này."""
    pattern = re.compile("|".join(re.escape(a) for a, _ in pairs), re.I)
    table = {a.lower(): b for a, b in pairs}

    def walk(x):
        if isinstance(x, str):
            return pattern.sub(lambda m: table[m.group(0).lower()], x)
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        return x
    return walk(obj)


def gold_turns(calls: list[dict], kinds: dict) -> list[list[int]]:
    """Chia chỉ số lời gọi gold thành các lượt assistant: ngắt sau mỗi lệnh đọc."""
    turns, cur = [], []
    for i, c in enumerate(calls):
        cur.append(i)
        if kinds.get(c["name"]) == "read":
            turns.append(cur)
            cur = []
    return turns + [cur] if cur else turns


def build_one(item: dict, catalog: dict, holdout: set[str], enc: Encoder, asr: dict | None = None,
              mask_rng: random.Random | None = None) -> dict:
    """asr: dòng {id, transcript, history} của file transcript chia đôi (None = câu gốc). mask_rng: có thì masking."""
    context = dict(item["context"])
    context["installed_apps"] = {k: v for k, v in (context.get("installed_apps") or {}).items() if k not in holdout}
    specs = A.tools_for(context, catalog)
    kinds = {t["name"]: t.get("kind") for t in specs}
    tools = [A.to_function(t) for t in specs]
    calls, results = item["label"]["tool_calls"], item["label"]["tool_results"]
    missing = [c["name"] for c in calls if c["name"] not in kinds]
    if missing:
        raise ValueError(f"lời gọi gold không có trong danh sách tool: {missing}")

    transcript, user_texts = item["audio_text"], None
    if asr is not None:
        transcript, user_texts = asr["transcript"], iter(asr["history"])
        if len(asr["history"]) != sum(t.get("role") == "user" for t in item.get("history", [])):
            raise ValueError("số lượt user trong lịch sử khác số transcript ASR của lịch sử")
    history = [dict(t, transcript=next(user_texts) if user_texts else t.get("audio_text")) if t.get("role") == "user"
               else t for t in item.get("history", [])]
    mask = Masker(tools, mask_rng) if mask_rng else None
    if mask:
        tools, history = mask.tools, mask.history(history)
    msgs, _ = A.build_prompt(enc, transcript, context, history, tools)
    prompts = []  # văn bản agent đưa vào LLM ở từng bước
    for group in gold_turns(calls, kinds):
        prompts.append(enc.render(msgs, tools, True))
        named = [mask.call(calls[i]["name"], calls[i]["arguments"]) if mask else (calls[i]["name"], calls[i]["arguments"])
                 for i in group]
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": name, "arguments": args}} for name, args in named]})
        if calls[group[-1]]["name"] != A.ASK_TOOL:  # sau lệnh hỏi agent dừng, không có kết quả tool nào đưa lại LLM
            msgs.extend({"role": "tool", "content": A._dumps(results[i] if i < len(results) else {}, A.RESULT_CHARS)}
                        for i in group)
    if not calls or calls[-1]["name"] != A.ASK_TOOL:
        prompts.append(enc.render(msgs, tools, True))
        msgs.append({"role": "assistant", "content": "XONG"})
    text = enc.render(msgs, tools, False)

    full = enc.tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = full["input_ids"], full["offset_mapping"]
    starts = {s for s, _ in offsets} | {len(text)}
    spans = []
    for prompt in prompts:
        p_ids = enc.tok(prompt, add_special_tokens=False)["input_ids"]
        if not text.startswith(prompt) or ids[:len(p_ids)] != p_ids:
            raise ValueError("prompt agent thấy ở một bước không phải tiền tố của hội thoại đầy đủ")
        end = text.index(END, len(prompt)) + len(END)
        if end not in starts:
            raise ValueError("cuối lượt assistant không trùng ranh giới token")
        spans.append([len(prompt), end])
    n_train = sum(1 for s, e in offsets if any(a <= s and e <= b for a, b in spans))
    kind = "empty" if not calls else "ask" if calls[-1]["name"] == A.ASK_TOOL else "act"
    return {"id": item["id"], "text": text, "spans": spans, "n_tokens": len(ids), "n_train_tokens": n_train,
            "n_turns": len(spans), "kind": kind, "asr": asr is not None, "masked": mask is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="thư mục split train, vd. ../data/lifemate/train+public_test/train")
    ap.add_argument("--ids", default=str(REPO / "analysis/splits/train_ids.txt"))
    ap.add_argument("--holdout", default=str(REPO / "analysis/splits/holdout_apps.txt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=10240, help="max_seq_length của trainer; mẫu dài hơn là lỗi")
    ap.add_argument("--asr", help="asr_oof_train.jsonl {id, transcript, history, fold}: transcript chia đôi của train_ids")
    ap.add_argument("--asr-frac", type=float, default=0.5, help="tỉ lệ mẫu dùng transcript ASR thay câu gốc (cần --asr)")
    ap.add_argument("--mask-frac", type=float, default=0.0, help="tỉ lệ mẫu function masking (0 = tắt)")
    ap.add_argument("--profile-frac", type=float, default=0.0, help="tỉ lệ mẫu đổi hồ sơ người dùng (0 = tắt)")
    ap.add_argument("--repeat-ids", help="file id mẫu khó, mỗi dòng thêm một bản sao; id phải thuộc --ids")
    ap.add_argument("--seed", type=int, default=2026, help="chọn mẫu ASR / masking / hồ sơ và tên giả")
    ap.add_argument("--keep-holdout-refs", action="store_true",
                    help="giữ 38 mẫu có lời gọi tool của app giữ riêng trong lịch sử hoặc trong tool_name của lệnh hỏi "
                         "(schema đã bỏ nhưng tên tool và kết quả vẫn vào prompt); mặc định bỏ, giữ để dựng lại đúng v0")
    args = ap.parse_args()

    data = Path(args.data)
    split = next(data.glob("*_tools_catalog.json")).name.removesuffix("_tools_catalog.json")
    if split != "train":
        sys.exit("Chỉ dựng dữ liệu từ split train: không dùng mẫu test để tinh chỉnh (luật 4).")
    ids, holdout = read_ids(args.ids), set(read_ids(args.holdout))
    leaked = set(ids) & set(read_ids(REPO / "analysis/splits/val_ids.txt"))
    if leaked:
        sys.exit(f"{len(leaked)} id thuộc val_ids.txt nằm trong --ids, vd. {sorted(leaked)[:3]}")
    items = {d["id"]: d for d in map(json.loads, open(data / "train.jsonl", encoding="utf-8"))}
    catalog = json.load(open(data / "train_tools_catalog.json", encoding="utf-8"))
    asr = {}
    if args.asr:
        asr = {d["id"]: d for d in map(json.loads, open(args.asr, encoding="utf-8"))}
        if set(asr) & set(read_ids(REPO / "analysis/splits/val_ids.txt")):
            sys.exit("file --asr có id của val_ids.txt (luật 4: chỉ train_ids)")
        if set(ids) - set(asr):
            sys.exit(f"file --asr thiếu {len(set(ids) - set(asr))} id của --ids")
    # Chọn đúng round(frac × n) mẫu, độc lập giữa ASR và masking; Random(str) không phụ thuộc PYTHONHASHSEED
    asr_ids = set(random.Random(f"{args.seed}:asr").sample(ids, round(args.asr_frac * len(ids)))) if asr else set()
    mask_ids = set(random.Random(f"{args.seed}:mask").sample(ids, round(args.mask_frac * len(ids))))
    profile_ids = set(random.Random(f"{args.seed}:profile").sample(ids, round(args.profile_frac * len(ids))))
    extra = read_ids(args.repeat_ids) if args.repeat_ids else []
    if set(extra) - set(ids):
        sys.exit(f"--repeat-ids có {len(set(extra) - set(ids))} id ngoài --ids")
    copies, plan = {}, [(i, 0) for i in ids]
    for i in extra:
        copies[i] = copies.get(i, 0) + 1
        plan.append((i, copies[i]))

    from transformers import AutoTokenizer
    enc = Encoder(AutoTokenizer.from_pretrained(A.MODEL))

    rows, dropped = [], []
    for i, copy in plan:
        item = items[i]
        if {c["name"].split(".")[0] for c in item["label"]["tool_calls"]} & holdout:
            sys.exit(f"{i}: gold gọi app giữ riêng")
        refs = [c for t in item.get("history", []) if t.get("role") == "assistant" for c in t.get("tool_calls") or []]
        refs += [{"name": c["arguments"].get("tool_name")} for c in item["label"]["tool_calls"] if c["name"] == A.ASK_TOOL]
        if not args.keep_holdout_refs and {str(c.get("name")).split(".")[0] for c in refs} & holdout:
            if copy == 0:
                dropped.append(i)
            continue
        # Bản gốc theo danh sách đã chọn ở trên (đúng round(frac × n) mẫu); bản sao tự gieo lại theo cùng tỉ lệ
        pick = random.Random(f"{args.seed}:copy:{i}:{copy}")
        use_asr = i in asr_ids if copy == 0 else bool(asr) and pick.random() < args.asr_frac
        use_mask = i in mask_ids if copy == 0 else pick.random() < args.mask_frac
        use_profile = i in profile_ids if copy == 0 else pick.random() < args.profile_frac
        asr_row = asr[i] if use_asr else None
        if use_profile:
            pairs = profile_pairs(item["context"]["user_profile"], fake_profile(random.Random(f"{args.seed}:profile:{i}:{copy}")))
            item = swap_profile(item, pairs)
            asr_row = swap_profile(asr_row, pairs) if asr_row else None
        suffix = f":{copy}" if copy else ""  # bản gốc giữ đúng hạt giống cũ để tắt tùy chọn thì ra đúng file v1
        try:
            row = build_one(item, catalog, holdout, enc, asr_row,
                            random.Random(f"{args.seed}:mask:{i}{suffix}") if use_mask else None)
        except ValueError as e:
            sys.exit(f"{i}: {e}")
        if row["n_tokens"] > args.max_tokens:
            sys.exit(f"{i}: {row['n_tokens']} token > --max-tokens {args.max_tokens}")
        if args.profile_frac or args.repeat_ids:
            row.update(profile=use_profile, copy=copy)
        rows.append(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def git(*a):  # trên Kaggle code không kèm .git: trả về chuỗi rỗng
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()

    agent_py = (REPO / "lifemate/agent.py").read_bytes()

    n_tok = sorted(r["n_tokens"] for r in rows)
    meta = {
        "commit": git("rev-parse", "--short", "HEAD"), "agent_py_dirty": bool(git("status", "--porcelain", "lifemate/agent.py")),
        # giống `git hash-object` nhưng không cần .git; sft_lora.py so với agent.py lúc train: lệch là dữ liệu cũ
        "agent_py_sha": hashlib.sha1(b"blob %d\0" % len(agent_py) + agent_py).hexdigest(),
        "model": A.MODEL, "ids": args.ids, "n": len(rows),
        "kinds": {k: sum(r["kind"] == k for r in rows) for k in ("act", "ask", "empty")},
        "tokens": {"median": statistics.median(n_tok), "p95": n_tok[int(0.95 * (len(n_tok) - 1))], "max": n_tok[-1],
                   "total": sum(n_tok), "train": sum(r["n_train_tokens"] for r in rows)},
        "turns": {"median": statistics.median(r["n_turns"] for r in rows), "max": max(r["n_turns"] for r in rows)},
        "holdout_apps_removed": sorted(holdout), "holdout_refs_dropped": len(dropped),
        "max_tokens": args.max_tokens, "seed": args.seed,
        "asr": {"file_sha256": hashlib.sha256(Path(args.asr).read_bytes()).hexdigest(), "frac": args.asr_frac,
                "n": sum(r["asr"] for r in rows)} if args.asr else None,
        "mask": {"frac": args.mask_frac, "n": sum(r["masked"] for r in rows)},
        **({"profile": {"frac": args.profile_frac, "n": sum(r.get("profile", False) for r in rows)},
            "repeat": {"file": args.repeat_ids, "n": sum(r.get("copy", 0) > 0 for r in rows)}}
           if args.profile_frac or args.repeat_ids else {}),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(rows)} mẫu -> {out} | {json.dumps(meta['kinds'])} | token median {meta['tokens']['median']}, "
          f"p95 {meta['tokens']['p95']}, max {meta['tokens']['max']} | token tính loss {meta['tokens']['train']:,} "
          f"/ {meta['tokens']['total']:,} | lượt median {meta['turns']['median']}, max {meta['turns']['max']} | "
          f"ASR {sum(r['asr'] for r in rows)} mẫu, masking {meta['mask']['n']} mẫu | bỏ {len(dropped)} mẫu nhắc app giữ riêng")


if __name__ == "__main__":
    main()
