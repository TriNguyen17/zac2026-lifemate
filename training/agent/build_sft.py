"""Dựng dữ liệu SFT cho agent từ quỹ đạo gold của train (chỉ train_ids). Code train, không phải code suy luận.

    D=../data/lifemate/train+public_test
    uv run python training/agent/build_sft.py --data $D/train --out outputs/sft/v0/train.jsonl

Prompt dựng bằng chính lifemate/agent.py: build_prompt (SYSTEM_PROMPT, khối ngữ cảnh, lịch sử, nén lịch sử khi quá dài),
tools_for + to_function cho schema, và _LLMBackend.encode (chat template Qwen, tokenize=False) để render, nên định dạng lúc
train giống hệt lúc suy luận. Đổi prompt trong agent.py thì chạy lại script này.
- Lượt assistant = các lời gọi gold, ngắt lượt sau mỗi lệnh đọc (giống STOP_AFTER_READ_IN_BATCH), lệnh ghi liền nhau gom một lượt.
- Kết quả tool = tool_results gold qua agent._dumps(..., RESULT_CHARS), như kết quả env.call agent đưa lại cho LLM
  (30/10: replay 2.828 lời gọi gold của train_ids trong ToolEnv cho kết quả trùng hệt tool_results, nên không cần replay).
- Kết thúc bằng "XONG", trừ khi lời gọi cuối là sys.ask_missing_info (agent dừng ngay sau lệnh hỏi). Đáp án rỗng -> "XONG" ngay.
- Transcript = audio_text (gold), giống analysis/eval_agent_gold.py.
- Bỏ schema của app giữ riêng (holdout_apps.txt) khỏi danh sách tool, để app của val unseen vẫn là app mô hình chưa thấy.

Mỗi dòng ra: {id, text, spans, n_tokens, n_train_tokens, n_turns, kind}. spans = các đoạn ký tự [start, end) tính loss: các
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
import statistics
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


def gold_turns(calls: list[dict], kinds: dict) -> list[list[int]]:
    """Chia chỉ số lời gọi gold thành các lượt assistant: ngắt sau mỗi lệnh đọc."""
    turns, cur = [], []
    for i, c in enumerate(calls):
        cur.append(i)
        if kinds.get(c["name"]) == "read":
            turns.append(cur)
            cur = []
    return turns + [cur] if cur else turns


def build_one(item: dict, catalog: dict, holdout: set[str], enc: Encoder) -> dict:
    context = dict(item["context"])
    context["installed_apps"] = {k: v for k, v in (context.get("installed_apps") or {}).items() if k not in holdout}
    specs = A.tools_for(context, catalog)
    kinds = {t["name"]: t.get("kind") for t in specs}
    tools = [A.to_function(t) for t in specs]
    calls, results = item["label"]["tool_calls"], item["label"]["tool_results"]
    missing = [c["name"] for c in calls if c["name"] not in kinds]
    if missing:
        raise ValueError(f"lời gọi gold không có trong danh sách tool: {missing}")

    history = [dict(t, transcript=t.get("audio_text")) if t.get("role") == "user" else t for t in item.get("history", [])]
    msgs, _ = A.build_prompt(enc, item["audio_text"], context, history, tools)
    prompts = []  # văn bản agent đưa vào LLM ở từng bước
    for group in gold_turns(calls, kinds):
        prompts.append(enc.render(msgs, tools, True))
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": calls[i]["name"], "arguments": calls[i]["arguments"]}} for i in group]})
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
            "n_turns": len(spans), "kind": kind}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="thư mục split train, vd. ../data/lifemate/train+public_test/train")
    ap.add_argument("--ids", default=str(REPO / "analysis/splits/train_ids.txt"))
    ap.add_argument("--holdout", default=str(REPO / "analysis/splits/holdout_apps.txt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=10240, help="max_seq_length của trainer; mẫu dài hơn là lỗi")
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

    from transformers import AutoTokenizer
    enc = Encoder(AutoTokenizer.from_pretrained(A.MODEL))

    rows = []
    for i in ids:
        item = items[i]
        if {c["name"].split(".")[0] for c in item["label"]["tool_calls"]} & holdout:
            sys.exit(f"{i}: gold gọi app giữ riêng")
        try:
            row = build_one(item, catalog, holdout, enc)
        except ValueError as e:
            sys.exit(f"{i}: {e}")
        if row["n_tokens"] > args.max_tokens:
            sys.exit(f"{i}: {row['n_tokens']} token > --max-tokens {args.max_tokens}")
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
        "holdout_apps_removed": sorted(holdout), "max_tokens": args.max_tokens,
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(rows)} mẫu -> {out} | {json.dumps(meta['kinds'])} | token median {meta['tokens']['median']}, "
          f"p95 {meta['tokens']['p95']}, max {meta['tokens']['max']} | token tính loss {meta['tokens']['train']:,} "
          f"/ {meta['tokens']['total']:,} | lượt median {meta['turns']['median']}, max {meta['turns']['max']}")


if __name__ == "__main__":
    main()
