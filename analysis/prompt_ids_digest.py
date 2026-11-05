"""Ghi sha256 của ids prompt lượt đầu từng mẫu, để chứng minh một thay đổi trong lifemate/agent.py không đổi prompt trên train/val.

Không cần GPU: dùng tokenizer thật và đúng _LLMBackend.encode, LLM giả trả "XONG" ngay ở lượt đầu nên không có lời gọi tool nào.
Hai chế độ cho mỗi mẫu:
- normal: ids mà run_agent đưa vào llm.generate ở lượt đầu, khi còn dư giờ (chọn độ nén lịch sử chỉ theo số token).
- late: ids của build_prompt khi hạn chót đã qua, tức prompt rơi xuống nhánh không kịp giờ (đúng nhánh chạy trên T4 ở 25 s).

    D=../data/lifemate/train+public_test
    uv run python analysis/prompt_ids_digest.py --data $D/train --ids analysis/splits/val_ids.txt --out outputs/wip/after.jsonl \
        --compare outputs/wip/before.jsonl

Chỉ chạy trên train/val: test không có audio_text và không được dùng để thử (luật 4). Không import vào code suy luận (luật 1).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lifemate import agent  # noqa: E402
from scripts.predict import locate_split, model_input  # noqa: E402


class TokenLLM:
    """LLM giả: encode bằng tokenizer thật, generate ghi lại ids rồi trả XONG, tốc độ coi như tức thời."""
    encode = agent._LLMBackend.encode
    last_cached = 0

    def __init__(self, tok):
        self.tok = tok
        self.first_ids = None

    def generate(self, ids, max_new_tokens=agent.MAX_NEW_TOKENS, ignore_eos=False):
        if self.first_ids is None:
            self.first_ids = list(ids)
        return "XONG", 1

    def cached_tokens(self, ids):
        return 0

    def prefill_seconds(self, ids):
        return 0.0

    def decode_seconds(self, n_ctx):
        return 1e-4


def digest(ids) -> dict:
    return {"n": len(ids), "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="thư mục split train, vd. ../data/lifemate/train+public_test/train")
    ap.add_argument("--ids", required=True, help="vd. analysis/splits/val_ids.txt")
    ap.add_argument("--asr", help="jsonl {id, transcript, history}: dùng transcript ASR thay câu gốc")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", help="file do chính script này ghi trước khi sửa: mọi dòng phải giống hệt")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    root, split = locate_split(Path(args.data), None)
    if "test" in split:
        sys.exit("Chỉ chạy trên train/validation (luật 4).")
    split_dir = root / split
    wanted = {line.strip() for line in open(args.ids) if line.strip()}
    items = [json.loads(line) for line in open(split_dir / f"{split}.jsonl", encoding="utf-8") if line.strip()]
    items = [it for it in items if it["id"] in wanted]
    catalog = json.load(open(split_dir / f"{split}_tools_catalog.json", encoding="utf-8"))
    asr = {}
    if args.asr:
        asr = {r["id"]: r for r in map(json.loads, open(args.asr, encoding="utf-8"))}
    tok = AutoTokenizer.from_pretrained(agent.MODEL)

    rows = []
    for item in items:
        x = model_input(item)
        said = asr[item["id"]] if asr else None
        user_turns = [t for t in x["history"] if t.get("role") == "user"]
        gold_turns = [t for t in item.get("history", []) if t.get("role") == "user"]
        if said:
            audio_turns = [t for t in user_turns if t.get("audio")]
            for turn, text in zip(audio_turns, said.get("history") or []):
                turn["transcript"] = text
        else:
            for turn, gold in zip(user_turns, gold_turns):
                turn["transcript"] = gold.get("audio_text", "")
        transcript = said["transcript"] if said else item["audio_text"]

        llm = TokenLLM(tok)
        agent.get_llm = lambda llm=llm: llm
        agent.run_agent(transcript, x["context"], x["history"], None, time.monotonic() + 3600, catalog)
        tools = [agent.to_function(t) for t in agent.tools_for(x["context"], catalog)]
        _, late = agent.build_prompt(llm, transcript, x["context"], x["history"], tools, time.monotonic() - 1)
        rows.append({"id": item["id"], "normal": digest(llm.first_ids or []), "late": digest(late)})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    sizes = sorted(r["normal"]["n"] for r in rows)
    print(f"{len(rows)} mẫu -> {out} | token lượt đầu: trung vị {sizes[len(sizes) // 2]}, lớn nhất {sizes[-1]}")
    if args.compare:
        before = {r["id"]: r for r in map(json.loads, open(args.compare, encoding="utf-8"))}
        diff = [r["id"] for r in rows if before.get(r["id"]) != r]
        missing = set(before) - {r["id"] for r in rows}
        print(f"So với {args.compare}: {len(rows) - len(diff)}/{len(rows)} mẫu giống hệt, khác {len(diff)}, thiếu {len(missing)}")
        if diff or missing:
            sys.exit(f"KHÁC: {diff[:20]} {sorted(missing)[:20]}")


if __name__ == "__main__":
    main()
