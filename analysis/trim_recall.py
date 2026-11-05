"""Đo cách bớt schema của lifemate/agent.py (trim_tools): khi cài đủ app của catalog train, app của đáp án có còn trong prompt không.

Chỉ dùng train_ids (không dùng val hay test), nhãn train và tokenizer thật, không cần GPU. Không import vào code suy luận (luật 1).

    HF_HUB_OFFLINE=1 uv run python analysis/trim_recall.py --data ../data/lifemate/train+public_test/train \
        --asr outputs/kaggle-datasets/asr-oof/asr_oof_train.jsonl
"""
import argparse
import json
import multiprocessing
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lifemate import agent  # noqa: E402

_STATE = {}


class Tokenizes:
    encode = agent._LLMBackend.encode

    def __init__(self, tok):
        self.tok = tok


def gold_apps(item) -> set[str]:
    apps = set()
    for call in item["label"]["tool_calls"]:
        apps.add(str(call["arguments"].get("tool_name")).split(".")[0] if call["name"] == agent.ASK_TOOL else call["name"].split(".")[0])
    return apps - {"sys"}


def setup(catalog, budget, tok):
    agent.PROMPT_BUDGET = budget
    context = {"installed_apps": {a["id"]: {"tools": [t["name"] for t in a["tools"]]} for a in catalog["apps"]}}
    _STATE.update(llm=Tokenizes(tok), specs=agent.tools_for(context, catalog))


def one(job) -> tuple[bool, bool, int]:
    """(giữ đủ app bằng trim_tools, giữ đủ app nếu bớt ngẫu nhiên cùng số app, số app còn lại)."""
    item, transcript, seed = job
    llm, specs = _STATE["llm"], _STATE["specs"]
    context = {k: v for k, v in item["context"].items() if k != "installed_apps"}
    messages, _ = agent.build_prompt(llm, transcript, context, [], [])  # messages không phụ thuộc tools
    history = [dict(t, transcript=t.get("audio_text")) for t in item.get("history", [])]
    tools, _ = agent.trim_tools(llm, messages, specs, transcript, history)
    kept = {t["function"]["name"].split(".")[0] for t in tools} - {"sys"}
    apps = sorted({t["name"].split(".")[0] for t in specs} - {"sys"})
    return gold_apps(item) <= kept, gold_apps(item) <= set(random.Random(seed).sample(apps, len(kept))), len(kept)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="thư mục split train")
    ap.add_argument("--asr", help="asr_oof_train.jsonl: đo thêm trên transcript chia đôi của train_ids")
    ap.add_argument("--budgets", default="12928,6000")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    data = Path(args.data)
    if "test" in data.name:
        sys.exit("Chỉ chạy trên train (luật 4).")
    catalog = json.load(open(data / "train_tools_catalog.json", encoding="utf-8"))
    wanted = {line.strip() for line in open(REPO / "analysis/splits/train_ids.txt") if line.strip()}
    items = [it for it in map(json.loads, open(data / "train.jsonl", encoding="utf-8")) if it["id"] in wanted]
    items = [it for it in items if gold_apps(it)]
    asr = {r["id"]: r for r in map(json.loads, open(args.asr, encoding="utf-8"))} if args.asr else None
    tok = AutoTokenizer.from_pretrained(agent.MODEL)
    for budget in map(int, args.budgets.split(",")):
        for name in ["gold", "asr"] if asr else ["gold"]:
            jobs = [(it, it["audio_text"] if name == "gold" else asr[it["id"]]["transcript"], 2026 + i) for i, it in enumerate(items)]
            with multiprocessing.Pool(args.workers, setup, (catalog, budget, tok)) as pool:
                rows = pool.map(one, jobs, chunksize=16)
            n = len(rows)
            print(f"ngân sách {budget:>5} | {name:<4} | giữ đủ app của đáp án {sum(r[0] for r in rows)}/{n} = {100 * sum(r[0] for r in rows) / n:.1f}% "
                  f"| bớt ngẫu nhiên {100 * sum(r[1] for r in rows) / n:.1f}% | giữ TB {sum(r[2] for r in rows) / n:.1f} app", flush=True)


if __name__ == "__main__":
    main()
