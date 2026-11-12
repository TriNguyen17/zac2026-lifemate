"""Thử nhánh bớt schema của lifemate/agent.py (trim_tools, PR #12) với mô hình thật: mẫu val được cài thêm app của catalog train.

Chỉ chạy trên train/validation, chỉ dùng catalog và mẫu của train (luật 4). Chạy trên Kaggle T4:

    uv run python scripts/kaggle_t4.py --split train --script analysis/run_many_apps.py --no-smoke \
        --llm-dataset phonlm/zac2026-agent-qwen3-4b-sft-v1 --slug lifemate-t4-many-apps-tl25
    uv run python scripts/kaggle_t4.py --split train --script analysis/run_many_apps.py --no-smoke \
        --llm-dataset phonlm/zac2026-agent-qwen3-4b-sft-v1 --slug lifemate-t4-many-apps-tl75 --predict-args "--time-limit 75"

Lập bảng sau khi kernel xong (không cần GPU):

    uv run python analysis/run_many_apps.py --table outputs/kaggle/lifemate-t4-many-apps-tl75

Cách làm: lấy 20 mẫu val theo seed (12 app đã thấy, 8 app chưa thấy, theo tỉ lệ 181/119). Mỗi mẫu chạy 5 bản: bản gốc và các
bản cài 25, 34, 40, 46 app. App thêm lấy ngẫu nhiên theo seed từ catalog train, lồng nhau (25 ⊂ 34 ⊂ 40 ⊂ 46), mỗi app thêm đủ
mọi tool như context_for của analysis/test_prompt_overflow.py. Cách đếm cũng như file đó: mức n = n app cộng sys; riêng mức
46 = cả catalog train (45 app cộng sys). Transcript là audio_text (như analysis/eval_agent_gold.py), nên thời gian ở đây
CHƯA gồm ASR.

Mỗi bản một ToolEnv mới của cùng id (script đo trong analysis/, không phải code suy luận). State của env vẫn là của mẫu gốc:
lời gọi tới app thêm vào sẽ lỗi hoặc tính là lời gọi thừa, nên điểm của các bản thêm app chỉ để so với bản gốc.
Thứ tự chạy xoay vòng để hai bản liền nhau khác cả mẫu lẫn mức, tránh prefix cache của vLLM làm đẹp thời gian.

File ra, cạnh --out: --out = bản gốc (để kaggle_t4.py chạy --validate), many_apps_<mức>.jsonl, many_apps_stats.jsonl
(mỗi bản một dòng số đo), many_apps_trace.jsonl (agent.TRACE từng bản).
"""
import argparse
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

SPLITS = REPO / "analysis" / "splits"
LEVELS = (25, 34, 40, 46)
BASE = 0  # mức 0 = bản gốc của mẫu


def read_ids(path) -> list[str]:
    return [line.strip() for line in open(path, encoding="utf-8") if line.strip()]


def pick_ids(n: int, seed: int) -> list[str]:
    """n mẫu val cố định theo seed, chia theo tỉ lệ app đã thấy / chưa thấy của val (181/119)."""
    seen, unseen = sorted(read_ids(SPLITS / "val_seen_ids.txt")), sorted(read_ids(SPLITS / "val_unseen_ids.txt"))
    n_seen = round(n * len(seen) / (len(seen) + len(unseen)))
    rng = random.Random(seed)
    return rng.sample(seen, n_seen) + rng.sample(unseen, n - n_seen)


def added_apps(item: dict, level: int, non_sys: list[str], seed: int) -> list[str]:
    """App thêm vào để mẫu có `level` app (không tính sys; mức 46 = mọi app của catalog). Lồng nhau giữa các mức."""
    installed = item["context"]["installed_apps"]
    rest = [a for a in non_sys if a not in installed]
    random.Random(f"{seed}:{item['id']}").shuffle(rest)
    return rest[: max(0, min(level, len(non_sys)) - len(installed))] if level != BASE else []


def app_of(name) -> str:
    return str(name).split(".")[0]


def gold_apps(item: dict, ask_tool: str) -> set[str]:
    """App mà đáp án cần thấy trong prompt: app của từng lời gọi, và app của tool được hỏi trong sys.ask_missing_info."""
    apps = set()
    for call in item["label"]["tool_calls"]:
        target = (call.get("arguments") or {}).get("tool_name") if call["name"] == ask_tool else call["name"]
        if target:
            apps.add(app_of(target))
    return apps - {"sys"}


def run(args):
    from scripts.predict import locate_split, model_input, set_seed

    set_seed(args.seed)
    root, split = locate_split(Path(args.data), args.split)
    if "test" in split:
        sys.exit("Chỉ chạy trên train/validation (luật 4).")
    split_dir = root / split
    sys.path.insert(0, str(split_dir))  # zaic_tools của chính split này (luật 7)
    from zaic_tools import ToolEnv

    from lifemate import agent

    ids = read_ids(args.ids) if args.ids else pick_ids(args.n, args.seed)
    by_id = {}
    for line in open(split_dir / f"{split}.jsonl", encoding="utf-8"):
        if line.strip():
            item = json.loads(line)
            if item["id"] in ids:
                by_id[item["id"]] = item
    items = [by_id[i] for i in ids][: args.limit or None]
    catalog = json.load(open(split_dir / f"{split}_tools_catalog.json", encoding="utf-8"))
    tools_of = {a["id"]: [t["name"] for t in a["tools"]] for a in catalog["apps"]}
    non_sys = [a for a in tools_of if a != "sys"]
    levels = [BASE, *args.levels]

    # Ghi lại app còn giữ sau khi bớt schema mà không sửa agent.py: bọc trim_tools từ bên ngoài
    kept_log = []
    real_trim = agent.trim_tools

    def trim_spy(*a, **kw):
        tools, token_ids = real_trim(*a, **kw)
        names = [(t.get("function") or t).get("name") for t in tools]
        kept_log.append(sorted({app_of(n) for n in names} - {"sys"}))
        return tools, token_ids

    agent.trim_tools = trim_spy

    load_start = time.monotonic()
    agent.warmup()
    load_time = time.monotonic() - load_start

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = os.environ.get("LIFEMATE_LLM", agent.MODEL)
    files = sorted((p.name, p.stat().st_size) for p in Path(model).glob("*")) if Path(model).is_dir() else []
    json.dump({"llm": model, "llm_files": files, "time_limit": args.time_limit, "seed": args.seed, "ids": [it["id"] for it in items],
               "levels": levels, "load_s": round(load_time, 1), "prompt_budget": agent.PROMPT_BUDGET},
              open(out.parent / "many_apps_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    rows = {level: {} for level in levels}
    errors, n_runs = 0, 0
    with open(out.parent / "many_apps_stats.jsonl", "w", encoding="utf-8") as fstats, \
            open(out.parent / "many_apps_trace.jsonl", "w", encoding="utf-8") as ftrace:
        for r in range(len(levels)):
            for j, item in enumerate(items):
                level = levels[(j + r) % len(levels)]  # xoay vòng: hai bản liền nhau khác cả mẫu lẫn mức
                added = added_apps(item, level, non_sys, args.seed)
                x = model_input(item)
                for turn, gold in zip(x["history"], item.get("history", [])):
                    if turn.get("role") == "user":
                        turn["transcript"] = gold.get("audio_text", "")
                context = dict(x["context"], installed_apps={**x["context"]["installed_apps"],
                                                              **{a: {"tools": tools_of[a]} for a in added}})
                kept_log.clear()
                agent.TRACE.clear()
                error = None
                start = time.monotonic()
                env = ToolEnv(split, item["id"], root=root)  # mỗi bản một ToolEnv mới
                try:
                    agent.run_agent(item["audio_text"], context, x["history"], env, start + args.time_limit, catalog)
                except Exception:
                    errors += 1
                    error = traceback.format_exc()
                    print(f"[{item['id']} mức {level}] lỗi:\n{error}", file=sys.stderr)
                seconds = time.monotonic() - start
                calls = env.get_tool_calls()
                rows[level][item["id"]] = {"id": item["id"], "tool_calls": calls, "state_hash": env.get_state_hash()}

                trace = list(agent.TRACE)
                gens = [t for t in trace if "out" in t]
                proposed = [c for t in gens for c in agent.parse_tool_calls(t["out"])]
                need = gold_apps(item, agent.ASK_TOOL)
                kept = kept_log[-1] if kept_log else None
                stat = {
                    "id": item["id"], "level": level, "apps": len(context["installed_apps"]), "s": round(seconds, 2),
                    "error": error.strip().splitlines()[-1] if error else None,
                    "n_calls": len(calls), "n_gens": len(gens),
                    "prompt_first": trace[0].get("prompt_tokens") if trace else None,          # trước khi bớt schema
                    "prompt_sent_first": gens[0]["prompt"] if gens else None,                  # lượt đầu thật sự đưa vào mô hình
                    "prompt_sent_max": max((t["prompt"] for t in gens), default=None),
                    "ctx_max": max((t["prompt"] + t["n"] for t in gens), default=None),          # prompt + token sinh ra
                    "cached_first": gens[0].get("cached") if gens else None,
                    "trimmed": kept is not None,
                    "prompt_after_trim": next((t["prompt_tokens"] for t in trace if "trimmed_tools" in t), None),
                    "kept_apps": kept, "gold_apps": sorted(need),
                    "gold_kept": None if not need else kept is None or need <= set(kept),
                    "stop": next((t["stop"] for t in trace if "stop" in t), None),
                    "proposed_added": sum(app_of(c["name"]) in added for c in proposed),       # mô hình đề xuất tool của app thêm vào
                    "called_added": sum(app_of(c["name"]) in added for c in calls),            # trong đó đã vào log của env
                }
                fstats.write(json.dumps(stat, ensure_ascii=False) + "\n")
                fstats.flush()
                ftrace.write(json.dumps({"id": item["id"], "level": level, "trace": trace}, ensure_ascii=False) + "\n")
                n_runs += 1
                print(f"{n_runs}/{len(levels) * len(items)} {item['id']} mức {level}: {seconds:.1f}s, {len(calls)} lời gọi, "
                      f"prompt {stat['prompt_first']} -> {stat['prompt_sent_first']}, dừng {stat['stop']}", file=sys.stderr, flush=True)

    for level in levels:
        path = out if level == BASE else out.parent / f"many_apps_{level}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for item in items:  # luôn đủ một dòng cho mỗi mẫu
                f.write(json.dumps(rows[level][item["id"]], ensure_ascii=False) + "\n")
    print(f"{len(items)} dòng -> {out} | split={split} | {n_runs} bản ({len(items)} mẫu x {len(levels)} mức) | "
          f"nạp mô hình {load_time:.1f}s | lỗi {errors} | hạn {args.time_limit:g}s")


def table(args):
    from analysis.scorer import score_file

    d = Path(args.table)
    meta = json.load(open(d / "many_apps_meta.json", encoding="utf-8"))
    stats = [json.loads(line) for line in open(d / "many_apps_stats.jsonl", encoding="utf-8") if line.strip()]
    ids = meta["ids"]
    scores = {}
    for level in meta["levels"]:
        path = d / ("submission.jsonl" if level == BASE else f"many_apps_{level}.jsonl")
        _, results, _ = score_file(args.root, "train", path, ids)
        scores[level] = {r["id"]: r["score"] for r in results}
    base = scores[BASE]

    print(f"LLM: {meta['llm']} | hạn {meta['time_limit']:g} s | {len(ids)} mẫu val | ngân sách prompt {meta['prompt_budget']} token | "
          "transcript đúng, thời gian chưa gồm ASR\n")
    print("| Mức app | Số app (không tính sys) | Bản | Lỗi | Không lời gọi | Dừng vì giờ | Vượt 30 s | Chậm nhất (s) | Bị bớt schema | "
          "Prompt lượt đầu trước bớt (max) | Prompt lượt đầu đưa vào mô hình (min–max) | Prompt + sinh (max) | Còn đủ app đáp án | "
          "Có đề xuất tool app thêm | Điểm | So với bản gốc | Tốt hơn / kém hơn |")
    print("|" + "---|" * 17)
    for level in meta["levels"]:
        s = [x for x in stats if x["level"] == level]
        apps = sorted({x["apps"] for x in s})
        sent = [x["prompt_sent_first"] for x in s if x["prompt_sent_first"]]
        gold = [x["gold_kept"] for x in s if x["gold_kept"] is not None]
        sc = scores[level]
        mean = 100 * sum(sc.values()) / len(sc)
        mean_base = 100 * sum(base.values()) / len(base)
        name = "gốc" if level == BASE else f"{level} (cả catalog)" if level == 46 else f"{level} + sys"
        print(f"| {name} | {apps[0]}–{apps[-1]} | {len(s)} | {sum(x['error'] is not None for x in s)} | "
              f"{sum(x['n_calls'] == 0 for x in s)} | {sum(x['stop'] == 'time' for x in s)} | {sum(x['s'] > 30 for x in s)} | "
              f"{max(x['s'] for x in s):.1f} | {sum(x['trimmed'] for x in s)} | {max(x['prompt_first'] or 0 for x in s)} | "
              f"{min(sent, default=0)}–{max(sent, default=0)} | {max(x['ctx_max'] or 0 for x in s)} | "
              f"{sum(gold)}/{len(gold)} | {sum(x['proposed_added'] > 0 for x in s)} | {mean:.2f} | {mean - mean_base:+.2f} | "
              f"{sum(sc[i] > base[i] for i in ids)} / {sum(sc[i] < base[i] for i in ids)} |")
    print("\n“Không lời gọi” gồm cả mẫu mà đáp án cũng rỗng. “Còn đủ app đáp án” chỉ tính mẫu có đáp án khác rỗng; bản không bị bớt "
          "schema thì luôn đủ. Điểm của bản thêm app chỉ để so với bản gốc (state của env không có app thêm vào).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="thư mục split train, vd. ../data/lifemate/train+public_test/train")
    ap.add_argument("--split", help="chỉ cần khi --data chứa nhiều split")
    ap.add_argument("--out", help="file kết quả của bản gốc; các file khác nằm cạnh nó")
    ap.add_argument("--ids", help="file id thay cho cách chọn theo seed")
    ap.add_argument("--n", type=int, default=20, help="số mẫu val chọn theo seed")
    ap.add_argument("--levels", type=lambda s: [int(v) for v in s.split(",")], default=list(LEVELS))
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N mẫu đầu để thử nhanh")
    ap.add_argument("--time-limit", type=float, default=25.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--table", help="thư mục kết quả đã tải về: chấm điểm từng mức và in bảng, không chạy mô hình")
    ap.add_argument("--root", default=str(REPO.parent / "data/lifemate/train+public_test"), help="thư mục chứa train/ (cho --table)")
    args = ap.parse_args()
    if args.table:
        table(args)
    elif args.data and args.out:
        run(args)
    else:
        ap.error("cần --data và --out, hoặc --table")


if __name__ == "__main__":
    main()
