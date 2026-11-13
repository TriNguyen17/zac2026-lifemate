"""Tìm nguyên nhân kết quả chưa lặp lại giữa các lượt chạy (CAP_NHAT 13/11 tối). Chỉ đo, không sửa code suy luận.
Chỉ chạy trên train/validation (luật 4).

    # Kaggle T4: ASR hai lần rồi cả pipeline hai lần, mỗi lượt một tiến trình riêng, cùng một GPU
    uv run python scripts/kaggle_t4.py --split train --ids analysis/splits/val_ids.txt --script analysis/repro_check.py \
        --slug lifemate-t4-repro --no-smoke --max-wait 6 --env LIFEMATE_ASR_BATCH=4 --env VLLM_USE_FLASHINFER_SAMPLER=0 \
        --asr-dataset mattmoon31/zac2026-asr-phowhisper-medium-lora --llm-dataset phonlm/zac2026-agent-qwen3-4b-sft-v1
    # Kaggle T4: một lượt pipeline có ghi khoảng cách logprob giữa token được chọn và token đứng thứ hai
    ... --slug lifemate-t4-repro-probe --predict-args "--phases probe"
    # Lập lại báo cáo từ thư mục kết quả đã tải về
    uv run python analysis/repro_check.py --report outputs/kaggle/lifemate-t4-repro

Các lượt:
- asr:   gọi lifemate.asr.transcribe đúng như scripts/predict.py (một lần gọi cho audio lịch sử + lượt cuối của mẫu),
         không nạp LLM. Ghi <tag>.asr.jsonl.
- pipe:  dùng đúng setup / warm / predict_one của scripts/predict.py; ghi thêm transcript và agent.TRACE của từng mẫu
         vào <tag>.trace.jsonl, file nộp vào <tag>.jsonl.
- probe: như pipe, nhưng sau warmup thêm logprobs=2 vào SamplingParams để ghi các token mà hai lựa chọn đứng đầu sát
         nhau. Thêm logprobs không đổi phép chọn greedy; báo cáo vẫn so đầu ra của lượt này với lượt pipe để kiểm.

Hạn giờ mặc định ở đây là 300 giây: trên RTX 5090 hạn 25 giây không ràng buộc mẫu nào, còn trên T4 thì có, và mọi quyết
định theo đồng hồ (nén lịch sử, max_new) sẽ tự tạo khác biệt giữa hai lượt mà máy chấm không có. Báo cáo vẫn đánh dấu
mẫu nào có lượt sinh bị giới hạn theo giờ.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# 5 mẫu val khác nhau giữa ba lượt chạy image lifemate:v3 trên RTX 5090 (CAP_NHAT 13/11 tối)
TARGETS = ["train_0267", "train_0996", "train_1049", "train_1144", "train_1146"]
NEAR = 2.0          # ghi lại token có khoảng cách logprob top1 - top2 dưới mức này
TIGHT = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0)


# ---------- Một lượt chạy (tiến trình riêng) ----------

def worker(kind: str, args) -> int:
    from scripts import predict

    ctx = predict.setup(args.data, args.split, args.ids, args.seed)
    if "test" in ctx["split"]:
        sys.exit("Chỉ đo trên train/validation (luật 4).")
    items, split_dir = ctx["items"][: args.limit or None], ctx["split_dir"]
    ctx["items"] = items
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if kind == "asr":
        transcribe, build_vocab = ctx["transcribe"], ctx["build_vocab"]
        t0 = time.monotonic()
        transcribe([str(split_dir / items[0]["audio"])])  # như predict.warm
        print(f"load model: {time.monotonic() - t0:.1f} s", flush=True)
        with open(out, "w", encoding="utf-8") as f:
            for item in items:
                x = predict.model_input(item)
                user_audio = [t["audio"] for t in x["history"] if t.get("role") == "user" and t.get("audio")]
                vocab = build_vocab(x["context"], x["history"]) if os.environ.get("LIFEMATE_ASR_VOCAB") == "1" else None
                texts = transcribe([str(split_dir / p) for p in user_audio + [x["audio"]]], vocab=vocab)
                f.write(json.dumps({"id": item["id"], "texts": texts}, ensure_ascii=False) + "\n")
                f.flush()
        return 0

    agent = ctx["agent"]
    heard: list[list[str]] = []
    real_transcribe = ctx["transcribe"]

    def recording_transcribe(paths, vocab=None):
        texts = real_transcribe(paths, vocab=vocab)
        heard.append(list(texts))
        return texts

    ctx["transcribe"] = recording_transcribe
    print(f"load model: {predict.warm(ctx):.1f} s", flush=True)
    backend = agent.get_llm()
    meta = {"kind": kind, "backend": backend.kind, "time_limit": args.time_limit,
            "speed_model": {k: getattr(backend, k) for k in ("prefill_a", "prefill_b", "decode_c", "decode_d")}}

    margins: list[list[dict]] = []  # mỗi lượt sinh của mẫu hiện tại: các token có hai lựa chọn sát nhau
    if kind == "probe" and backend.kind == "vllm":
        from vllm import SamplingParams
        base_generate, tok = backend.llm.generate, backend.tok

        def sampling(n, ignore_eos):  # như agent._LLMBackend.sampling, thêm logprobs
            return SamplingParams(temperature=0, max_tokens=n, seed=agent.SEED, ignore_eos=ignore_eos, logprobs=2)

        def generate(*a, **kw):
            res = base_generate(*a, **kw)
            near = []
            for i, cand in enumerate(res[0].outputs[0].logprobs or []):
                top = sorted(cand.items(), key=lambda kv: -kv[1].logprob)[:2]
                if len(top) == 2 and top[0][1].logprob - top[1][1].logprob < NEAR:
                    near.append({"i": i, "tok": tok.decode([top[0][0]]), "alt": tok.decode([top[1][0]]),
                                 "m": round(top[0][1].logprob - top[1][1].logprob, 4)})
            margins.append(near)
            return res

        backend.sampling, backend.llm.generate = sampling, generate

    trace_path = out.with_suffix(".trace.jsonl")
    json.dump(meta, open(out.with_suffix(".meta.json"), "w", encoding="utf-8"), indent=1)
    times, errors = [], 0
    with open(out, "w", encoding="utf-8") as fout, open(trace_path, "w", encoding="utf-8") as ftrace:
        for n, item in enumerate(items, 1):
            heard.clear()
            margins.clear()
            agent.TRACE.clear()
            row, error, seconds = predict.predict_one(ctx, item, args.time_limit)
            errors += error
            times.append(seconds)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            rec = {"id": item["id"], "s": round(seconds, 2), "error": error, "texts": [t for call in heard for t in call],
                   "trace": list(agent.TRACE)}
            if kind == "probe":
                rec["margins"] = [list(m) for m in margins]
            ftrace.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ftrace.flush()
            if n % 25 == 0:
                print(f"{n}/{len(items)} mẫu, TB {sum(times) / len(times):.2f}s/mẫu", file=sys.stderr, flush=True)
    print(f"{len(items)} dòng -> {out} | split={ctx['split']} | lỗi {errors} | thời gian/mẫu TB "
          f"{sum(times) / max(len(times), 1):.2f}s, chậm nhất {max(times, default=0):.2f}s", flush=True)
    return 0


# ---------- So sánh ----------

def load(path: Path) -> dict:
    return {r["id"]: r for r in map(json.loads, open(path, encoding="utf-8"))} if path.exists() else {}


def gens(rec: dict) -> list[dict]:
    return [e for e in rec.get("trace", []) if "out" in e]


def time_bound(rec: dict) -> bool:
    """Có lượt sinh bị giới hạn theo đồng hồ: dừng vì giờ, hoặc max_new nhỏ hơn mức trần và mô hình sinh chạm mức đó."""
    g = gens(rec)
    cap = max((e["max_new"] for e in g), default=0)
    return any(e.get("stop") == "time" for e in rec.get("trace", [])) or any(e["n"] >= e["max_new"] < cap for e in g)


def first_diff(a: str, b: str) -> int:
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return n


def compare_asr(a: dict, b: dict) -> dict:
    diff = sorted(i for i in a if a[i]["texts"] != b.get(i, {}).get("texts"))
    return {"samples": len(a), "different": len(diff), "ids": diff,
            "detail": {i: [a[i]["texts"], b.get(i, {}).get("texts")] for i in diff[:20]}}


def compare_pipe(ta: dict, tb: dict, sa: dict, sb: dict) -> dict:
    res = {"samples": len(ta), "rows_different": [], "transcripts_different": [], "gens": 0, "gens_cached_different": 0,
           "samples_cached_different": 0, "time_bound": sorted(i for i in ta if time_bound(ta[i]) or time_bound(tb.get(i, {}))),
           "detail": {}}
    for i in sorted(ta):
        if i not in tb:
            continue
        ra, rb = ta[i], tb[i]
        if ra["texts"] != rb["texts"]:
            res["transcripts_different"].append(i)
        ga, gb = gens(ra), gens(rb)
        cached_diff = [k for k, (x, y) in enumerate(zip(ga, gb)) if x.get("cached") != y.get("cached")]
        res["gens"] += len(ga)
        res["gens_cached_different"] += len(cached_diff)
        res["samples_cached_different"] += bool(cached_diff)
        rows_differ = (sa[i]["tool_calls"], sa[i]["state_hash"]) != (sb[i]["tool_calls"], sb[i]["state_hash"])
        k = next((k for k, (x, y) in enumerate(zip(ga, gb)) if x["out"] != y["out"]), None)
        if rows_differ:
            res["rows_different"].append(i)
        if rows_differ or k is not None or len(ga) != len(gb):
            d = {"rows_differ": rows_differ, "transcripts_differ": ra["texts"] != rb["texts"], "gens": [len(ga), len(gb)],
                 "first_prompt_tokens": [ra["trace"][0].get("prompt_tokens") if ra["trace"] else None,
                                         rb["trace"][0].get("prompt_tokens") if rb["trace"] else None],
                 "time_bound": i in res["time_bound"], "first_gen_different": k}
            if k is not None:
                x, y = ga[k], gb[k]
                p = first_diff(x["out"], y["out"])
                d["at"] = {key: [x.get(key), y.get(key)] for key in ("prompt", "cached", "cached_est", "max_new", "n")}
                d["out_a"], d["out_b"] = x["out"][max(0, p - 80):p + 80], y["out"][max(0, p - 80):p + 80]
            res["detail"][i] = d
    return res


def probe_summary(tp: dict) -> dict:
    per = {}
    for i, rec in tp.items():
        near = [dict(m, gen=k) for k, ms in enumerate(rec.get("margins", [])) for m in ms]
        per[i] = min(near, key=lambda m: m["m"]) if near else None
    mins = {i: m["m"] for i, m in per.items() if m}
    return {"samples": len(tp),
            "samples_min_margin_below": {str(t): sum(v < t for v in mins.values()) for t in TIGHT},
            "tightest_20": sorted(({"id": i, **per[i]} for i in mins), key=lambda m: m["m"])[:20],
            "targets": {i: sorted((dict(m, gen=k) for k, ms in enumerate(tp[i].get("margins", [])) for m in ms),
                                  key=lambda m: m["m"])[:6] for i in TARGETS if i in tp}}


def report(d: Path) -> dict:
    rep = {}
    a1, a2 = load(d / "asr1.asr.jsonl"), load(d / "asr2.asr.jsonl")
    if a1 and a2:
        rep["asr1_vs_asr2"] = compare_asr(a1, a2)
    t = {tag: load(d / f"{tag}.trace.jsonl") for tag in ("pipe1", "pipe2", "probe")}
    s = {tag: load(d / f"{tag}.jsonl") for tag in t}
    if a1 and t["pipe1"]:  # ASR chạy riêng so với ASR trong pipeline (GPU có thêm vLLM)
        rep["asr1_vs_pipe1_transcripts"] = compare_asr(a1, t["pipe1"])
    for x, y in (("pipe1", "pipe2"), ("pipe1", "probe")):
        if t[x] and t[y]:
            rep[f"{x}_vs_{y}"] = compare_pipe(t[x], t[y], s[x], s[y])
    if t["probe"]:
        rep["probe"] = probe_summary(t["probe"])
    for tag in ("pipe1", "pipe2", "probe"):
        if (d / f"{tag}.meta.json").exists():
            rep[f"{tag}_meta"] = json.load(open(d / f"{tag}.meta.json", encoding="utf-8"))
    json.dump(rep, open(d / "repro_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    lines = []
    for key, r in rep.items():
        if key.startswith("asr"):
            lines.append(f"{key}: {r['different']}/{r['samples']} mẫu khác transcript {r['ids'][:10]}; "
                         f"trong 5 mẫu đích: {[i for i in TARGETS if i in r['ids']]}")
        elif "_vs_" in key:
            lines.append(f"{key}: {len(r['rows_different'])}/{r['samples']} mẫu khác tool_calls/state_hash {r['rows_different'][:10]}; "
                         f"khác transcript {len(r['transcripts_different'])}; mẫu có lượt sinh khác {len(r['detail'])}; "
                         f"lượt sinh khác số token cache {r['gens_cached_different']}/{r['gens']} "
                         f"({r['samples_cached_different']} mẫu); mẫu bị giới hạn theo giờ {len(r['time_bound'])}")
            for i, x in r["detail"].items():
                lines.append(f"  {i}: lượt sinh đầu tiên khác = {x['first_gen_different']}, {x.get('at')}, "
                             f"transcript khác = {x['transcripts_differ']}, theo giờ = {x['time_bound']}")
        elif key == "probe":
            lines.append(f"probe: số mẫu có token sát nhau (top1 - top2 dưới ngưỡng): {r['samples_min_margin_below']}")
            for i, ms in r["targets"].items():
                lines.append(f"  {i}: " + "; ".join(f"lượt {m['gen']} token {m['i']} {m['tok']!r}/{m['alt']!r} {m['m']}" for m in ms))
    text = "\n".join(lines)
    (d / "repro_report.txt").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return rep


# ---------- Điều phối ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--out", help="file nộp của lượt pipeline đầu; các file khác ghi cạnh nó")
    ap.add_argument("--split")
    ap.add_argument("--ids")
    ap.add_argument("--time-limit", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N mẫu đầu để thử nhanh")
    ap.add_argument("--phases", default="asr1,asr2,pipe1,pipe2", help="các lượt, mỗi lượt một tiến trình: asrN, pipeN, probe")
    ap.add_argument("--worker", help="(nội bộ) asr | pipe | probe")
    ap.add_argument("--report", help="chỉ lập lại báo cáo từ thư mục kết quả")
    args = ap.parse_args()

    if args.report:
        report(Path(args.report))
        return
    if args.worker:
        sys.exit(worker(args.worker, args))

    out = Path(args.out)
    d = out.parent
    d.mkdir(parents=True, exist_ok=True)
    for tag in args.phases.split(","):
        kind = tag.rstrip("0123456789")
        target = d / (f"{tag}.asr.jsonl" if kind == "asr" else f"{tag}.jsonl")
        cmd = [sys.executable, __file__, "--worker", kind, "--data", args.data, "--out", str(target),
               "--time-limit", str(args.time_limit), "--seed", str(args.seed), "--limit", str(args.limit)]
        cmd += (["--split", args.split] if args.split else []) + (["--ids", args.ids] if args.ids else [])
        t0 = time.monotonic()
        with open(d / f"{tag}.log", "w") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO).returncode
        tail = open(d / f"{tag}.log", encoding="utf-8", errors="replace").read()[-1500:]
        print(f"== {tag}: mã thoát {code}, {time.monotonic() - t0:.0f} s\n{tail}", flush=True)
    first = next((d / f"{tag}.jsonl" for tag in args.phases.split(",") if not tag.startswith("asr")), None)
    if first and first.exists() and first != out:
        shutil.copyfile(first, out)
    report(d)


if __name__ == "__main__":
    main()
