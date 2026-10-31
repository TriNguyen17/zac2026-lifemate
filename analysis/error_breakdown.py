"""Phân loại lỗi agent trên validation theo nguyên nhân chính, tách seen/unseen và tính số điểm mất cho từng loại.

Bổ sung cho error_report.py (liệt kê từng mẫu): ở đây mỗi mẫu sai nhận đúng một loại, nên cộng các dòng ra đủ số điểm mất.
Thứ tự xét loại: đáp án rỗng → sai state (hỏi thay vì làm, làm thay vì hỏi, chọn sai tool ghi, thiếu lệnh ghi, thừa lệnh
ghi, sai tham số lệnh ghi) → đúng state nhưng lệch call. Với "sai tham số" ghi thêm nhóm tham số lệch (ID, ngày giờ, số,
văn bản fuzzy, khác); với "thiếu lệnh ghi" ghi lý do dừng lấy từ <submission>.trace.jsonl nếu có. Chỉ dùng trên train.

    python3 analysis/error_breakdown.py --root $D --submission outputs/kaggle/<slug>/submission.jsonl \
        [--trace outputs/kaggle/<slug>/submission.trace.jsonl] [--out outputs/errors_breakdown.md]
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scorer import call_matches, fuzzy_params, load_jsonl, read_ids, score_file  # noqa: E402

SPLITS = Path(__file__).parent / "splits"
ASK = "sys.ask_missing_info"
_TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}|^\d{1,2}:\d{2}")


def param_group(key, gold_val, sub_val, fuzzy: set) -> str:
    if key in fuzzy:
        return "văn bản fuzzy"
    if gold_val is None or sub_val is None:
        return "thiếu/thừa tham số"
    if key == "id" or key.endswith(("_id", "_ids")):
        return "ID"
    if any(isinstance(v, str) and _TIME_RE.match(v) for v in (gold_val, sub_val)):
        return "ngày giờ"
    if any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (gold_val, sub_val)):
        return "số"
    return "khác (enum, chuỗi)"


def diff_groups(gold_calls, sub_calls, names, fuzzy) -> Counter:
    """Nhóm tham số lệch giữa lời gọi gold chưa khớp và lời gọi nộp cùng tên gần nhất (ít khóa lệch nhất)."""
    groups = Counter()
    subs = [s for s in sub_calls if s["name"] in names]
    for g in gold_calls:
        if g["name"] not in names or any(call_matches(s, g, fuzzy) for s in subs):
            continue
        best = None
        for s in subs:
            if s["name"] != g["name"]:
                continue
            ga, sa = g.get("arguments") or {}, s.get("arguments") or {}
            keys = [k for k in set(ga) | set(sa) if not call_matches({"name": g["name"], "arguments": {k: sa.get(k)}},
                                                                     {"name": g["name"], "arguments": {k: ga.get(k)}}, fuzzy)]
            if best is None or len(keys) < len(best[0]):
                best = (keys, ga, sa)
        if best:
            for k in best[0]:
                groups[param_group(k, best[1].get(k), best[2].get(k), fuzzy.get(g["name"], set()))] += 1
    return groups


def stop_reason(trace) -> str:
    """Lý do vòng lặp agent dừng, theo agent.TRACE của lượt chạy."""
    if not trace:
        return "không có vết"
    last = trace[-1]
    if "stop" in last:
        return {"time": "hết giờ", "context": "hết ngữ cảnh"}.get(last["stop"], last["stop"])
    if "invalid" in last:
        return "sai schema lần 2"
    outs = [t for t in trace if "out" in t]
    if "out" in last and "<tool_call>" not in last["out"]:
        return "tự dừng (XONG)"
    return "đủ 8 lượt" if len(outs) >= 8 else "khác"


def classify(gold, sub, ran, state_ok, m, trace) -> tuple[str, str]:
    """(loại, chi tiết) cho một mẫu chưa đúng hết. ran: các lời gọi nộp không bị từ chối vì sai schema."""
    if not gold:
        return "gọi tool khi đáp án rỗng", "đọc" if all(c.get("kind") == "read" for c in ran) else "có ghi"
    w_g = Counter(c["name"] for c in gold if c.get("kind") == "write")
    w_s = Counter(c["name"] for c in ran if c.get("kind") == "write")
    ask_g, ask_s = any(c["name"] == ASK for c in gold), any(c["name"] == ASK for c in ran)
    if not state_ok:
        if ask_s and not ask_g and w_g - w_s:
            return "hỏi lại thay vì làm", ""
        if ask_g and not ask_s and w_s - w_g:
            return "làm thay vì hỏi", ""
        if w_g - w_s and w_s - w_g:
            return "chọn sai tool ghi", ""
        if w_g - w_s:
            return "thiếu lệnh ghi", stop_reason(trace)
        if w_s - w_g:
            return "thừa lệnh ghi", ""
        return "sai tham số lệnh ghi", ""
    if m == 0:
        return "đúng state nhưng M = 0", ""
    return "đúng state, lệch call", ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--submission", required=True)
    ap.add_argument("--trace", help="mặc định <submission bỏ .jsonl>.trace.jsonl nếu có")
    ap.add_argument("--ids", default=str(SPLITS / "val_ids.txt"))
    ap.add_argument("--seen", default=str(SPLITS / "val_seen_ids.txt"))
    ap.add_argument("--out", help="ghi bảng Markdown (kèm id mẫu, chỉ để trên máy mình)")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    split_dir = root / args.split
    final, results, _ = score_file(root, args.split, args.submission, read_ids(args.ids))
    from zaic_tools import ToolEnv  # score_file đã thêm zaic_tools của split vào sys.path

    catalog = json.load(open(split_dir / f"{args.split}_tools_catalog.json", encoding="utf-8"))
    kinds = {t["name"]: t["kind"] for app in catalog["apps"] for t in app["tools"]}
    fuzzy = fuzzy_params(catalog)
    samples = {r["id"]: r for r in load_jsonl(split_dir / f"{args.split}.jsonl")}
    subs = {r["id"]: r for r in load_jsonl(args.submission)}
    trace_path = Path(args.trace) if args.trace else Path(args.submission).with_suffix(".trace.jsonl")
    traces = {r["id"]: r.get("trace") for r in load_jsonl(trace_path)} if trace_path.exists() else {}
    seen = set(read_ids(args.seen))

    rows = []
    for r in results:
        sid = r["id"]
        gold = [dict(c, kind=kinds.get(c["name"])) for c in samples[sid]["label"]["tool_calls"]]
        sub = [dict(c, kind=kinds.get(c.get("name"))) for c in subs.get(sid, {}).get("tool_calls") or []]
        env = ToolEnv(args.split, sid, root=root)
        outs = [env.call(c.get("name"), c.get("arguments") or {}) for c in sub]
        ran = [c for c, o in zip(sub, outs) if o.get("ok") is not False]
        row = {"id": sid, "group": "seen" if sid in seen else "unseen", "score": r["score"], "lost": 1 - r["score"],
               "rejected": len(sub) - len(ran), "not_done": sum(o.get("done") is False for o in outs)}
        if r["score"] >= 1.0:
            row["cat"], row["detail"] = ("đúng (đáp án rỗng)", "") if not gold else ("đúng hết", "")
        else:
            state_ok = r["reason"] not in ("sai state (hash khác)", "thiếu dòng")
            row["cat"], row["detail"] = classify(gold, sub, ran, state_ok, r.get("M", 0), traces.get(sid))
            if row["cat"] == "sai tham số lệnh ghi":
                row["params"] = diff_groups(gold, ran, {c["name"] for c in gold if c["kind"] == "write"}, fuzzy)
            elif row["cat"] in ("đúng state nhưng M = 0", "đúng state, lệch call"):
                # state đúng mà lệnh ghi vẫn lệch: chỉ có thể ở trường state bỏ qua (văn bản tự do) hay lệnh ghi thừa/thiếu
                # không đổi state (vd. ID không có, done: false)
                g, s = Counter(c["name"] for c in gold), Counter(c["name"] for c in ran)
                kind = {"read": "đọc", "write": "ghi"}
                row["params"] = Counter(f"thiếu lệnh {kind.get(kinds.get(k), 'hỏi')}" for k in (g - s).elements())
                row["params"] += Counter(f"thừa lệnh {kind.get(kinds.get(k), 'hỏi')}" for k in (s - g).elements())
                row["params"] += Counter(f"sai tham số lệnh {kind.get(c['kind'], 'hỏi')}" for c in gold
                                         if c["kind"] != "write" and c["name"] in s
                                         and not any(call_matches(x, c, fuzzy) for x in ran))
                row["params"] += Counter({f"lệnh ghi lệch {k}": v for k, v in diff_groups(
                    gold, ran, {c["name"] for c in gold if c["kind"] == "write"}, fuzzy).items()})
        rows.append(row)

    n = len(rows)
    by_cat = defaultdict(list)
    for row in rows:
        by_cat[row["cat"]].append(row)
    order = sorted(by_cat, key=lambda k: -sum(x["lost"] for x in by_cat[k]))

    def line(name, items):
        cnt = Counter(x["group"] for x in items)
        lost = 100 * sum(x["lost"] for x in items) / n
        return f"| {name} | {len(items)} | {cnt['seen']} | {cnt['unseen']} | {lost:.2f} |"

    out = [f"# Phân loại lỗi — `{args.submission}`", "",
           f"Điểm **{final:.2f}** trên {n} mẫu ({len(seen & {r['id'] for r in rows})} seen). "
           "Điểm mất = phần điểm trên thang 100 của cả tập mà loại lỗi đó làm mất.", "",
           "| Loại | Mẫu | Seen | Unseen | Điểm mất |", "|---|---|---|---|---|"]
    out += [line(k, by_cat[k]) for k in order]
    for cat in ("thiếu lệnh ghi", "gọi tool khi đáp án rỗng"):
        if cat in by_cat:
            out += ["", f"## {cat}: theo chi tiết", "", "| Chi tiết | Mẫu | Seen | Unseen | Điểm mất |", "|---|---|---|---|---|"]
            details = defaultdict(list)
            for x in by_cat[cat]:
                details[x["detail"]].append(x)
            out += [line(k or "(trống)", v) for k, v in sorted(details.items(), key=lambda kv: -len(kv[1]))]
    for cat in ("sai tham số lệnh ghi", "đúng state, lệch call", "đúng state nhưng M = 0"):
        if cat in by_cat:
            out += ["", f"## {cat}: nhóm lệch (đếm lời gọi)", ""]
            for grp in ("seen", "unseen"):
                tot = sum((x.get("params", Counter()) for x in by_cat[cat] if x["group"] == grp), Counter())
                out.append(f"- {grp}: " + (", ".join(f"{k} {v}" for k, v in tot.most_common() if v) or "—"))
    out += ["", f"Lời gọi bị từ chối vì sai schema: {sum(x['rejected'] for x in rows)} "
            f"(ở {sum(1 for x in rows if x['rejected'])} mẫu); lời gọi chạy nhưng done: false (ID không có, không đủ "
            f"tiền...): {sum(x['not_done'] for x in rows)} (ở {sum(1 for x in rows if x['not_done'])} mẫu)."]
    text = "\n".join(out)
    print(text)
    if args.out:
        ids = ["", "## Id theo loại (chỉ để trên máy mình)", ""]
        ids += [f"- {k}: " + ", ".join(x["id"] for x in by_cat[k]) for k in order if k not in ("đúng hết", "đúng (đáp án rỗng)")]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n" + "\n".join(ids) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
