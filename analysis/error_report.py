"""Xuất các mẫu sai trên validation để cả đội phân tích lỗi mỗi tối (mục 6 và 14.3 của Hồ sơ chiến lược).

Xếp theo số điểm bị mất; cùng mức thì lỗi làm sai state (lệnh ghi) lên trước. Mỗi mẫu có câu gốc (audio_text),
transcript ASR nếu có, lời gọi đáp án, lời gọi đã nộp và nhãn lỗi gợi ý. Chỉ dùng trên train (đọc nhãn).

    python3 analysis/error_report.py --root $D --submission outputs/val.jsonl --ids analysis/splits/val_ids.txt \
        [--transcripts outputs/val_transcripts.jsonl] [--top 20] [--out outputs/errors.md]
"""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
TODAY = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).date()  # giờ GMT+7 như BTC
from scorer import call_matches, fuzzy_params, load_jsonl, read_ids, score_file  # noqa: E402


def tool_kinds(catalog) -> dict:
    return {t["name"]: t["kind"] for app in catalog["apps"] for t in app["tools"]}


def label_errors(sub_calls, gold_calls, rejected, kinds, fuzzy, state_ok) -> list[str]:
    """Nhãn lỗi gợi ý; cả đội vẫn tự gán nguyên nhân cuối cùng (ASR / chọn tool / tham số / thiếu bước / thừa bước).
    rejected: chỉ số các lời gọi bị từ chối vì sai schema (không tính chúng vào thừa/thiếu)."""
    if not gold_calls:
        return ["lẽ ra không gọi tool nào"]
    labels = [f"{len(rejected)} lời gọi bị từ chối (sai schema)"] if rejected else []
    kind = {"write": "ghi", "read": "đọc"}
    ran = [s for i, s in enumerate(sub_calls) if i not in rejected]
    gold_names, sub_names = Counter(g["name"] for g in gold_calls), Counter(s.get("name") for s in ran)
    for name in gold_names - sub_names:
        labels.append(f"thiếu lệnh {kind.get(kinds.get(name), 'meta')} {name}")
    for name in sub_names - gold_names:
        labels.append(f"thừa lệnh {kind.get(kinds.get(name), 'meta')} {name}")
    for name in gold_names & sub_names:
        if any(not any(call_matches(s, g, fuzzy) for s in ran) for g in gold_calls if g["name"] == name):
            labels.append(f"sai tham số lệnh {kind.get(kinds.get(name), 'meta')} {name}")
    if not state_ok and not any("ghi" in x for x in labels):
        labels.append("sai state (xem kỹ tham số)")
    return sorted(set(labels)) or ["lệch call"]


def category(label: str) -> str:
    """Bỏ tên tool khỏi nhãn để đếm theo loại lỗi."""
    if label.startswith(("thiếu lệnh", "thừa lệnh", "sai tham số lệnh")):
        return label.rsplit(" ", 1)[0]
    return "lời gọi bị từ chối (sai schema)" if "bị từ chối" in label else label


def fmt_calls(calls) -> str:
    if not calls:
        return "    (không gọi tool nào)"
    return "\n".join("    " + json.dumps(c, ensure_ascii=False) for c in calls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--submission", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--transcripts", help="JSONL {id, transcript} mà agent đã dùng, để so với câu gốc")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", default=f"outputs/errors_{TODAY:%Y%m%d}.md")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    split_dir = root / args.split
    final, results, _ = score_file(root, args.split, args.submission, read_ids(args.ids))
    from zaic_tools import ToolEnv  # score_file đã thêm zaic_tools của split vào sys.path

    samples = {r["id"]: r for r in load_jsonl(split_dir / f"{args.split}.jsonl")}
    subs = {r["id"]: r for r in load_jsonl(args.submission)}
    catalog = json.load(open(split_dir / f"{args.split}_tools_catalog.json", encoding="utf-8"))
    kinds, fuzzy = tool_kinds(catalog), fuzzy_params(catalog)
    asr = {r["id"]: r["transcript"] for r in load_jsonl(args.transcripts)} if args.transcripts else {}

    wrong = []
    for r in results:
        if r["score"] >= 1.0:
            continue
        gold = samples[r["id"]]["label"]["tool_calls"]
        sub = subs.get(r["id"], {}).get("tool_calls") or []
        env = ToolEnv(args.split, r["id"], root=root)
        rejected = {i for i, c in enumerate(sub) if env.call(c.get("name"), c.get("arguments") or {}).get("ok") is False}
        state_ok = r["reason"] not in ("sai state (hash khác)", "thiếu dòng")
        labels = label_errors(sub, gold, rejected, kinds, fuzzy, state_ok)
        writes_wrong = any("lệnh ghi" in x for x in labels) or not state_ok
        wrong.append({**r, "labels": labels, "lost": 1 - r["score"], "writes_wrong": writes_wrong, "gold": gold, "sub": sub})

    wrong.sort(key=lambda w: (-w["lost"], not w["writes_wrong"], w["id"]))
    tally = Counter(category(lbl) for w in wrong for lbl in w["labels"])

    lines = [f"# Phân tích lỗi — {TODAY:%d/%m/%Y}", "",
             f"File nộp: `{args.submission}` · tập `{args.ids}` · điểm **{final:.2f}** · sai {len(wrong)}/{len(results)} mẫu", "",
             "## Lỗi hay gặp", ""]
    lines += [f"- {k}: {n}" for k, n in tally.most_common(12)]
    lines += ["", f"## {min(args.top, len(wrong))} mẫu mất nhiều điểm nhất", "",
              "Cột “Nguyên nhân” để cả đội điền: ASR / chọn tool / tham số / thiếu bước / thừa bước.", ""]
    for i, w in enumerate(wrong[: args.top], 1):
        s = samples[w["id"]]
        lines += [f"### {i}. {w['id']} — {w['score']:.2f} điểm ({w['reason']})", "",
                  f"- Câu gốc: “{s.get('audio_text', '')}”"]
        if w["id"] in asr:
            lines.append(f"- ASR nghe: “{asr[w['id']]}”")
        lines += [f"- Lịch sử: {len(s.get('history', []))} lượt · app đã cài: {', '.join(s['context']['installed_apps'])}",
                  f"- Nhãn gợi ý: {'; '.join(w['labels'])}", "- Nguyên nhân: ___", "", "Đáp án:", "```", fmt_calls(w["gold"]),
                  "```", "Đã nộp:", "```", fmt_calls(w["sub"]), "```", ""]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Điểm {final:.2f} · sai {len(wrong)}/{len(results)} mẫu -> {out}")
    for k, n in tally.most_common(6):
        print(f"  {k}: {n}")


if __name__ == "__main__":
    main()
