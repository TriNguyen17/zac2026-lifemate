"""Bộ chấm local cho LifeMate, theo đúng công thức trên trang đề (mục 1.2 của Hồ sơ chiến lược).

Chỉ dùng trên train: đọc nhãn train và replay lời gọi trong ToolEnv. Không import file này vào code suy luận.

Cách BTC chấm (README của zaic_tools): replay tool_calls của file nộp trên state.json ban đầu, so state với đáp án,
rồi tính F1 trên call. Bộ chấm này làm y như vậy:
  - Gold rỗng: 1 điểm khi file nộp cũng rỗng, ngược lại 0.
  - Hash sau khi replay khác hash gold, hoặc M = 0: 0 điểm.
  - Còn lại: F1 = 2PR / (P + R), P = M / (M + U), R = M / |G|.
  - Một call khớp một call gold khi cùng tên, mọi tham số không-fuzzy giống hệt, mọi tham số fuzzy có token-F1 > 0.6
    (chữ thường, Unicode NFC). Mỗi call khớp tối đa một call, không xét thứ tự.
Giả định chưa được BTC xác nhận: token-F1 cắt từ theo khoảng trắng.

    python3 analysis/scorer.py --root ../data/lifemate/train+public_test --submission outputs/x.jsonl [--ids analysis/splits/val_ids.txt]
"""
import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fuzzy_params(catalog) -> dict:
    """{tool_name: {tên tham số fuzzy}} theo x-match trong catalog."""
    out = {}
    for app in catalog["apps"]:
        for tool in app["tools"]:
            props = tool.get("parameters", {}).get("properties", {})
            out[tool["name"]] = {p for p, spec in props.items() if spec.get("x-match") == "fuzzy"}
    return out


def token_f1(a, b) -> float:
    ta = unicodedata.normalize("NFC", str(a)).lower().split()
    tb = unicodedata.normalize("NFC", str(b)).lower().split()
    if not ta and not tb:
        return 1.0
    common = sum((Counter(ta) & Counter(tb)).values())
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def call_matches(sub, gold, fuzzy) -> bool:
    if sub.get("name") != gold.get("name"):
        return False
    sa, ga = sub.get("arguments") or {}, gold.get("arguments") or {}
    fz = fuzzy.get(gold["name"], set())
    for key in set(sa) | set(ga):
        if key in fz:
            if token_f1(sa.get(key, ""), ga.get(key, "")) <= 0.6:
                return False
        elif sa.get(key) != ga.get(key):
            return False
    return True


def max_matching(subs, golds, fuzzy) -> int:
    """Ghép cặp cực đại (augmenting path): mỗi call khớp tối đa một call gold."""
    edges = [[j for j, g in enumerate(golds) if call_matches(s, g, fuzzy)] for s in subs]
    owner = [-1] * len(golds)

    def augment(i, seen):
        for j in edges[i]:
            if j not in seen:
                seen.add(j)
                if owner[j] == -1 or augment(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    return sum(augment(i, set()) for i in range(len(subs)))


def replay_hash(ToolEnv, split, sid, root, calls) -> str:
    env = ToolEnv(split, sid, root=root)
    for c in calls:
        env.call(c.get("name"), c.get("arguments") or {})
    return env.get_state_hash()


def score_sample(sub_calls, sub_hash, gold_calls, gold_hash, fuzzy) -> dict:
    if not gold_calls:
        s = 1.0 if not sub_calls else 0.0
        return {"score": s, "reason": "gold rỗng, nộp rỗng" if s else "gold rỗng nhưng có gọi tool"}
    if sub_hash != gold_hash:
        return {"score": 0.0, "reason": "sai state (hash khác)"}
    m = max_matching(sub_calls, gold_calls, fuzzy)
    if m == 0:
        return {"score": 0.0, "reason": "M = 0"}
    u = len(sub_calls) - m
    p, r = m / (m + u), m / len(gold_calls)
    return {"score": 2 * p * r / (p + r), "M": m, "U": u, "G": len(gold_calls),
            "reason": "đúng hết" if u == 0 and m == len(gold_calls) else "đúng state, lệch call"}


def read_ids(path) -> list[str]:
    return [line.strip() for line in open(path) if line.strip()]


def score_file(root, split, submission, ids=None) -> tuple[float, list[dict], int]:
    """Chấm một file nộp. Trả (điểm cuối 0–100, kết quả từng mẫu, số dòng có state_hash khác hash replay)."""
    root = Path(root).resolve()
    sys.path.insert(0, str(root / split))
    from zaic_tools import ToolEnv

    samples = {r["id"]: r for r in load_jsonl(root / split / f"{split}.jsonl")}
    fuzzy = fuzzy_params(json.load(open(root / split / f"{split}_tools_catalog.json", encoding="utf-8")))
    subs = {r["id"]: r for r in load_jsonl(submission)}
    ids = ids if ids is not None else list(subs)

    results, hash_mismatch = [], 0
    for sid in ids:
        gold_calls = samples[sid]["label"]["tool_calls"]
        sub = subs.get(sid, {"tool_calls": None})
        if sub["tool_calls"] is None:
            results.append({"id": sid, "score": 0.0, "reason": "thiếu dòng"})
            continue
        gold_hash = replay_hash(ToolEnv, split, sid, root, gold_calls)
        sub_hash = replay_hash(ToolEnv, split, sid, root, sub["tool_calls"])  # BTC replay, không tin hash nộp
        if sub.get("state_hash") != sub_hash:
            hash_mismatch += 1
        res = score_sample(sub["tool_calls"], sub_hash, gold_calls, gold_hash, fuzzy)
        results.append({"id": sid, "n_gold": len(gold_calls), "n_sub": len(sub["tool_calls"]), **res})

    final = 100 * sum(r["score"] for r in results) / max(len(results), 1)
    return final, results, hash_mismatch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="thư mục chứa train/")
    ap.add_argument("--split", default="train")
    ap.add_argument("--submission", required=True)
    ap.add_argument("--ids", help="file danh sách id cần chấm (vd. tập validation); mặc định chấm mọi id trong file nộp")
    ap.add_argument("--report", help="ghi kết quả từng mẫu ra file JSONL để phân tích lỗi")
    args = ap.parse_args()

    final, results, hash_mismatch = score_file(args.root, args.split, args.submission,
                                               read_ids(args.ids) if args.ids else None)
    missing = [r["id"] for r in results if r["reason"] == "thiếu dòng"]
    if missing:
        print(f"CẢNH BÁO: file nộp thiếu {len(missing)} mẫu (tính 0 điểm), vd. {missing[:3]}")
    print(f"Điểm: {final:.2f} trên {len(results)} mẫu")
    for reason, n in Counter(r["reason"] for r in results).most_common():
        print(f"  {reason:<28} {n}")
    if hash_mismatch:
        print(f"CẢNH BÁO: {hash_mismatch} dòng có state_hash khác hash khi replay tool_calls (BTC dùng hash replay)")
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
