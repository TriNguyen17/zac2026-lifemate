"""Test bộ chấm bằng các ví dụ tính tay trong doc "LifeMate dễ hiểu". Chạy: python3 analysis/test_scorer.py (hoặc pytest)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scorer import call_matches, max_matching, score_sample, token_f1  # noqa: E402

FUZZY = {"sms.send": {"content"}}


def test_token_f1_examples():
    gold = "Con về muộn 30 phút nhé mẹ"
    assert round(token_f1("con về trễ 30 phút nha mẹ", gold), 2) == 0.71
    assert round(token_f1("Con sắp về", gold), 2) == 0.40
    assert token_f1(gold, gold) == 1.0


def test_fuzzy_threshold():
    gold = {"name": "sms.send", "arguments": {"contact_id": "c_08", "content": "Con về muộn 30 phút nhé mẹ"}}
    assert call_matches({"name": "sms.send", "arguments": {"contact_id": "c_08", "content": "con về trễ 30 phút nha mẹ"}}, gold, FUZZY)
    assert not call_matches({"name": "sms.send", "arguments": {"contact_id": "c_08", "content": "Con sắp về"}}, gold, FUZZY)
    assert not call_matches({"name": "sms.send", "arguments": {"contact_id": "c_09", "content": "Con về muộn 30 phút nhé mẹ"}}, gold, FUZZY)


def test_f1_table_from_doc():
    g = [{"name": "smart_home.get_status", "arguments": {}},
         {"name": "smart_home.climate_set", "arguments": {"device_id": "ac", "temperature": 26}},
         {"name": "ride.book", "arguments": {"to": "nhà"}}]
    assert score_sample(g, "h", g, "h", {})["score"] == 1.0
    extra_read = [g[0]] + g
    assert round(score_sample(extra_read, "h", g, "h", {})["score"], 2) == 0.86   # 6/7
    assert round(score_sample(g[1:], "h", g, "h", {})["score"], 2) == 0.80        # bỏ get_status: 4/5
    assert score_sample(g, "khác", g, "h", {})["score"] == 0.0                    # sai state


def test_empty_gold_and_matching():
    assert score_sample([], "h", [], "h", {})["score"] == 1.0
    assert score_sample([{"name": "smart_home.get_status", "arguments": {}}], "h", [], "h", {})["score"] == 0.0
    a = {"name": "loyalty.redeem", "arguments": {"reward_id": "rw_1"}}
    assert max_matching([a, a], [a, a], {}) == 2   # lệnh ghi lặp y hệt vẫn ghép đủ 2 cặp


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
