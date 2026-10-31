"""Sinh câu cho audio TTS tổng hợp (giảm lỗi tên riêng và số của ASR), chỉ từ câu gốc của mẫu train_ids.

    uv run python training/asr/synth_text.py --root ../data/lifemate/train+public_test --n 4000 --out outputs/synth/texts.jsonl

Lấy audio_text của lượt cuối và các lượt user trong lịch sử của mẫu trong analysis/splits/train_ids.txt (dừng nếu có id
của val), giữ câu có tên người / địa điểm (từ viết hoa giữa câu đứng sau từ gợi ý như "cho", "nhắn", "anh", "ở", "đến")
hoặc chữ số làm khuôn, rồi thay bằng tên / địa điểm / số ngẫu nhiên cùng loại. Không dùng mẫu validation hay test (luật 4).
Mỗi dòng ra: {"id", "text" (nhãn, kiểu viết như câu gốc), "tts_text" (số đọc thành chữ cho TTS), "region", "template"}.
Câu chia theo miền (REGIONS); bước TTS (training/asr/kaggle_asr.py --tts-texts) chọn giọng có sẵn của VieNeu-TTS-v3-Turbo
(Apache-2.0) thuộc miền đó.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "analysis"))
from eval_asr import number_words  # noqa: E402  đọc số thành chữ, cùng luật với chuẩn hóa (b)

# Tỉ lệ miền theo số giọng có sẵn của VieNeu (Bắc 15, Nam 8, Trung 2): đủ 3 miền mà không giọng nào chiếm quá ~10% audio
# tổng hợp (chia đều 3 miền thì mỗi giọng Trung chiếm ~17%, dễ làm mô hình quen một giọng). Bước TTS chọn giọng theo miền,
# chia đều nam / nữ trong miền.
REGIONS = {"Bắc": 0.45, "Nam": 0.35, "Trung": 0.20}
HO = ["Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan", "Vũ", "Võ", "Đặng", "Bùi", "Đỗ", "Hồ", "Ngô", "Dương",
      "Lý", "Đinh", "Trương", "Lâm", "Mai", "Đoàn", "Cao", "Tạ", "Hà", "Châu", "Lương", "Tô", "Triệu", "Kiều", "Quách"]
DEM = ["Văn", "Thị", "Minh", "Ngọc", "Thanh", "Đức", "Hữu", "Quốc", "Gia", "Bảo", "Thu", "Hoàng", "Xuân", "Kim",
       "Anh", "Phương", "Hồng", "Công", "Đình", "Trọng", "Khánh", "Diệu", "Mỹ", "Tuấn", "Thảo"]
TEN = ["An", "Anh", "Bảo", "Bình", "Châu", "Chi", "Cường", "Dũng", "Duy", "Dương", "Đạt", "Đông", "Giang", "Hà", "Hải",
       "Hạnh", "Hiếu", "Hoa", "Hòa", "Hùng", "Huy", "Huyền", "Hương", "Khang", "Khoa", "Khánh", "Kiên", "Lan", "Linh",
       "Loan", "Long", "Lộc", "Mai", "Minh", "My", "Nam", "Nga", "Ngân", "Nghĩa", "Ngọc", "Nhung", "Như", "Oanh", "Phát",
       "Phong", "Phúc", "Phương", "Quân", "Quang", "Quyên", "Sơn", "Tâm", "Thắng", "Thanh", "Thảo", "Thịnh", "Thủy",
       "Tiến", "Toàn", "Trang", "Trí", "Trinh", "Trung", "Tú", "Tuấn", "Tùng", "Uyên", "Vân", "Việt", "Vinh", "Vy",
       "Xuân", "Yến", "Hậu", "Lực", "Tín", "Nhân", "Khôi", "Sang", "Tài", "Thư", "Diễm", "Hằng", "Kha", "Luân"]
NOI = ["Hà Nội", "Hải Phòng", "Đà Nẵng", "Huế", "Nha Trang", "Đà Lạt", "Cần Thơ", "Vũng Tàu", "Quy Nhơn", "Hội An",
       "Biên Hòa", "Thủ Đức", "Gò Vấp", "Bình Thạnh", "Tân Bình", "Phú Nhuận", "Cầu Giấy", "Hoàn Kiếm", "Đống Đa",
       "Hai Bà Trưng", "Long Biên", "Thanh Xuân", "Hải Châu", "Sơn Trà", "Ninh Kiều", "Vinh", "Hạ Long", "Buôn Ma Thuột",
       "Pleiku", "Phan Thiết", "Long Xuyên", "Mỹ Tho", "Rạch Giá", "Bến Tre", "Thái Nguyên", "Nam Định", "Bắc Ninh"]
# Từ đứng ngay trước tên người / địa điểm (đếm trên câu gốc của train_ids)
PERSON_CUE = {"cho", "nhắn", "anh", "chị", "sếp", "cô", "chú", "bác", "em", "mẹ", "bố", "ba", "má", "ông", "bà", "thằng",
              "con", "bạn", "gọi", "gửi", "cháu", "dì", "cậu", "mợ", "thím", "chồng", "vợ", "của"}  # "với", "và" hay nối hai thiết bị
PLACE_CUE = {"ở", "đi", "đến", "tới", "về", "từ", "ra", "vào", "tại", "sang"}
# Tên app / thương hiệu viết hoa đứng sau từ gợi ý ("nhắn Zalo"): giữ nguyên, không thay bằng tên người
BRANDS = {"Zalo", "Messenger", "Viber", "Facebook", "Telegram", "Gmail", "Email", "Grab", "Be", "Gojek", "Xanh", "Shopee",
          "Lazada", "Tiki", "Spotify", "YouTube", "Youtube", "Netflix", "Google", "Apple", "Samsung", "Momo", "MoMo",
          "ZaloPay", "VNPay", "Vietcombank", "Techcombank", "Agribank", "Vietinbank", "BIDV", "Coop", "Winmart"}


def is_name_word(word: str) -> bool:
    """Từ viết hoa chữ đầu, chỉ gồm chữ cái, không phải từ viết tắt in hoa (SMS, VTV)."""
    return word[:1].isupper() and word.isalpha() and not (len(word) > 1 and word.isupper())


def read_ids(path) -> list[str]:
    return [line.strip() for line in open(path) if line.strip()]


def spans(tokens: list[str]) -> list[tuple[int, int, str]]:
    """(đầu, cuối, loại) của cụm từ viết hoa giữa câu đứng sau từ gợi ý tên người hoặc địa điểm."""
    out, i = [], 1
    while i < len(tokens):
        core = tokens[i].strip(",.?!:;\"'()…")
        prev = tokens[i - 1]
        # sau dấu câu thường là đầu vế mới ("..., Thôi khỏi"), không phải tên
        if core and is_name_word(core) and not prev.endswith((",", ".", "?", "!", ":", ";")):
            j = i + 1
            while j < len(tokens) and j - i < 4 and not tokens[j - 1].endswith((",", ".", "?", "!", ":", ";")):
                c = tokens[j].strip(",.?!:;\"'()…")
                if not (c and is_name_word(c)):
                    break
                j += 1
            cue = prev.lower().strip(",.:;")
            kind = "person" if cue in PERSON_CUE else "place" if cue in PLACE_CUE else None
            if kind and core not in BRANDS:
                out.append((i, j, kind))
            i = j
        else:
            i += 1
    return out


def fake_person(n_words: int, rng: random.Random) -> str:
    if n_words == 1:
        return rng.choice(TEN)
    if n_words == 2:
        return rng.choice([f"{rng.choice(DEM)} {rng.choice(TEN)}", f"{rng.choice(HO)} {rng.choice(TEN)}"])
    return " ".join([rng.choice(HO)] + [rng.choice(DEM) for _ in range(n_words - 2)] + [rng.choice(TEN)])


def fake_number(digits: str, after: str, rng: random.Random) -> str:
    """Số ngẫu nhiên cùng loại: giờ 1–12, phút bội 5, độ 16–32, phần trăm bội 10, còn lại cùng số chữ số."""
    if len(digits) > 1 and digits[0] == "0" or len(digits) >= 8:  # số điện thoại, mã: giữ độ dài, đầu 0
        return "0" + "".join(rng.choice("0123456789") for _ in range(len(digits) - 1))
    if after in ("giờ", "h", "rưỡi", "kém"):
        return str(rng.randint(1, 12))
    if after == "phút":
        return str(rng.choice(range(5, 60, 5)))
    if after == "độ":
        return str(rng.randint(16, 32))
    if after == "phần":
        return str(rng.choice(range(10, 100, 10)))
    lo = 10 ** (len(digits) - 1) if len(digits) > 1 else 1
    return str(rng.randint(lo, 10 ** len(digits) - 1))


def fill(text: str, rng: random.Random) -> str | None:
    tokens = text.split()
    sp = spans(tokens)
    has_digit = bool(re.search(r"\d", text))
    if not sp and not has_digit:
        return None
    for a, b, kind in reversed(sp):
        last = tokens[b - 1]
        tail = last[len(last.rstrip(",.?!:;\"'()…")):]
        new = fake_person(b - a, rng) if kind == "person" else rng.choice(NOI)
        tokens[a:b] = (new + tail).split()
    out = " ".join(tokens)

    def repl(m):
        after = out[m.end():].lstrip().split(" ", 1)[0].strip(",.?!:;").lower() if out[m.end():].strip() else ""
        return fake_number(m.group(), after, rng)

    return re.sub(r"\d+", repl, out)


def spell(text: str) -> str:
    """Câu cho TTS: chữ số đọc thành chữ ("8 giờ" -> "tám giờ"), giữ dấu câu."""
    text = re.sub(r"(\d{1,2}):(\d{2})", r"\1 giờ \2", text)
    text = re.sub(r"(\d)\s*%", r"\1 phần trăm", text)
    return re.sub(r"\d+", lambda m: number_words(m.group()), text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ids", default=str(REPO / "analysis/splits/train_ids.txt"))
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--out", default="outputs/synth/texts.jsonl")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    ids = read_ids(args.ids)
    if set(ids) & set(read_ids(REPO / "analysis/splits/val_ids.txt")):
        raise SystemExit("Luật 4 / tách val: --ids có id của validation, dừng.")
    wanted = set(ids)
    templates = []
    for line in open(Path(args.root) / "train" / "train.jsonl", encoding="utf-8"):
        item = json.loads(line)
        if item["id"] not in wanted:
            continue
        turns = [t["audio_text"] for t in item.get("history", []) if t.get("role") == "user" and t.get("audio")]
        for text in turns + [item["audio_text"]]:
            if spans(text.split()) or re.search(r"\d", text):
                templates.append((item["id"], text))

    out, seen, tries = [], set(), 0
    while len(out) < args.n and tries < args.n * 20:
        tries += 1
        tid, template = rng.choice(templates)
        text = fill(template, rng)
        if not text or text in seen or text == template:
            continue
        seen.add(text)
        out.append({"id": f"syn_{len(out):05d}", "text": text, "tts_text": spell(text), "region": rng.choices(list(REGIONS), weights=list(REGIONS.values()))[0],
                    "template": tid})
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(templates)} câu khuôn từ {len(ids)} mẫu train_ids -> {len(out)} câu -> {path}")


if __name__ == "__main__":
    main()
