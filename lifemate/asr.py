"""ASR — phần của Huy (vai A).

Hợp đồng giao cho người khác (mục 6 của Hồ sơ chiến lược): transcribe(paths) -> list[str], cùng thứ tự với paths.
Bản hiện tại là khung: trả chuỗi rỗng cho mọi file để script chạy được từ đầu đến cuối. Huy thay bằng
faster-whisper / PhoWhisper, giải mã greedy với temperature=0 (một giá trị, không dùng dãy fallback — luật 10).
"""


def transcribe(paths: list[str]) -> list[str]:
    return ["" for _ in paths]
