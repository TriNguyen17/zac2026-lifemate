"""Rà giấy phép của mọi thư viện Python trong image Docker (luật 6: thư viện và mô hình giấy phép OSI).

    docker run --rm --network none -v $PWD/scripts/check_licenses.py:/c.py:ro lifemate:sft-v0 python /c.py

Đọc metadata của từng gói (License-Expression, License, classifier "License ::", rồi file LICENSE nếu metadata trống),
xếp vào: OSI, thư viện CUDA của NVIDIA (giấy phép NVIDIA, cần cho GPU) và chưa rõ (phải xem tay). Thoát mã 1 nếu còn gói chưa rõ
hoặc gói không phải OSI mà không phải của NVIDIA.
"""
import importlib.metadata as md
import re
import sys

OSI = re.compile(r"apache|\bmit\b|bsd|\bisc\b|mpl|mozilla|lgpl|gpl|psf|python software|zlib|unlicense|artistic|"
                 r"eclipse|cc0|hpnd|osi approved|historical permission", re.I)
NVIDIA = re.compile(r"nvidia|proprietary", re.I)


def license_text(dist) -> str:
    meta = dist.metadata
    parts = [meta.get("License-Expression") or "", (meta.get("License") or "").strip().split("\n")[0]]
    parts += [c.split("::")[-1].strip() for c in (meta.get_all("Classifier") or []) if c.startswith("License ::")]
    text = " ".join(p for p in parts if p)
    if not OSI.search(text):  # metadata trống: đọc đầu file LICENSE đi kèm gói
        for f in dist.files or []:
            if "LICEN" in str(f).upper() or "COPYING" in str(f).upper():
                try:
                    text += " " + open(dist.locate_file(f), encoding="utf-8", errors="ignore").read(400)
                except OSError:
                    pass
                break
    return text


def main():
    osi, nvidia, unknown = [], [], []
    for dist in sorted(md.distributions(), key=lambda d: d.metadata["Name"].lower()):
        name, text = f"{dist.metadata['Name']} {dist.version}", license_text(dist)
        if dist.metadata["Name"].lower().startswith(("nvidia-", "cuda-")) and (NVIDIA.search(text) or not OSI.search(text)):
            nvidia.append(name)
        elif OSI.search(text) and not NVIDIA.search(text):
            osi.append(name)
        else:
            unknown.append(f"{name}: {' '.join(text.split())[:100]!r}")
    total = len(osi) + len(nvidia) + len(unknown)
    print(f"{total} gói: {len(osi)} giấy phép OSI, {len(nvidia)} thư viện CUDA của NVIDIA, {len(unknown)} chưa rõ")
    print("NVIDIA:", ", ".join(nvidia))
    for line in unknown:
        print("CHƯA RÕ:", line)
    sys.exit(1 if unknown else 0)


if __name__ == "__main__":
    main()
