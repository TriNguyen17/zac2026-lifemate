"""LoRA SFT cho LLM của agent trên Kaggle T4 (training/agent/sft_lora.py), rồi đo bản đã gộp fp16 trên val bằng vLLM.

    uv run python training/agent/kaggle_sft.py --train-args "--max-steps 6 --grad-accum 2 --limit 40" --eval-limit 10 \
        --slug lifemate-agent-sft-smoke                                                 # chạy thử
    uv run python training/agent/kaggle_sft.py --train-args "--epochs 2" --save-merged   # chạy đủ (v0)
    uv run python training/agent/kaggle_sft.py --asr-dataset mattmoon31/zac2026-asr-oof-transcripts \
        --build-args "--asr-frac 0.5 --mask-frac 0.3" --local-sft outputs/sft/v1/train.jsonl \
        --train-args "--epochs 2" --save-merged --slug lifemate-agent-sft-v1                    # v1
    uv run python training/agent/kaggle_sft.py --fetch                                   # chỉ tải lại kết quả

Cùng cách làm với scripts/kaggle_t4.py và training/asr/kaggle_asr.py: đóng gói code của commit HEAD (git archive) vào chính
file script của một kernel Kaggle private, không cần token GitHub. Trên Kaggle:
1. cài nhóm agent (Unsloth) theo uv.lock vào .venv, nhóm infer (vLLM, giống Docker) vào một venv riêng (hai nhóm xung đột);
2. dựng dữ liệu SFT ngay trên Kaggle từ dữ liệu train của Kaggle Dataset đội bằng build_sft.py, nên không phải tải dữ liệu
   đã dựng lên đâu; sha256 của file dựng được so với bản dựng trên máy (--local-sft) để biết hai nơi ra cùng dữ liệu;
3. sft_lora.py: QLoRA, lưu adapter, gộp vào Qwen fp16 gốc trên CPU (dừng train sớm theo --max-train-hours);
4. đo bản đã gộp bằng analysis/eval_agent_gold.py (vLLM fp16, transcript đúng) trên val rồi chấm bằng analysis/scorer.py.
Kết quả về outputs/kaggle/<slug>/ (chỉ log và số đo, không tải trọng số): run_info.json, build_sft.log, train.log,
eval_ft.log, ft/summary.json, ft/train_log.jsonl, val_ft.jsonl, val_ft.report.jsonl. --save-merged giữ bản gộp (~8 GB) trong
output của kernel, để tạo Kaggle Dataset từ tab Output trên web (phonlm/zac2026-agent-qwen3-4b-sft-v0).

Luật 8: kernel luôn private. Luật 4: build_sft.py chỉ đọc split train, chỉ lấy train_ids và dừng nếu có id của val;
val chỉ để đo. Luật 1: code suy luận (agent.py) không đổi; eval_agent_gold.py chỉ chạy trên train/val.
"""
import argparse
import base64
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CODE_PATHS = ["pyproject.toml", "uv.lock", "lifemate", "scripts", "training/agent", "analysis"]

REMOTE = r'''# Sinh tự động bởi training/agent/kaggle_sft.py; sửa ở đó, không sửa ở đây.
import base64, glob, hashlib, io, json, os, re, shutil, subprocess, sys, tarfile, time

CFG = __CFG__
CODE = "__CODE__"
SRC, OUT, FT, SFT = "/tmp/lifemate", "/kaggle/working", "/tmp/ft", "/tmp/sft/train.jsonl"
PY, INFER = "/tmp/lifemate/.venv/bin/python", "/tmp/venv-infer"
# Một GPU như máy chấm; Python 3.11 như Docker; cache, dữ liệu SFT và mô hình nằm ngoài /kaggle/working để không lẫn vào output
# Unsloth thấy biến COLAB_* (kernel Kaggle có ~10 biến) hoặc nhận ra Kaggle thì nạp tokenizer từ thư mục cache riêng
# (huggingface_tokenizers_cache) thay cho HF_HOME, nên offline thì lỗi (kernel f7026ac, ead9596): bỏ cả hai để nạp như trên máy
ENV = dict({k: v for k, v in os.environ.items() if not k.startswith("COLAB_")}, PYTHONIOENCODING="utf-8", HF_HOME="/tmp/hf",
           UV_PYTHON="3.11", UV_PYTHON_DOWNLOADS="automatic", UV_CACHE_DIR="/tmp/uv-cache", CUDA_VISIBLE_DEVICES="0",
           PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", UNSLOTH_IS_KAGGLE="0")
OFFLINE = dict(ENV, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
info = dict(CFG)


def run(cmd, log=None, env=ENV, **kw):
    print("$", " ".join(cmd), flush=True)
    t = time.monotonic()
    if log:
        with open(log, "w") as f:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, **kw)
        print(open(log, encoding="utf-8", errors="replace").read()[-4000:], flush=True)
    else:
        p = subprocess.run(cmd, env=env, **kw)
    if p.returncode:
        raise RuntimeError(f"lỗi {p.returncode}: {' '.join(cmd)}")
    return round(time.monotonic() - t, 1)


def score(sub, ids, name):
    p = subprocess.run([f"{INFER}/bin/python", "analysis/scorer.py", "--root", os.path.dirname(data), "--submission", sub,
                        "--ids", ids, *(["--report", f"{OUT}/val_ft.report.jsonl"] if name == "val" else [])],
                       capture_output=True, text=True, env=OFFLINE, cwd=SRC)
    open(f"{OUT}/score_{name}.log", "w", encoding="utf-8").write(p.stdout + p.stderr)
    m = re.search(r"Điểm: ([\d.]+) trên (\d+) mẫu", p.stdout)
    info[f"score_{name}"] = float(m.group(1)) if m else p.stderr[-300:]


try:
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                       capture_output=True, text=True)
    info["gpu"] = q.stdout.strip()
    print(info, flush=True)

    tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE))).extractall(SRC)
    run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    info["install_s"] = run(["uv", "sync", "--frozen", "--extra", "agent"], cwd=SRC)
    if CFG["eval"]:  # cài trước khi train: hỏng thì dừng ngay, không phí nhiều giờ GPU
        info["install_infer_s"] = run(["uv", "sync", "--frozen", "--extra", "infer"], cwd=SRC,
                                      env=dict(ENV, UV_PROJECT_ENVIRONMENT=INFER))
    info["versions"] = subprocess.run([PY, "-c", "import torch, transformers, peft, trl, unsloth; print(torch.__version__, "
                                       "torch.version.cuda, transformers.__version__, peft.__version__, trl.__version__, "
                                       "unsloth.__version__)"], capture_output=True, text=True, env=ENV).stdout.strip()[-300:]
    info["download_s"] = run([PY, "-c", "from huggingface_hub import snapshot_download; snapshot_download("
                              "'Qwen/Qwen3-4B-Instruct-2507', allow_patterns=['*.json', '*.txt', '*.safetensors'])"])

    data = os.path.dirname(glob.glob("/kaggle/input/**/train/train_tools_catalog.json", recursive=True)[0])
    info["data"] = data
    build_args = list(CFG["build_args"])
    if CFG["asr_dataset"]:  # transcript chia đôi của train_ids (Kaggle Dataset gắn làm input)
        build_args += ["--asr", glob.glob("/kaggle/input/**/asr_oof_train.jsonl", recursive=True)[0]]
    info["build_s"] = run([PY, "training/agent/build_sft.py", "--data", data, "--out", SFT, *build_args],
                          log=f"{OUT}/build_sft.log", env=OFFLINE, cwd=SRC)
    info["sft_sha256"] = hashlib.sha256(open(SFT, "rb").read()).hexdigest()
    info["sft_same_as_local"] = info["sft_sha256"] == CFG["local_sft_sha256"] if CFG["local_sft_sha256"] else None
    info["sft_meta"] = json.load(open(SFT.replace(".jsonl", ".meta.json"), encoding="utf-8"))

    train_args = [*CFG["train_args"], "--max-train-hours", str(CFG["max_train_hours"])]
    info["train_merge_s"] = run([PY, "training/agent/sft_lora.py", "--data", SFT, "--out", FT, *train_args],
                                log=f"{OUT}/train.log", env=OFFLINE, cwd=SRC)
    merged = f"{FT}/merged"
    if CFG["save_merged"]:  # tạo Kaggle Dataset từ output này trên web; --fetch không tải về. Chuyển, không chép: đỡ 8 GB đĩa
        merged = shutil.move(merged, f"{OUT}/merged")

    if CFG["eval"]:
        ids = "analysis/splits/val_ids.txt"
        if CFG["eval_limit"]:
            ids = "/tmp/val_subset.txt"
            open(ids, "w").writelines(open(f"{SRC}/analysis/splits/val_ids.txt").readlines()[: CFG["eval_limit"]])
        info["eval_s"] = run([f"{INFER}/bin/python", "analysis/eval_agent_gold.py", "--data", data, "--ids", ids,
                              "--out", f"{OUT}/val_ft.jsonl", *CFG["eval_args"]], log=f"{OUT}/eval_ft.log",
                             env=dict(OFFLINE, LIFEMATE_LLM=merged), cwd=SRC)
        summary = [l for l in open(f"{OUT}/eval_ft.log", encoding="utf-8") if " dòng -> " in l]
        info["eval_summary"] = summary[-1].strip() if summary else None
        score(f"{OUT}/val_ft.jsonl", ids, "val")
        if not CFG["eval_limit"]:
            score(f"{OUT}/val_ft.jsonl", "analysis/splits/val_seen_ids.txt", "seen")
            score(f"{OUT}/val_ft.jsonl", "analysis/splits/val_unseen_ids.txt", "unseen")
except Exception as e:
    info["error"] = repr(e)
    raise
finally:
    # Lỗi ở bước gộp hay đo vẫn giữ được adapter và log train trong output
    os.makedirs(f"{OUT}/ft", exist_ok=True)
    for name in ["summary.json", "train_log.jsonl"]:
        if os.path.exists(f"{FT}/{name}"):
            shutil.copy(f"{FT}/{name}", f"{OUT}/ft/{name}")
    if os.path.isdir(f"{FT}/adapter"):
        shutil.copytree(f"{FT}/adapter", f"{OUT}/ft/adapter", dirs_exist_ok=True)
    info["disk_free_gb"] = {d: round(shutil.disk_usage(d).free / 1e9, 1) for d in ("/tmp", OUT)}
    json.dump(info, open(f"{OUT}/run_info.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(info, ensure_ascii=False, indent=1))
'''


def sh(*cmd: str, **kw) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def kaggle(*args: str) -> str:
    exe = shutil.which("kaggle") or str(Path(sys.executable).with_name("kaggle"))
    return sh(exe, *args)


def build(args, user: str, kernel_dir: Path) -> str:
    dirty = sh("git", "status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS, cwd=REPO).strip()
    if dirty and not args.allow_dirty:
        raise SystemExit(f"Code chưa commit (Kaggle chạy đúng commit HEAD):\n{dirty}\nCommit trước, hoặc thêm --allow-dirty.")
    commit = sh("git", "rev-parse", "--short", "HEAD", cwd=REPO).strip()
    tar = subprocess.run(["git", "archive", "--format=tar.gz", "HEAD", "--", *CODE_PATHS], cwd=REPO, check=True, capture_output=True).stdout
    local = REPO / args.local_sft
    cfg = {"commit": commit, "build_args": args.build_args.split(), "asr_dataset": args.asr_dataset,
           "train_args": args.train_args.split(), "max_train_hours": args.max_train_hours,
           "eval": not args.no_eval, "eval_limit": args.eval_limit, "eval_args": args.eval_args.split(),
           "save_merged": args.save_merged,
           "local_sft_sha256": hashlib.sha256(local.read_bytes()).hexdigest() if local.is_file() else ""}
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / "run.py").write_text(REMOTE.replace("__CFG__", repr(cfg)).replace("__CODE__", base64.b64encode(tar).decode()),
                                       encoding="utf-8")
    meta = {"id": f"{user}/{args.slug}", "title": args.slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": [args.dataset, *([args.asr_dataset] if args.asr_dataset else [])],
            "competition_sources": [],
            "kernel_sources": [], "model_sources": []}
    assert meta["is_private"]  # luật 8
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return commit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-args", default="", help="tham số cho build_sft.py, vd. \"--asr-frac 0.5 --mask-frac 0.3\"")
    ap.add_argument("--asr-dataset", default="",
                    help="Kaggle Dataset có asr_oof_train.jsonl (vd. mattmoon31/zac2026-asr-oof-transcripts): gắn làm input "
                         "và truyền --asr cho build_sft.py")
    ap.add_argument("--train-args", default="", help="tham số cho sft_lora.py, vd. \"--epochs 2 --rank 16\"")
    ap.add_argument("--max-train-hours", type=float, default=9,
                    help="dừng train sớm sau N giờ, chừa thời gian gộp và đo trong giới hạn 12 giờ của Kaggle")
    ap.add_argument("--eval-limit", type=int, default=0, help="chỉ đo N mẫu đầu của val (chạy thử); 0 = cả 300")
    ap.add_argument("--eval-args", default="", help="tham số thêm cho eval_agent_gold.py, vd. \"--time-limit 75\"")
    ap.add_argument("--no-eval", action="store_true", help="chỉ train và gộp, không cài vLLM và không đo")
    ap.add_argument("--save-merged", action="store_true",
                    help="giữ bản đã gộp (fp16, ~8 GB) trong output Kaggle để tạo Dataset trên web; --fetch không tải về")
    ap.add_argument("--local-sft", default="outputs/sft/v0/train.jsonl", help="bản dựng trên máy, để so sha256 với bản trên Kaggle")
    ap.add_argument("--slug", default="lifemate-agent-sft")
    ap.add_argument("--dataset", default="mattmoon31/zac2026-lifemate-data")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--fetch", action="store_true", help="không đẩy kernel mới, chỉ chờ và tải kết quả")
    ap.add_argument("--max-wait", type=float, default=12, help="giờ chờ tối đa")
    args = ap.parse_args()

    user = re.search(r"username: (\S+)", kaggle("config", "view")).group(1)
    ref, out = f"{user}/{args.slug}", REPO / "outputs" / "kaggle" / args.slug
    if not args.fetch:
        commit = build(args, user, out / "kernel")
        print(f"Đẩy kernel private {ref} (commit {commit}, train {args.train_args or 'mặc định'})")
        print(kaggle("kernels", "push", "-p", str(out / "kernel")).strip())
        time.sleep(30)

    start = time.monotonic()
    while True:
        try:
            status = kaggle("kernels", "status", ref).strip()
        except subprocess.CalledProcessError as e:  # mạng chập chờn: thử lại ở vòng sau
            print(f"Không đọc được trạng thái kernel: {e.stderr.strip()[-200:]}", file=sys.stderr)
            status = ""
        if re.search(r"complete|error|cancel", status, re.I) or time.monotonic() - start > args.max_wait * 3600:
            break
        time.sleep(60)
    print(status)
    # Không tải trọng số (adapter, bản gộp) về máy: chỉ log, số đo và file nộp trên val
    kaggle("kernels", "output", ref, "-p", str(out), "--force", "--file-pattern", r".*\.(json|jsonl|log)$")
    info = out / "run_info.json"
    print(info.read_text(encoding="utf-8") if info.exists() else f"Không có run_info.json; xem log trong {out}")
    print(f"Kết quả: {out}")


if __name__ == "__main__":
    main()
