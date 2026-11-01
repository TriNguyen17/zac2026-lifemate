"""Chạy scripts/predict.py trên Kaggle T4 (GPU đội dùng để đo thời gian, chậm hơn máy chấm) rồi tải kết quả về máy.

    uv run python scripts/kaggle_t4.py --split public_test                                  # file nộp public (mốc G1)
    uv run python scripts/kaggle_t4.py --split train --ids analysis/splits/val_ids.txt      # đo trên 300 mẫu val
    uv run python scripts/kaggle_t4.py --split public_test --fetch                          # chỉ tải lại kết quả lần chạy trước
    uv run python scripts/kaggle_t4.py --split train --smoke-only --slug lifemate-t4-vllm   # chỉ đo vLLM + ASR (bộ nhớ, tốc độ)
    uv run python scripts/kaggle_t4.py --split train --ids analysis/splits/val_ids.txt --env LIFEMATE_ASR_BATCH=4   # thêm biến môi trường
    uv run python scripts/kaggle_t4.py --split public_test --asr-dataset mattmoon31/zac2026-asr-phowhisper-medium-lora \
        --env LIFEMATE_ASR_BATCH=4 --no-smoke                                              # ASR medium + LoRA của Huy
    uv run python scripts/kaggle_t4.py --split train --ids analysis/splits/val_ids.txt --script analysis/eval_agent_gold.py \
        --slug lifemate-t4-gold --no-smoke                                                  # agent trên transcript đúng

Cách làm: đóng gói code của commit HEAD (git archive) vào chính file script của một kernel Kaggle private, chạy trên
GPU T4 với Kaggle Dataset private của đội. Trên Kaggle, script cài đúng thư viện nhóm infer theo uv.lock (giống Docker),
tải trọng số mô hình, chạy predict.py với HF_HUB_OFFLINE=1, kiểm tra file nộp bằng `python -m zaic_tools --validate`,
rồi (nếu không có --no-smoke) nạp thử vLLM + ASR cùng lúc để đo bộ nhớ và tốc độ LLM trên T4.
Kết quả về outputs/kaggle/<slug>/: submission.jsonl, predict.log, validate.log, vllm_smoke.json, run_info.json.

Luật 8: kernel luôn private. Luật 1: script trên Kaggle không đọc gì trong <split>_environment/ ngoài việc predict.py tạo ToolEnv.
"""
import argparse
import base64
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CODE_PATHS = ["pyproject.toml", "uv.lock", "lifemate", "scripts", "analysis"]  # analysis/ cho các script đo trên val; không đưa docs/

REMOTE = r'''# Sinh tự động bởi scripts/kaggle_t4.py; sửa ở đó, không sửa ở đây.
import base64, glob, io, json, os, subprocess, sys, tarfile, time

CFG = __CFG__
CODE = "__CODE__"
SRC, OUT, PY = "/tmp/lifemate", "/kaggle/working", "/tmp/lifemate/.venv/bin/python"
MODELS = {"vinai/PhoWhisper-medium": ["*.json", "*.txt", "pytorch_model.bin"],
          "Qwen/Qwen3-4B-Instruct-2507": ["*.json", "*.txt", "*.safetensors"]}
# Một GPU như máy chấm; Python 3.11 như Docker; cache nằm ngoài /kaggle/working để không lẫn vào output
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", HF_HOME="/tmp/hf", UV_PYTHON="3.11", UV_PYTHON_DOWNLOADS="automatic", UV_CACHE_DIR="/tmp/uv-cache",
           CUDA_VISIBLE_DEVICES="0", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
ENV.update(CFG["env"])  # --env, vd. LIFEMATE_ASR_BATCH=4
OFFLINE = dict(ENV, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
info = dict(CFG)

SMOKE = r"""
import glob, json, os, sys, time
import torch
sys.path.insert(0, ".")


def main():
    from lifemate.asr import transcribe
    from vllm import LLM, SamplingParams

    data, gmu, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    gb = lambda: round((torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 1e9, 2)
    res = {"gpu_memory_utilization": gmu, "gpu_total_gb": round(torch.cuda.mem_get_info()[1] / 1e9, 2)}
    t = time.monotonic()
    transcribe([sorted(glob.glob(f"{data}/audio/*/*.wav"))[0]])
    res["asr_load_s"], res["used_after_asr_gb"] = round(time.monotonic() - t, 1), gb()
    t = time.monotonic()
    llm = LLM(model=os.environ.get("LIFEMATE_LLM", "Qwen/Qwen3-4B-Instruct-2507"), dtype="half", max_model_len=16384, gpu_memory_utilization=gmu,
              enable_prefix_caching=True, seed=2026)
    res["llm_load_s"], res["used_after_llm_gb"] = round(time.monotonic() - t, 1), gb()
    tok = llm.get_tokenizer()
    catalog = open(glob.glob(f"{data}/*_tools_catalog.json")[0], encoding="utf-8").read()
    ctx = tok.decode(tok(catalog)["input_ids"][:10000])  # khoảng 10k token, cỡ một prompt có schema tool
    msgs = lambda head, q: ([{"role": "system", "content": head + ctx}] if head else []) + [{"role": "user", "content": q}]
    decode = SamplingParams(temperature=0, max_tokens=128, ignore_eos=True)
    prefill = SamplingParams(temperature=0, max_tokens=1)

    def timed(name, m, sp):
        t = time.monotonic()
        o = llm.chat(m, sp, use_tqdm=False)[0]
        res[name] = {"s": round(time.monotonic() - t, 2), "prompt_tokens": len(o.prompt_token_ids),
                     "out_tokens": len(o.outputs[0].token_ids)}
        return o.outputs[0].text

    # Lượt đầu của mỗi kiểu (decode, prefill dài, prefill có prefix cache) phải biên dịch kernel Triton;
    # agent.warmup() cũng nên chạy đủ các kiểu này để thời gian biên dịch không rơi vào mẫu đầu tiên
    t = time.monotonic()
    for m, sp in [(msgs("", "Xin chào"), decode), (msgs("A: ", "Bật đèn"), prefill), (msgs("A: ", "Tắt đèn"), prefill),
                  (msgs("A: ", "Mở cửa"), decode)]:
        llm.chat(m, sp, use_tqdm=False)
    res["warmup_s"] = round(time.monotonic() - t, 1)
    a = timed("decode_128_short", msgs("", "Bật đèn phòng khách giúp tôi."), decode)
    b = timed("decode_128_short_again", msgs("", "Bật đèn phòng khách giúp tôi."), decode)
    timed("prefill_10k_cold", msgs("B: ", "Bật đèn phòng khách giúp tôi."), prefill)  # "B: " khác "A: " nên không trúng cache
    timed("prefill_10k_prefix_cached", msgs("B: ", "Tắt quạt phòng ngủ."), prefill)
    timed("decode_128_at_10k", msgs("B: ", "Đặt xe về nhà."), decode)
    res["greedy_same_output"] = a == b
    res["peak_used_gb"] = gb()
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
"""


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


try:
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                       capture_output=True, text=True)
    info["gpu"] = q.stdout.strip()
    m = __import__("re").search(r"CUDA Version: ([\d.]+)", subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    info["driver_cuda"] = m.group(1) if m else None
    print(info, flush=True)

    tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE))).extractall(SRC)
    run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    info["install_s"] = run(["uv", "sync", "--frozen", "--extra", "infer"], cwd=SRC)
    info["versions"] = subprocess.run([PY, "-c", "import torch, vllm, transformers; print(torch.__version__, torch.version.cuda, "
                                       "vllm.__version__, transformers.__version__)"], capture_output=True, text=True, env=ENV).stdout.strip()
    pats = json.dumps({m: p for m, p in MODELS.items() if not (CFG["llm_dataset"] and m.startswith("Qwen/"))})
    info["download_s"] = run([PY, "-c", "import json; from huggingface_hub import snapshot_download; "
                              f"[snapshot_download(m, allow_patterns=p) for m, p in json.loads({pats!r}).items()]"])

    cats = glob.glob(f"/kaggle/input/**/{CFG['split']}/{CFG['split']}_tools_catalog.json", recursive=True)
    data = os.path.dirname(cats[0])
    info["data"] = data
    # Mô hình đã fine-tune từ Kaggle Dataset private của đội (repo HF private cần token): thư mục có config.json
    for key, var in (("asr_dataset", "LIFEMATE_ASR_MODEL"), ("llm_dataset", "LIFEMATE_LLM")):
        if CFG[key]:
            found = sorted(glob.glob(f"/kaggle/input/**/{CFG[key]}/**/config.json", recursive=True), key=len)
            for e in (ENV, OFFLINE):
                e[var] = os.path.dirname(found[0])
            info[var] = os.path.dirname(found[0])
    ids = ["--ids", CFG["ids"]] if CFG["ids"] else []
    if not CFG["smoke_only"]:
        info["predict_s"] = run([PY, CFG["script"], "--data", data, "--out", f"{OUT}/submission.jsonl", *ids, *CFG["predict_args"]],
                                log=f"{OUT}/predict.log", env=OFFLINE, cwd=SRC)
        summary = [l for l in open(f"{OUT}/predict.log", encoding="utf-8") if " dòng -> " in l]
        info["predict_summary"] = summary[-1].strip() if summary else None
        try:
            run([PY, "-m", "zaic_tools", "--split", CFG["split"], "--root", "..", "--validate", f"{OUT}/submission.jsonl"],
                log=f"{OUT}/validate.log", env=OFFLINE, cwd=data)
            info["validate"] = "ok"
        except RuntimeError as e:
            info["validate"] = str(e)

    if CFG["smoke"]:
        open("/tmp/smoke.py", "w", encoding="utf-8").write(SMOKE)
        try:
            run([PY, "/tmp/smoke.py", data, str(CFG["gmu"]), f"{OUT}/vllm_smoke.json"], log=f"{OUT}/vllm_smoke.log", env=OFFLINE, cwd=SRC)
            backends = sorted(set(__import__("re").findall(r"Using ([A-Za-z_]+) (?:attention )?backend", open(f"{OUT}/vllm_smoke.log", encoding="utf-8", errors="replace").read())))
            info["vllm_backends"] = backends
        except RuntimeError as e:
            info["vllm_smoke"] = str(e)
except Exception as e:
    info["error"] = repr(e)
    raise
finally:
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
    if args.ids and not (REPO / args.ids).is_file():
        raise SystemExit(f"Không thấy {args.ids} trong repo")
    tar = subprocess.run(["git", "archive", "--format=tar.gz", "HEAD", "--", *CODE_PATHS], cwd=REPO, check=True, capture_output=True).stdout
    if not (REPO / args.script).is_file():
        raise SystemExit(f"Không thấy {args.script} trong repo")
    if args.script.startswith("analysis/") and "test" in args.split:
        raise SystemExit("Script trong analysis/ chỉ chạy trên train/validation (luật 4)")
    cfg = {"commit": commit, "split": args.split, "ids": args.ids, "script": args.script, "predict_args": args.predict_args.split(),
           "smoke": not args.no_smoke, "smoke_only": args.smoke_only, "gmu": args.gmu,
           "env": dict(kv.split("=", 1) for kv in args.env),
           "asr_dataset": (args.asr_dataset or args.asr_kernel or "").split("/")[-1],
           "llm_dataset": args.llm_dataset.split("/")[-1] if args.llm_dataset else ""}
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / "run.py").write_text(REMOTE.replace("__CFG__", repr(cfg)).replace("__CODE__", base64.b64encode(tar).decode()),
                                       encoding="utf-8")
    meta = {"id": f"{user}/{args.slug}", "title": args.slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [args.dataset] + [d for d in (args.asr_dataset, args.llm_dataset) if d],
            "competition_sources": [],
            "kernel_sources": [f"{user}/{args.asr_kernel}"] if args.asr_kernel else [], "model_sources": []}
    assert meta["is_private"]  # luật 8
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return commit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="public_test hoặc train")
    ap.add_argument("--ids", help="file id trong repo, vd. analysis/splits/val_ids.txt")
    ap.add_argument("--slug", help="tên kernel trên Kaggle; mặc định lifemate-t4-<split>")
    ap.add_argument("--dataset", default="mattmoon31/zac2026-lifemate-data")
    ap.add_argument("--asr-dataset", help="Kaggle Dataset chứa mô hình ASR, đặt LIFEMATE_ASR_MODEL vào đó, "
                    "vd. mattmoon31/zac2026-asr-phowhisper-medium-lora")
    ap.add_argument("--asr-kernel", help="thay --asr-dataset: lấy mô hình ASR (thư mục có config.json, vd. ft/merged) trong output "
                    "của kernel này của chính tài khoản, vd. lifemate-asr-ft-medium-tts (kaggle_asr.py --save-merged)")
    ap.add_argument("--llm-dataset", help="Kaggle Dataset chứa LLM đã gộp LoRA, đặt LIFEMATE_LLM vào đó (bỏ tải Qwen gốc), "
                    "vd. phonlm/zac2026-qwen3-4b-sft")
    ap.add_argument("--script", default="scripts/predict.py",
                    help="script chạy thay predict.py, cùng tham số --data/--out/--ids, vd. analysis/eval_agent_gold.py")
    ap.add_argument("--predict-args", default="", help="tham số thêm cho script, vd. \"--time-limit 20\"")
    ap.add_argument("--env", action="append", default=[], metavar="TÊN=GIÁ_TRỊ",
                    help="biến môi trường cho predict.py trên Kaggle, lặp lại được, vd. --env LIFEMATE_ASR_BATCH=4")
    ap.add_argument("--gmu", type=float, default=0.8, help="gpu_memory_utilization khi nạp thử vLLM")
    ap.add_argument("--no-smoke", action="store_true", help="bỏ bước nạp thử vLLM + ASR")
    ap.add_argument("--smoke-only", action="store_true", help="chỉ nạp thử vLLM + ASR, không chạy predict.py")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--fetch", action="store_true", help="không đẩy kernel mới, chỉ chờ và tải kết quả")
    ap.add_argument("--max-wait", type=float, default=4, help="giờ chờ tối đa")
    args = ap.parse_args()
    args.slug = args.slug or f"lifemate-t4-{args.split.replace('_', '-')}"

    user = re.search(r"username: (\S+)", kaggle("config", "view")).group(1)
    ref, out = f"{user}/{args.slug}", REPO / "outputs" / "kaggle" / args.slug
    if not args.fetch:
        commit = build(args, user, out / "kernel")
        print(f"Đẩy kernel private {ref} (commit {commit}, split {args.split}{', ids ' + args.ids if args.ids else ''})")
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
    kaggle("kernels", "output", ref, "-p", str(out), "--force")
    info = out / "run_info.json"
    print(info.read_text(encoding="utf-8") if info.exists() else f"Không có run_info.json; xem log trong {out}")
    print(f"Kết quả: {out}")


if __name__ == "__main__":
    main()
