"""Fine-tune ASR trên Kaggle T4 (training/asr/finetune_asr.py) rồi đo trên validation bằng analysis/eval_asr.py.

    uv run python training/asr/kaggle_asr.py --train-args "--max-steps 30 --eval-every 15" --eval-limit 60 --eval-base  # chạy thử
    uv run python training/asr/kaggle_asr.py --train-args "--epochs 3"                                                 # chạy đủ
    uv run python training/asr/kaggle_asr.py --adapter-from lifemate-asr-ft-large --ct2 int8_float16 --probe       # gộp + CTranslate2
    uv run python training/asr/kaggle_asr.py --model Qwen/Qwen3-ASR-0.6B-hf --eval-only --probe                       # đo zero-shot
    uv run python training/asr/kaggle_asr.py --eval-only --model-dataset mattmoon31/zac2026-asr-phowhisper-medium-lora \
        --eval-variants "|--vocab|--vocab --vocab-apps"                                                             # so gợi ý từ vựng
    uv run python training/asr/kaggle_asr.py --tts-texts outputs/synth/texts.jsonl --model-dataset mattmoon31/zac2026-asr-phowhisper-medium-lora
    uv run python training/asr/kaggle_asr.py --model vinai/PhoWhisper-medium --slug lifemate-asr-oof-a \
        --train-args "--ids analysis/splits/oof_fold_a.txt --epochs 2" --eval-ids analysis/splits/oof_fold_b.txt     # transcript chia đôi
    uv run python training/asr/kaggle_asr.py --fetch                                                                   # chỉ tải lại kết quả

Cùng cách làm với scripts/kaggle_t4.py: đóng gói code của commit HEAD (git archive) vào chính file script của một kernel
Kaggle private, cài thư viện nhóm asr theo uv.lock, tải mô hình gốc, fine-tune, rồi đo bằng eval_asr.py với HF_HUB_OFFLINE=1.
Không cần token GitHub. Mô hình đã gộp (vài GB) để ngoài /kaggle/working; output chỉ có adapter LoRA, log và số đo.
Kết quả về outputs/kaggle/<slug>/: train.log, eval_*.log, ft/summary.json, ft/train_log.jsonl, run_info.json.

Luật 8: kernel luôn private. Luật 4: chỉ học từ train_ids (finetune_asr.py tự kiểm tra), validation chỉ để đo.
"""
import argparse
import base64
import gzip
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CODE_PATHS = ["pyproject.toml", "uv.lock", "lifemate", "training/asr", "analysis/eval_asr.py", "analysis/splits"]

REMOTE = r'''# Sinh tự động bởi training/asr/kaggle_asr.py; sửa ở đó, không sửa ở đây.
import base64, glob, gzip, io, json, os, shutil, subprocess, sys, tarfile, time

CFG = __CFG__
CODE = "__CODE__"
TEXTS = "__TEXTS__"  # câu cho TTS (gzip + base64), chỉ có ở chế độ --tts-texts
SRC, OUT, PY, FT = "/tmp/lifemate", "/kaggle/working", "/tmp/lifemate/.venv/bin/python", "/tmp/ft"
# Một GPU như máy chấm; Python 3.11 như Docker; cache và mô hình nằm ngoài /kaggle/working để không lẫn vào output
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", HF_HOME="/tmp/hf", UV_PYTHON="3.11", UV_PYTHON_DOWNLOADS="automatic",
           UV_CACHE_DIR="/tmp/uv-cache", CUDA_VISIBLE_DEVICES="0", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
OFFLINE = dict(ENV, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
info = dict(CFG)

# Bộ nhớ GPU khi nhận dạng mẫu train có nhiều file audio nhất (lịch sử + lượt cuối), như lúc chạy chung với vLLM
PROBE = r"""
import json, sys, time
import torch
sys.path.insert(0, ".")
data = sys.argv[1]
best = None
for line in open(f"{data}/train/train.jsonl", encoding="utf-8"):
    it = json.loads(line)
    paths = [t["audio"] for t in it.get("history", []) if t.get("role") == "user" and t.get("audio")] + [it["audio"]]
    if best is None or len(paths) > len(best[1]):
        best = (it["id"], paths)
import threading
from lifemate import asr
paths = [f"{data}/train/{p}" for p in best[1]]
free0, total = torch.cuda.mem_get_info()
peak, stop = [total - free0], threading.Event()


def poll():  # mức dùng của cả GPU: thấy được cả bộ nhớ của CTranslate2, không chỉ của torch
    while not stop.is_set():
        peak[0] = max(peak[0], total - torch.cuda.mem_get_info()[0])
        time.sleep(0.005)


th = threading.Thread(target=poll, daemon=True)
th.start()
asr.transcribe(paths[:1])
torch.cuda.reset_peak_memory_stats()
t = time.monotonic()
asr.transcribe(paths)
dt = time.monotonic() - t
stop.set()
th.join()
gb = lambda b: round(b / 1e9, 2)
print(json.dumps({"model": asr.MODEL, "ct2": asr.CT2, "batch": asr.BATCH_SIZE, "id": best[0], "files": len(paths), "s": round(dt, 2),
                  "gpu_used_by_asr_gb": gb(peak[0] - (total - free0)), "alloc_peak_gb": gb(torch.cuda.max_memory_allocated()),
                  "reserved_peak_gb": gb(torch.cuda.max_memory_reserved()), "cuda_context_gb": gb(total - free0)}))
"""

# Sinh audio TTS bằng VieNeu-TTS-v3-Turbo (Apache-2.0): mỗi câu một giọng có sẵn thuộc đúng miền của câu, chia đều nam / nữ,
# 48 kHz -> 16 kHz mono
TTS = r"""
import collections, json, os, sys, time, zlib
import numpy as np, soundfile as sf, soxr
from vieneu import Vieneu
src, out, batch = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [json.loads(l) for l in open(src, encoding="utf-8")]
os.makedirs(f"{out}/audio", exist_ok=True)
tts = Vieneu()
# Miền / giới của giọng có sẵn nằm trong file giọng đi kèm gói (get_preset_voice chỉ trả embedding và mã âm thanh)
import vieneu
meta = json.load(open(os.path.join(os.path.dirname(vieneu.__file__), "assets", "voices_v3_turbo.json"), encoding="utf-8"))["presets"]
by_rg = collections.defaultdict(list)  # (miền, giới) -> giọng có sẵn
for _, name in tts.list_preset_voices():
    if name in meta:
        by_rg[(meta[name]["region"], meta[name]["gender"])].append(name)
by_rg = {k: sorted(v) for k, v in by_rg.items()}
print({f"{r}/{g}": len(v) for (r, g), v in sorted(by_rg.items())}, flush=True)
for r in rows:  # chia đều nam / nữ trong miền rồi chọn giọng; cố định theo id (crc32) để chạy lại ra cùng kết quả
    genders = sorted(g for (reg, g) in by_rg if reg == r["region"])
    vs = by_rg[(r["region"], genders[zlib.crc32((r["id"] + "/g").encode()) % len(genders)])]
    r["voice"] = vs[zlib.crc32(r["id"].encode()) % len(vs)]
groups = collections.defaultdict(list)
for r in rows:
    groups[r["voice"]].append(r)
t0, done, total = time.monotonic(), 0, 0.0
with open(f"{out}/manifest.jsonl", "w", encoding="utf-8") as f:
    for voice, rs in sorted(groups.items()):
        for i in range(0, len(rs), batch):
            chunk = rs[i:i + batch]
            wavs = tts.infer_batch([r["tts_text"] for r in chunk], voice=voice)
            for r, w in zip(chunk, wavs):
                w16 = soxr.resample(np.asarray(w, dtype=np.float32).reshape(-1), tts.sample_rate, 16000)
                sf.write(f"{out}/audio/{r['id']}.wav", w16, 16000, subtype="PCM_16")
                total += len(w16) / 16000
                f.write(json.dumps({"id": r["id"], "audio": f"audio/{r['id']}.wav", "text": r["text"], "region": r["region"],
                                    "voice": voice, "template": r["template"], "dur": round(len(w16) / 16000, 2)},
                                   ensure_ascii=False) + "\n")
            done += len(chunk)
            print(f"{done}/{len(rows)} câu, {total / 3600:.2f} giờ audio, {time.monotonic() - t0:.0f}s", flush=True)
print(json.dumps({"tts_rows": done, "tts_hours": round(total / 3600, 2), "tts_s": round(time.monotonic() - t0)}))
"""

# Kiểm tra audio TTS: ASR (mô hình đang dùng) nghe lại N câu đầu, WER so với câu đã đưa vào TTS
TTS_QA = r"""
import json, sys
sys.path.insert(0, "."); sys.path.insert(0, "analysis")
from lifemate.asr import transcribe
from eval_asr import normalize, scores
synth, n = sys.argv[1], int(sys.argv[2])
rows = [json.loads(l) for l in open(f"{synth}/manifest.jsonl", encoding="utf-8")][:n]
hyps = []
for i in range(0, len(rows), 16):
    hyps += transcribe([f"{synth}/{r['audio']}" for r in rows[i:i + 16]])
res = {}
for label, num in (("a", False), ("b", True)):
    res[label] = scores([(normalize(r["text"], num), normalize(h, num)) for r, h in zip(rows, hyps)])
by_region = {}
for reg in ("Bắc", "Trung", "Nam"):
    sel = [(normalize(r["text"], False), normalize(h, False)) for r, h in zip(rows, hyps) if r["region"] == reg]
    if sel:
        by_region[reg] = round(scores(sel)["wer"], 4)
with open(f"{synth}/qa_samples.jsonl", "w", encoding="utf-8") as f:
    for r, h in zip(rows, hyps):
        f.write(json.dumps({"id": r["id"], "voice": r["voice"], "region": r["region"], "text": r["text"], "hyp": h}, ensure_ascii=False) + "\n")
print(json.dumps({"qa_n": len(rows), "qa_wer_a": round(res["a"]["wer"], 4), "qa_cer_a": round(res["a"]["cer"], 4),
                  "qa_wer_b": round(res["b"]["wer"], 4), "qa_wer_by_region": by_region}, ensure_ascii=False))
"""

# Gộp adapter LoRA có sẵn (output của một lần fine-tune trước) vào mô hình gốc
MERGE = r"""
import sys
import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor
base, adapter, out = sys.argv[1:4]
model = WhisperForConditionalGeneration.from_pretrained(base, dtype=torch.float16)
PeftModel.from_pretrained(model, adapter).merge_and_unload().save_pretrained(out)
processor = WhisperProcessor.from_pretrained(base)
processor.save_pretrained(out)
processor.feature_extractor.save_pretrained(out)  # preprocessor_config.json cho faster-whisper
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


def evaluate(name, model, ids, extra=()):
    env = dict(OFFLINE, LIFEMATE_ASR_MODEL=model, LIFEMATE_ASR_DTYPE="float16", LIFEMATE_ASR_BATCH="16")
    info[f"eval_{name}_s"] = run([PY, "analysis/eval_asr.py", "--root", data, "--ids", ids, "--out", f"{OUT}/val_{name}.jsonl", *extra],
                                 log=f"{OUT}/eval_{name}.log", env=env, cwd=SRC)


try:
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                       capture_output=True, text=True)
    info["gpu"] = q.stdout.strip()
    print(info, flush=True)

    tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE))).extractall(SRC)
    run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    info["install_s"] = run(["uv", "sync", "--frozen", "--extra", "asr"], cwd=SRC)
    info["versions"] = subprocess.run([PY, "-c", "import torch, transformers, peft; print(torch.__version__, torch.version.cuda, "
                                       "transformers.__version__, peft.__version__)"], capture_output=True, text=True, env=ENV).stdout.strip()
    if CFG["model_dataset"]:  # mô hình nằm trong Kaggle Dataset (vd. bản đã gộp LoRA của đội): không tải từ Hugging Face
        slug = CFG["model_dataset"].split("/")[-1]
        cfgs = sorted(glob.glob(f"/kaggle/input/**/{slug}/**/config.json", recursive=True), key=len)
        CFG["model"] = info["model"] = os.path.dirname(cfgs[0])
    else:
        info["download_s"] = run([PY, "-c", "import sys; from huggingface_hub import snapshot_download; "
                                  "snapshot_download(sys.argv[1], allow_patterns=['*.json', '*.txt', '*.jinja', 'pytorch_model.bin', '*.safetensors'])",
                                  CFG["model"]])

    data = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/train/train.jsonl", recursive=True)[0]))
    info["data"] = data
    ids = CFG["eval_ids"] or "analysis/splits/val_ids.txt"  # vd. nửa còn lại của train_ids khi làm transcript chia đôi
    if CFG["eval_limit"] and not CFG["eval_ids"]:
        ids = "/tmp/val_subset.txt"
        open(ids, "w").writelines(open(f"{SRC}/analysis/splits/val_ids.txt").readlines()[: CFG["eval_limit"]])

    if CFG["tts"]:
        synth = f"{OUT}/synth"
        open("/tmp/texts.jsonl", "wb").write(gzip.decompress(base64.b64decode(TEXTS)))
        info["tts_install_s"] = run([sys.executable, "-m", "pip", "install", "-q", "vieneu==3.8.3"])
        open("/tmp/tts.py", "w", encoding="utf-8").write(TTS)
        run([sys.executable, "/tmp/tts.py", "/tmp/texts.jsonl", synth, str(CFG["tts_batch"])], log=f"{OUT}/tts.log")
        info["tts"] = json.loads(open(f"{OUT}/tts.log", encoding="utf-8").read().strip().splitlines()[-1])
        if CFG["model_dataset"] and CFG["tts_qa"]:
            open("/tmp/tts_qa.py", "w", encoding="utf-8").write(TTS_QA)
            env = dict(OFFLINE, LIFEMATE_ASR_MODEL=CFG["model"], LIFEMATE_ASR_DTYPE="float16", LIFEMATE_ASR_BATCH="16")
            run([PY, "/tmp/tts_qa.py", synth, str(CFG["tts_qa"])], log=f"{OUT}/tts_qa.log", env=env, cwd=SRC)
            info["tts_qa"] = json.loads(open(f"{OUT}/tts_qa.log", encoding="utf-8").read().strip().splitlines()[-1])
        sys.exit(0)  # chế độ TTS dừng ở đây; finally vẫn ghi run_info.json
    os.makedirs(f"{OUT}/ft", exist_ok=True)
    if CFG["eval_only"]:  # chỉ đo mô hình có sẵn, không fine-tune; mỗi biến thể là một bộ tham số cho eval_asr.py
        model_dir = CFG["model"]
        for i, extra in enumerate(CFG["eval_variants"] or [""]):
            evaluate(f"base{i}" if CFG["eval_variants"] else "base", model_dir, ids, extra.split())
    elif CFG["adapter_from"]:  # không fine-tune lại: gộp adapter từ output của kernel trước (gắn qua kernel_sources)
        adapter = os.path.dirname(glob.glob("/kaggle/input/**/ft/adapter/adapter_config.json", recursive=True)[0])
        info["adapter"] = adapter
        open("/tmp/merge.py", "w", encoding="utf-8").write(MERGE)
        info["merge_s"] = run([PY, "/tmp/merge.py", CFG["model"], adapter, f"{FT}/merged"], env=OFFLINE, cwd=SRC)
        shutil.copytree(adapter, f"{OUT}/ft/adapter", dirs_exist_ok=True)
    else:
        extra = []
        if CFG["synth_from"]:  # audio TTS trong output của kernel --tts-texts (gắn qua kernel_sources)
            manifest = glob.glob("/kaggle/input/**/synth/manifest.jsonl", recursive=True)[0]
            info["synth_manifest"] = manifest
            extra = ["--extra-manifest", manifest]
        info["train_s"] = run([PY, "training/asr/finetune_asr.py", "--root", data, "--out", FT, "--model", CFG["model"],
                               *extra, *CFG["train_args"]], log=f"{OUT}/train.log", env=OFFLINE, cwd=SRC)
        for name in ["summary.json", "train_log.jsonl"]:
            shutil.copy(f"{FT}/{name}", f"{OUT}/ft/{name}")
        shutil.copytree(f"{FT}/adapter", f"{OUT}/ft/adapter", dirs_exist_ok=True)
    if not CFG["eval_only"] and CFG["save_merged"]:  # môi trường infer/Docker không có peft: cần bản đã gộp LoRA
        shutil.copytree(f"{FT}/merged", f"{OUT}/ft/merged", dirs_exist_ok=True)
    if not CFG["eval_only"]:
        model_dir = f"{FT}/merged"
    if CFG["ct2"] and not CFG["eval_only"]:  # CTranslate2 phải chuyển từ bản đã gộp
        info["ct2_s"] = run([f"{SRC}/.venv/bin/ct2-transformers-converter", "--model", f"{FT}/merged", "--output_dir", f"{FT}/ct2",
                             "--quantization", CFG["ct2"], "--copy_files", "tokenizer.json", "preprocessor_config.json"], env=OFFLINE, cwd=SRC)
        model_dir = f"{FT}/ct2"
        if CFG["save_merged"]:
            shutil.copytree(model_dir, f"{OUT}/ft/ct2", dirs_exist_ok=True)
    if CFG["eval_base"] and not CFG["eval_only"]:
        evaluate("base", CFG["model"], ids)
    if not CFG["eval_only"]:
        evaluate("oof" if CFG["eval_ids"] else "ft", model_dir, ids)
    if CFG["probe"]:
        open("/tmp/probe.py", "w", encoding="utf-8").write(PROBE)
        run([PY, "-c", "from huggingface_hub import snapshot_download; snapshot_download('vinai/PhoWhisper-medium', "
             "allow_patterns=['*.json', '*.txt', 'pytorch_model.bin'])"])
        probes = []
        for model in [model_dir, "vinai/PhoWhisper-medium"]:
            for batch in ["4", "16"]:
                env = dict(OFFLINE, LIFEMATE_ASR_MODEL=model, LIFEMATE_ASR_DTYPE="float16", LIFEMATE_ASR_BATCH=batch)
                p = subprocess.run([PY, "/tmp/probe.py", data], capture_output=True, text=True, env=env, cwd=SRC)
                probes.append(json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else {"model": model, "batch": batch, "error": p.stderr[-500:]})
                print(probes[-1], flush=True)
        info["mem_probe"] = probes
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
    tar = subprocess.run(["git", "archive", "--format=tar.gz", "HEAD", "--", *CODE_PATHS], cwd=REPO, check=True, capture_output=True).stdout
    cfg = {"commit": commit, "model": args.model, "train_args": args.train_args.split(), "eval_limit": args.eval_limit,
           "eval_base": args.eval_base, "probe": args.probe, "save_merged": args.save_merged,
           "adapter_from": args.adapter_from, "ct2": args.ct2, "eval_only": args.eval_only,
           "model_dataset": args.model_dataset, "tts": bool(args.tts_texts), "synth_from": args.synth_from, "eval_ids": args.eval_ids, "tts_batch": args.tts_batch, "tts_qa": args.tts_qa, "eval_variants": [v.strip() for v in args.eval_variants.split("|")] if args.eval_variants else []}
    kernel_dir.mkdir(parents=True, exist_ok=True)
    texts = b""
    if args.tts_texts:  # câu sinh từ train_ids (training/asr/synth_text.py), nằm trong outputs/ nên không qua git
        lines = Path(args.tts_texts).read_bytes().splitlines(keepends=True)
        texts = gzip.compress(b"".join(lines[: args.tts_limit] if args.tts_limit else lines))
    (kernel_dir / "run.py").write_text(REMOTE.replace("__CFG__", repr(cfg)).replace("__CODE__", base64.b64encode(tar).decode())
                                       .replace("__TEXTS__", base64.b64encode(texts).decode()), encoding="utf-8")
    meta = {"id": f"{user}/{args.slug}", "title": args.slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": [args.dataset] + ([args.model_dataset] if args.model_dataset else []), "competition_sources": [],
            "kernel_sources": [f"{user}/{k}" for k in (args.adapter_from, args.synth_from) if k], "model_sources": []}
    assert meta["is_private"]  # luật 8
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return commit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vinai/PhoWhisper-large")
    ap.add_argument("--train-args", default="", help="tham số cho finetune_asr.py, vd. \"--epochs 3 --lora-r 32\"")
    ap.add_argument("--eval-limit", type=int, default=0, help="chỉ đo N mẫu đầu của val (chạy thử); 0 = cả 300")
    ap.add_argument("--eval-ids", help="nhận dạng các mẫu train trong file này thay cho val (transcript chia đôi cho SFT agent: "
                    "train trên oof_fold_a.txt, nhận dạng oof_fold_b.txt và ngược lại); kết quả ở val_oof.jsonl")
    ap.add_argument("--eval-base", action="store_true", help="đo thêm mô hình gốc trên cùng các mẫu để so")
    ap.add_argument("--probe", action="store_true",
                    help="đo bộ nhớ GPU khi nhận dạng mẫu nhiều audio nhất (lô 4 và 16), mô hình đã fine-tune và PhoWhisper-medium")
    ap.add_argument("--save-merged", action="store_true",
                    help="giữ bản đã gộp LoRA (fp16, vài GB) trong output Kaggle; --fetch không tải về, tải riêng khi cần")
    ap.add_argument("--eval-only", action="store_true", help="không fine-tune: chỉ đo --model như có sẵn (zero-shot)")
    ap.add_argument("--model-dataset", help="lấy mô hình từ Kaggle Dataset này (vd. mattmoon31/zac2026-asr-phowhisper-medium-lora)")
    ap.add_argument("--eval-variants", help='với --eval-only: các bộ tham số cho eval_asr.py, cách nhau bằng "|", vd. "|--vocab"')
    ap.add_argument("--adapter-from", help="không fine-tune: gộp adapter LoRA trong output của kernel này (vd. lifemate-asr-ft-large)")
    ap.add_argument("--ct2", help="chuyển bản đã gộp sang CTranslate2 rồi đo qua faster-whisper, vd. int8_float16")
    ap.add_argument("--synth-from", help="fine-tune có thêm audio TTS trong output của kernel này (vd. lifemate-asr-tts)")
    ap.add_argument("--tts-texts", help="sinh audio TTS cho các câu này (outputs/synth/texts.jsonl) thay vì fine-tune")
    ap.add_argument("--tts-limit", type=int, default=0, help="chỉ lấy N câu đầu (chạy thử)")
    ap.add_argument("--tts-batch", type=int, default=32)
    ap.add_argument("--tts-qa", type=int, default=300, help="cần --model-dataset: ASR nghe lại N câu TTS đầu để kiểm tra chất lượng")
    ap.add_argument("--slug", default="lifemate-asr-ft")
    ap.add_argument("--dataset", default="mattmoon31/zac2026-lifemate-data")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--fetch", action="store_true", help="không đẩy kernel mới, chỉ chờ và tải kết quả")
    ap.add_argument("--max-wait", type=float, default=8, help="giờ chờ tối đa")
    args = ap.parse_args()

    user = re.search(r"username: (\S+)", kaggle("config", "view")).group(1)
    ref, out = f"{user}/{args.slug}", REPO / "outputs" / "kaggle" / args.slug
    if not args.fetch:
        commit = build(args, user, out / "kernel")
        print(f"Đẩy kernel private {ref} (commit {commit}, mô hình {args.model}, train {args.train_args or 'mặc định'})")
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
    # Không tải trọng số adapter về máy (hàng trăm MB): chỉ log, số đo và transcript
    kaggle("kernels", "output", ref, "-p", str(out), "--force", "--file-pattern", r".*\.(json|jsonl|log)$")
    info = out / "run_info.json"
    print(info.read_text(encoding="utf-8") if info.exists() else f"Không có run_info.json; xem log trong {out}")
    print(f"Kết quả: {out}")


if __name__ == "__main__":
    main()
