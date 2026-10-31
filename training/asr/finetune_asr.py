"""Fine-tune PhoWhisper bằng LoRA trên audio train, rồi gộp LoRA vào trọng số gốc.

    uv run python training/asr/finetune_asr.py --root ../data/lifemate/train+public_test --out outputs/ft/large-lora \
        --model vinai/PhoWhisper-large --epochs 3
    LIFEMATE_ASR_MODEL=outputs/ft/large-lora/merged uv run python analysis/eval_asr.py --root ../data/lifemate/train+public_test

Trên Kaggle T4 chạy qua training/asr/kaggle_asr.py.

Luật 4: chỉ học từ mẫu train trong --ids (mặc định analysis/splits/train_ids.txt); script dừng nếu có id nào thuộc
val_ids.txt, và chỉ đọc train.jsonl nên không chạm tới public/private test. Một phần nhỏ của train_ids (--dev-samples)
được giữ lại để theo dõi loss và chọn checkpoint; validation chỉ dùng để đo sau cùng bằng eval_asr.py.
Dữ liệu học: audio lượt cuối + audio các lượt user trong lịch sử, nhãn là audio_text; --extra-manifest thêm audio TTS
của câu sinh từ train_ids (training/asr/synth_text.py) vào tập train. Không đọc <split>_environment/ (luật 1).
Luật 6: LoRA được gộp (merge) vào trọng số gốc nên số tham số không đổi; <out>/merged nạp được như mô hình thường.
"""
import argparse
import json
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[2]
SR = 16_000
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]  # attention + FFN của cả encoder và decoder


def read_ids(path) -> list[str]:
    return [line.strip() for line in open(path) if line.strip()]


def utterances(split_dir: Path, ids: list[str]) -> list[tuple[str, str]]:
    """(đường dẫn audio, audio_text) của audio lượt cuối và các lượt user trong lịch sử, theo thứ tự ids."""
    by_id = {}
    for line in open(split_dir / "train.jsonl", encoding="utf-8"):
        item = json.loads(line)
        if item["id"] in ids:
            by_id[item["id"]] = item
    out = []
    for i in ids:
        item = by_id[i]
        turns = [t for t in item.get("history", []) if t.get("role") == "user" and t.get("audio")]
        out += [(str(split_dir / t["audio"]), t["audio_text"]) for t in turns]
        out.append((str(split_dir / item["audio"]), item["audio_text"]))
    return [(p, t) for p, t in out if t.strip()]


def augmenter():
    from audiomentations import AddGaussianSNR, Compose, Gain, PitchShift, TimeStretch

    # Chỉ có khoảng 4.000 câu: thêm nhiễu, đổi tốc độ, cao độ và âm lượng để mô hình không học thuộc giọng đọc
    return Compose([
        AddGaussianSNR(min_snr_db=15.0, max_snr_db=40.0, p=0.3),
        TimeStretch(min_rate=0.9, max_rate=1.1, leave_length_unchanged=False, method="librosa_phase_vocoder", p=0.3),
        PitchShift(min_semitones=-2.0, max_semitones=2.0, method="librosa_phase_vocoder", p=0.2),
        Gain(min_gain_db=-6.0, max_gain_db=6.0, p=0.3),
    ])


class Speech(Dataset):
    def __init__(self, items, processor, augment=None):
        self.items, self.processor, self.augment = items, processor, augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        path, text = self.items[k]
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sr != SR:
            raise ValueError(f"{path}: {sr} Hz, cần {SR} Hz")
        if self.augment:
            audio = self.augment(samples=audio, sample_rate=SR)
        feats = self.processor.feature_extractor(audio[: 30 * SR], sampling_rate=SR).input_features[0]
        labels = self.processor.tokenizer(text).input_ids[:448]
        return feats, labels


def collate(batch, start_id: int):
    feats = torch.from_numpy(np.stack([f for f, _ in batch]))
    labels = torch.full((len(batch), max(len(l) for _, l in batch)), -100, dtype=torch.long)
    for i, (_, l) in enumerate(batch):
        labels[i, : len(l)] = torch.tensor(l)
    if (labels[:, 0] == start_id).all():  # mô hình tự thêm <|startoftranscript|> khi dịch nhãn sang decoder_input_ids
        labels = labels[:, 1:]
    return feats, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="thư mục gói dữ liệu (chứa train/)")
    ap.add_argument("--ids", default=str(REPO / "analysis/splits/train_ids.txt"))
    ap.add_argument("--model", default="vinai/PhoWhisper-large")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float16", help="float16 trên T4/A30; float32 trên GTX 16xx")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=0, help="dừng sớm sau số bước này (chạy thử)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=0.05, help="tỉ lệ số bước khởi động lr")
    ap.add_argument("--dev-samples", type=int, default=60, help="số mẫu của train_ids giữ lại để theo dõi loss")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="chỉ dùng N câu đầu (chạy thử)")
    ap.add_argument("--extra-manifest", help="audio tổng hợp (manifest.jsonl của kaggle_asr.py --tts-texts) thêm vào tập train, không vào dev")
    ap.add_argument("--extra-limit", type=int, default=0, help="chỉ lấy N câu tổng hợp đầu")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from peft.utils import get_peft_model_state_dict
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ids = read_ids(args.ids)
    leaked = set(ids) & set(read_ids(REPO / "analysis/splits/val_ids.txt"))
    if leaked:
        raise SystemExit(f"Luật 4 / tách val: {len(leaked)} id của validation nằm trong --ids, dừng.")
    shuffled = random.Random(args.seed).sample(ids, len(ids))
    dev_ids, train_ids = shuffled[: args.dev_samples], shuffled[args.dev_samples:]
    split_dir = Path(args.root) / "train"
    train_items, dev_items = utterances(split_dir, train_ids), utterances(split_dir, dev_ids)
    if args.limit:
        train_items, dev_items = train_items[: args.limit], dev_items[: max(args.limit // 4, 2)]
    n_extra = 0
    if args.extra_manifest:  # câu sinh từ train_ids (synth_text.py) đọc bằng TTS; dev vẫn chỉ có audio thật
        base = Path(args.extra_manifest).parent
        extra = [json.loads(line) for line in open(args.extra_manifest, encoding="utf-8")]
        extra = extra[: args.extra_limit] if args.extra_limit else extra
        train_items += [(str(base / r["audio"]), r["text"]) for r in extra]
        n_extra = len(extra)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype)
    amp = dev == "cuda" and dtype == torch.float16

    processor = WhisperProcessor.from_pretrained(args.model)
    processor.tokenizer.set_prefix_tokens(language="vi", task="transcribe", predict_timestamps=False)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=dtype)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                             bias="none", target_modules=LORA_TARGETS))
    model.to(dev)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    start_id = model.config.decoder_start_token_id
    loader = DataLoader(Speech(train_items, processor, None if args.no_augment else augmenter()), batch_size=args.batch,
                        shuffle=True, drop_last=True, num_workers=args.workers, collate_fn=partial(collate, start_id=start_id),
                        generator=torch.Generator().manual_seed(args.seed), persistent_workers=args.workers > 0)
    dev_loader = DataLoader(Speech(dev_items, processor), batch_size=args.batch, num_workers=args.workers,
                            collate_fn=partial(collate, start_id=start_id))

    steps_per_epoch = len(loader) // args.accum
    total_steps = args.max_steps or max(1, int(steps_per_epoch * args.epochs))
    warmup = max(1, int(total_steps * args.warmup))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(1, total_steps - warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    @torch.no_grad()
    def dev_loss() -> float:
        model.eval()
        losses = []
        for feats, labels in dev_loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                losses.append(model(input_features=feats.to(dev, dtype), labels=labels.to(dev)).loss.float().item())
        model.train()
        return float(np.mean(losses))

    info = {"model": args.model, "train_utterances": len(train_items), "synthetic_utterances": n_extra, "dev_utterances": len(dev_items),
            "train_samples": len(train_ids), "dev_samples": len(dev_ids), "trainable_params": trainable,
            "total_params_with_lora": total, "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
            "args": vars(args)}
    print(json.dumps(info, ensure_ascii=False), flush=True)
    log = open(out / "train_log.jsonl", "w", encoding="utf-8")
    best, step, micro, t0 = dev_loss(), 0, 0, time.monotonic()
    print(f"dev loss ban đầu {best:.4f}", flush=True)
    log.write(json.dumps({"step": 0, "dev_loss": best}) + "\n")
    best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    model.train()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    running = []
    while step < total_steps:
        for feats, labels in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = model(input_features=feats.to(dev, dtype), labels=labels.to(dev)).loss
            scaler.scale(loss / args.accum).backward()
            running.append(loss.float().item())
            micro += 1
            if micro % args.accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 10 == 0 or step == total_steps:
                rec = {"step": step, "epoch": round(micro / len(loader), 2), "loss": round(float(np.mean(running)), 4),
                       "lr": sched.get_last_lr()[0], "s_per_step": round((time.monotonic() - t0) / step, 2),
                       "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None}
                running = []
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
            if step % args.eval_every == 0 or step == total_steps:
                d = dev_loss()
                if d < best:
                    best = d
                    best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
                print(f"bước {step}: dev loss {d:.4f} (tốt nhất {best:.4f})", flush=True)
                log.write(json.dumps({"step": step, "dev_loss": d}) + "\n")
                log.flush()
            if step >= total_steps:
                break
    train_s = time.monotonic() - t0
    log.close()

    set_peft_model_state_dict(model, best_state)  # checkpoint có dev loss thấp nhất
    model.save_pretrained(out / "adapter")
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged.to(torch.float16).save_pretrained(out / "merged")
    processor.save_pretrained(out / "merged")
    processor.feature_extractor.save_pretrained(out / "merged")  # preprocessor_config.json cho faster-whisper
    info.update({"train_s": round(train_s), "best_dev_loss": round(best, 4),
                 "params_after_merge": sum(p.numel() for p in merged.parameters()),
                 "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None})
    (out / "summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
