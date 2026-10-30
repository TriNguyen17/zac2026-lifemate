"""LoRA SFT cho LLM của agent trên dữ liệu của training/agent/build_sft.py, rồi gộp LoRA vào trọng số fp16 gốc cho vLLM.

    S=outputs/sft/v0/train.jsonl
    uv run python training/agent/sft_lora.py --data $S --out outputs/ft/agent-sft-v0 --max-steps 10 --limit 40   # chạy thử
    uv run python training/agent/sft_lora.py --data $S --out outputs/ft/agent-sft-v0 --epochs 2                  # chạy đủ (T4)
    uv run python training/agent/sft_lora.py --out outputs/ft/agent-sft-v0 --merge-only                         # chỉ gộp lại
    LIFEMATE_LLM=outputs/ft/agent-sft-v0/merged uv run python analysis/eval_agent_gold.py --data ... --ids analysis/splits/val_ids.txt

- Unsloth LoRA trên Qwen3-4B-Instruct-2507 (mặc định QLoRA 4-bit; --bits 16 nếu GPU đủ bộ nhớ), LoRA trên q/k/v/o/gate/up/down.
  Nạp đúng repo Qwen gốc (use_exact_model_name), không đổi sang bản lượng tử hóa sẵn của Unsloth.
- Tokenize bằng tokenizer gốc của Qwen (giống agent.py và build_sft.py); loss chỉ trên token nằm trong spans của từng dòng
  (lượt assistant trả lời yêu cầu cuối), còn lại nhãn -100. Batch 1, không packing.
- --dev-frac của dữ liệu (lấy từ train_ids) giữ lại đo eval loss mỗi epoch; validation (val_ids) chỉ dùng để đo sau cùng.
- Gộp: nạp lại Qwen gốc fp16 trên CPU (không lượng tử hóa), PeftModel + merge_and_unload, lưu safetensors fp16 + tokenizer
  gốc vào <out>/merged. Không dùng save_pretrained_merged của Unsloth vì với QLoRA nó gộp vào trọng số giải nén từ 4-bit.
Kết quả: <out>/adapter (LoRA), <out>/merged (mô hình gộp), <out>/train_log.jsonl, <out>/summary.json.

Luật 4: dừng nếu dữ liệu có id thuộc val_ids.txt. Luật 6: gộp LoRA không đổi số tham số. Luật 10: seed cố định.
Dữ liệu dựng từ agent.py khác bản hiện tại (agent_py_sha trong .meta.json) thì dừng: chạy lại build_sft.py.
"""
import argparse
import gc
import hashlib
import json
import random
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = "Qwen/Qwen3-4B-Instruct-2507"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def read_ids(path) -> list[str]:
    return [line.strip() for line in open(path) if line.strip()]


def blob_sha(path) -> str:
    """Giống `git hash-object`, chạy được cả khi code được đóng gói không kèm .git (Kaggle)."""
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def set_seed(seed: int) -> None:
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_rows(path: Path, allow_stale: bool) -> tuple[list[dict], dict]:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    leaked = {r["id"] for r in rows} & set(read_ids(REPO / "analysis/splits/val_ids.txt"))
    if leaked:
        raise SystemExit(f"{len(leaked)} dòng thuộc val_ids.txt, vd. {sorted(leaked)[:3]} (luật 4)")
    meta_path = path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    now = blob_sha(REPO / "lifemate/agent.py")
    if meta.get("agent_py_sha") != now and not allow_stale:
        raise SystemExit(f"Dữ liệu dựng từ agent.py {meta.get('agent_py_sha')}, bản hiện tại {now}: chạy lại build_sft.py "
                         "(hoặc --allow-stale-data nếu biết prompt không đổi)")
    return rows, meta


def tokenize(rows: list[dict], tok, max_len: int) -> list[dict]:
    out = []
    for r in rows:
        enc = tok(r["text"], add_special_tokens=False, return_offsets_mapping=True)
        labels = [t if any(a <= s and e <= b for a, b in r["spans"]) else -100
                  for t, (s, e) in zip(enc["input_ids"], enc["offset_mapping"])]
        n_train = sum(x != -100 for x in labels)
        if n_train != r["n_train_tokens"] or len(labels) > max_len:
            raise SystemExit(f"{r['id']}: {n_train} token tính loss (dữ liệu ghi {r['n_train_tokens']}), "
                             f"{len(labels)} token (max {max_len}): tokenizer hoặc dữ liệu lệch")
        out.append({"input_ids": enc["input_ids"], "attention_mask": [1] * len(labels), "labels": labels})
    return out


def train(args, out: Path) -> dict:
    from unsloth import FastLanguageModel  # import trước transformers để Unsloth vá Trainer

    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments

    class Clock(TrainerCallback):
        """Ghi lúc xong từng bước (đo tốc độ) và dừng sớm khi quá --max-train-hours, để Kaggle (12 giờ/kernel) không cắt
        kernel trước khi kịp lưu adapter, gộp và đo."""
        def __init__(self):
            self.t0, self.step_end_s = time.monotonic(), []

        def on_step_end(self, args_, state, control, **kw):
            self.step_end_s.append(round(time.monotonic() - self.t0, 1))
            if args.max_train_hours and self.step_end_s[-1] > args.max_train_hours * 3600:
                control.should_training_stop = True

    rows, meta = load_rows(Path(args.data), args.allow_stale_data)
    random.Random(args.seed).shuffle(rows)
    if args.limit:
        rows = rows[: args.limit]
    n_dev = int(len(rows) * args.dev_frac)
    dev_rows, train_rows = rows[:n_dev], rows[n_dev:]

    tok = AutoTokenizer.from_pretrained(args.base)
    train_ds = Dataset.from_list(tokenize(train_rows, tok, args.max_seq_length))
    dev_ds = Dataset.from_list(tokenize(dev_rows, tok, args.max_seq_length)) if dev_rows else None

    model, _ = FastLanguageModel.from_pretrained(
        model_name=args.base, max_seq_length=args.max_seq_length, dtype=None, load_in_4bit=args.bits == 4,
        load_in_16bit=args.bits == 16, use_exact_model_name=True, random_state=args.seed)
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias="none", target_modules=LORA_TARGETS,
        use_gradient_checkpointing="unsloth", random_state=args.seed)

    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)  # T4 chỉ có bf16 giả lập -> fp16, như lúc suy luận
    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"), per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum, num_train_epochs=args.epochs, max_steps=args.max_steps or -1,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=args.warmup, weight_decay=0.0,
        optim="adamw_8bit", fp16=not bf16, bf16=bf16, logging_steps=1,
        eval_strategy="epoch" if dev_ds is not None and not args.max_steps else "no",
        save_strategy="epoch" if not args.max_steps else "no", save_only_model=True, save_total_limit=args.epochs,
        seed=args.seed, data_seed=args.seed, report_to="none", remove_unused_columns=False)
    clock = Clock()
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=dev_ds, processing_class=tok,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100), callbacks=[clock])
    t0 = time.monotonic()
    trainer.train()
    train_s = time.monotonic() - t0
    final_eval = trainer.evaluate() if dev_ds is not None else {}

    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    with open(out / "train_log.jsonl", "w", encoding="utf-8") as f:
        for rec in trainer.state.log_history:
            f.write(json.dumps(rec) + "\n")
    info = {
        "base": args.base, "bits": args.bits, "rank": args.rank, "alpha": args.alpha, "lr": args.lr, "epochs": args.epochs,
        "max_steps": args.max_steps, "grad_accum": args.grad_accum, "warmup": args.warmup, "seed": args.seed,
        "max_seq_length": args.max_seq_length, "precision": "bf16" if bf16 else "fp16",
        "n_train": len(train_rows), "n_dev": len(dev_rows), "steps": trainer.state.global_step, "train_s": round(train_s, 1),
        "max_steps_planned": trainer.state.max_steps, "stopped_by_time": trainer.state.global_step < trainer.state.max_steps,
        "step_end_s": clock.step_end_s,
        "final_eval_loss": final_eval.get("eval_loss"), "data_meta": meta,
        "gpu": torch.cuda.get_device_name(0), "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return info


def merge(base: str, adapter: Path, dst: Path) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True)
    n_base = sum(p.numel() for p in model.parameters())
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    n_merged = sum(p.numel() for p in model.parameters())
    if n_merged != n_base:
        raise SystemExit(f"Gộp xong số tham số đổi {n_base} -> {n_merged} (luật 6)")
    model.save_pretrained(dst, safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(dst)  # tokenizer gốc, giống lúc agent chạy
    return {"params": n_merged, "dtype": "float16"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="train.jsonl của build_sft.py (cạnh nó là train.meta.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--bits", type=int, choices=(4, 16), default=4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help="chạy thử: dừng sau N bước, không đo dev mỗi epoch")
    ap.add_argument("--max-train-hours", type=float, default=0, help="dừng train sớm sau N giờ (0 = không giới hạn)")
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--warmup", type=float, default=0.05, help="< 1: tỉ lệ số bước; >= 1: số bước")
    ap.add_argument("--max-seq-length", type=int, default=10240)
    ap.add_argument("--dev-frac", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0, help="chỉ dùng N dòng (sau khi xáo) để chạy thử")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--allow-stale-data", action="store_true")
    ap.add_argument("--merge-only", action="store_true", help="bỏ huấn luyện, gộp <out>/adapter vào <out>/merged")
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    summary = {}
    if not args.merge_only:
        if not args.data:
            ap.error("--data là bắt buộc khi huấn luyện")
        summary["train"] = train(args, out)
        print(json.dumps(summary["train"], ensure_ascii=False, default=str))
    if not args.no_merge:
        t0 = time.monotonic()
        summary["merge"] = merge(args.base, out / "adapter", out / "merged")
        summary["merge"]["merge_s"] = round(time.monotonic() - t0, 1)
        print(f"Đã gộp -> {out / 'merged'} ({summary['merge']['params']:,} tham số, fp16)")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
