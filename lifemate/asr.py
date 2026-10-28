"""ASR — phần của Huy (vai A).

Hợp đồng giao cho người khác (mục 6 của Hồ sơ chiến lược): transcribe(paths) -> list[str], cùng thứ tự với paths.
- Mô hình mặc định vinai/PhoWhisper-medium (BSD-3-Clause) qua Transformers, fp16 trên GPU. Đổi mô hình bằng biến môi
  trường LIFEMATE_ASR_MODEL: tên trên Hugging Face (đã có trong cache) hoặc thư mục cục bộ (vd. thư mục mô hình trong Docker).
  LIFEMATE_ASR_DTYPE=float32 cho GPU không có tensor core (GTX 16xx); LIFEMATE_ASR_BATCH đặt số file mỗi lô.
- Luật 10: greedy (num_beams=1, do_sample=False) với một giá trị temperature=0.0, không dùng dãy fallback; cố định seed.
- Luật 5: chỉ đọc mô hình từ cache/thư mục cục bộ (local_files_only), không gọi Internet.
- Chỉ nhận đường dẫn audio; không đọc audio_text, label hay bất kỳ file nào trong <split>_environment/ (luật 1, 4).
"""
import os

import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor, set_seed

MODEL = os.environ.get("LIFEMATE_ASR_MODEL", "vinai/PhoWhisper-medium")
BATCH_SIZE = int(os.environ.get("LIFEMATE_ASR_BATCH", "16"))
# float16 cho GPU chấm (A30) và Kaggle T4; GPU không có tensor core như GTX 16xx chạy float32 nhanh hơn
DTYPE = os.environ.get("LIFEMATE_ASR_DTYPE", "float16")
SEED = 2026
SAMPLING_RATE = 16_000
MAX_SHORTFORM = 30 * SAMPLING_RATE  # Whisper nghe một lần tối đa 30 giây; dài hơn thì chạy long-form

_model = None
_processor = None


def _load():
    """Nạp mô hình một lần cho cả lượt chạy."""
    global _model, _processor
    if _model is None:
        set_seed(SEED)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = getattr(torch, DTYPE) if device == "cuda" else torch.float32
        _processor = WhisperProcessor.from_pretrained(MODEL, local_files_only=True)
        _model = WhisperForConditionalGeneration.from_pretrained(MODEL, dtype=dtype, local_files_only=True)
        _model.to(device).eval()
    return _model, _processor


def _read(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)  # đưa về mono
    if sr != SAMPLING_RATE:  # dữ liệu BTC là 16 kHz; nội suy tuyến tính chỉ để phòng hờ
        n = round(len(audio) * SAMPLING_RATE / sr)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
    return audio


@torch.inference_mode()
def _generate(model, processor, audios: list[np.ndarray], long_form: bool) -> list[str]:
    # long-form: không cắt ở 30 giây, pad theo đoạn dài nhất và để Whisper đi theo timestamp
    pad = {"truncation": False, "padding": "longest"} if long_form else {}
    inputs = processor.feature_extractor(
        audios, sampling_rate=SAMPLING_RATE, return_tensors="pt", return_attention_mask=True, **pad
    )
    # Tắt cuDNN trong phạm vi này: conv fp16 của cuDNN ra NaN trên GTX 16xx (máy dev); encoder chỉ có 2 lớp conv
    # nên gần như không chậm hơn, và mọi GPU chạy cùng một đường tính
    with torch.backends.cudnn.flags(enabled=False):
        ids = model.generate(
            inputs.input_features.to(model.device, model.dtype),
            attention_mask=inputs.attention_mask.to(model.device),
            language="vi",
            task="transcribe",
            num_beams=1,
            do_sample=False,
            temperature=0.0,
            return_timestamps=long_form,
        )
    return [text.strip() for text in processor.batch_decode(ids, skip_special_tokens=True)]


def transcribe(paths: list[str]) -> list[str]:
    if not paths:
        return []
    model, processor = _load()
    audios = [_read(p) for p in paths]
    texts = [""] * len(paths)
    for long_form in (False, True):
        group = [i for i, a in enumerate(audios) if (len(a) > MAX_SHORTFORM) == long_form]
        for start in range(0, len(group), BATCH_SIZE):
            batch = group[start:start + BATCH_SIZE]
            for i, text in zip(batch, _generate(model, processor, [audios[i] for i in batch], long_form)):
                texts[i] = text
    return texts
