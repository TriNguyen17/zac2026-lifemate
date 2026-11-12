"""ASR — phần của Huy (vai A).

Hợp đồng giao cho người khác (mục 6 của Hồ sơ chiến lược): transcribe(paths) -> list[str], cùng thứ tự với paths.
- Mô hình mặc định vinai/PhoWhisper-medium (BSD-3-Clause) qua Transformers, fp16 trên GPU. Đổi mô hình bằng biến môi
  trường LIFEMATE_ASR_MODEL: tên trên Hugging Face (đã có trong cache) hoặc thư mục cục bộ (vd. thư mục mô hình trong Docker).
  LIFEMATE_ASR_DTYPE=float32 cho GPU không có tensor core (GTX 16xx); LIFEMATE_ASR_BATCH đặt số file mỗi lô;
  LIFEMATE_ASR_NORMALIZE=1 đổi số đọc bằng chữ sang chữ số (normalize_numbers).
  Thư mục CTranslate2 (có model.bin, chuyển bằng ct2-transformers-converter) chạy qua faster-whisper; kiểu số đặt bằng
  LIFEMATE_ASR_CT2_COMPUTE (mặc định int8_float16). Mô hình Qwen3-ASR (model_type qwen3_asr, vd. Qwen/Qwen3-ASR-0.6B-hf)
  chạy qua Transformers, ép tiếng Việt.
- Luật 10: greedy (num_beams=1, do_sample=False) với một giá trị temperature=0.0, không dùng dãy fallback; cố định seed.
  faster-whisper mặc định beam 5 kèm dãy temperature dự phòng nên phải truyền beam_size=1, temperature=0.0 và tắt các ngưỡng.
- Luật 5: chỉ đọc mô hình từ cache/thư mục cục bộ (local_files_only), không gọi Internet.
- Chỉ nhận đường dẫn audio; không đọc audio_text, label hay bất kỳ file nào trong <split>_environment/ (luật 1, 4).
"""
import os

import numpy as np
import soundfile as sf
import torch
from transformers import AutoConfig, WhisperForConditionalGeneration, WhisperProcessor, set_seed

MODEL = os.environ.get("LIFEMATE_ASR_MODEL", "vinai/PhoWhisper-medium")
BATCH_SIZE = int(os.environ.get("LIFEMATE_ASR_BATCH", "16"))
# float16 cho GPU chấm (A30) và Kaggle T4; GPU không có tensor core như GTX 16xx chạy float32 nhanh hơn
DTYPE = os.environ.get("LIFEMATE_ASR_DTYPE", "float16")
SEED = 2026
SAMPLING_RATE = 16_000
MAX_SHORTFORM = 30 * SAMPLING_RATE  # Whisper nghe một lần tối đa 30 giây; dài hơn thì cắt ở chỗ lặng (_split_long)
MIN_PIECE = 10 * SAMPLING_RATE      # đoạn cắt ra dài ít nhất 10 giây ...
MIN_TAIL = 2 * SAMPLING_RATE        # ... và đoạn cuối còn ít nhất 2 giây
SPLIT_FRAME = SAMPLING_RATE // 50   # khung 20 ms để đo năng lượng
SPLIT_QUIET_FRAMES = 15             # chỗ lặng = 0,3 giây liền có năng lượng thấp nhất
# Đổi số đọc bằng chữ sang chữ số theo kiểu câu gốc của train ("500 nghìn", "8 giờ kém 15", "26 độ"); xem normalize_numbers
NORMALIZE = os.environ.get("LIFEMATE_ASR_NORMALIZE", "0") == "1"
CT2 = os.path.isfile(os.path.join(MODEL, "model.bin"))  # thư mục CTranslate2; mô hình Transformers dùng *.safetensors / pytorch_model.bin
CT2_COMPUTE = os.environ.get("LIFEMATE_ASR_CT2_COMPUTE", "int8_float16")

_DIGIT = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5,
          "sáu": 6, "bảy": 7, "tám": 8, "chín": 9}
_AFTER_DIGIT_ONLY = {"mốt", "tư", "lăm"}  # chỉ là số khi đứng sau chữ số khác: "hai mươi mốt", "chín lăm"
_STRUCT = {"mười", "mươi", "trăm", "lẻ", "linh"}
_SCALE = {"nghìn", "ngàn", "triệu", "tỷ", "tỉ"}
_UNIT = {"giờ", "phút", "giây", "độ", "rưỡi", "rưởi"}
_PUNCT = ".,!?;:…\"'()"
# Gợi ý từ vựng (Hồ sơ mục 14.4): Whisper nhận đoạn gợi ý tối đa nửa ngữ cảnh decoder (224 token)
VOCAB_MAX_TOKENS = 200
_VOCAB_KEYS = {"name", "from_name", "members", "location", "artist", "title", "provider", "to", "from"}

_model = None
_processor = None
_qwen3 = False  # mô hình nạp vào là Qwen3-ASR (biết sau khi đọc config.json)


def _load():
    """Nạp mô hình một lần cho cả lượt chạy."""
    global _model, _processor, _qwen3
    if _model is None:
        set_seed(SEED)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if CT2:
            from faster_whisper import WhisperModel

            _model = WhisperModel(MODEL, device=device, compute_type=CT2_COMPUTE if device == "cuda" else "int8",
                                  local_files_only=True)
            return _model, None
        dtype = getattr(torch, DTYPE) if device == "cuda" else torch.float32
        _qwen3 = AutoConfig.from_pretrained(MODEL, local_files_only=True).model_type == "qwen3_asr"
        if _qwen3:
            from transformers import AutoModelForMultimodalLM, AutoProcessor

            _processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
            _model = AutoModelForMultimodalLM.from_pretrained(MODEL, dtype=dtype, local_files_only=True)
        else:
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


def _split_long(audio: np.ndarray) -> list[np.ndarray]:
    """Cắt audio dài hơn 30 giây thành các đoạn 10–30 giây, mỗi nhát cắt ở giữa quãng 0,3 giây lặng nhất trong khoảng cho phép.
    Long-form theo timestamp của Whisper bỏ sót cả câu ở giữa file (thử 12/11 với audio train ghép dài 127 giây: mất 2 câu,
    WER 18,5%), nên mỗi đoạn được nhận dạng như một file ngắn rồi nối lại. Tất định: chỉ dùng numpy, bằng nhau thì lấy chỗ sớm nhất."""
    pieces, start = [], 0
    while len(audio) - start > MAX_SHORTFORM:
        lo, hi = start + MIN_PIECE, min(start + MAX_SHORTFORM, len(audio) - MIN_TAIL)
        n = (hi - lo) // SPLIT_FRAME
        energy = np.square(audio[lo:lo + n * SPLIT_FRAME].astype(np.float64)).reshape(n, SPLIT_FRAME).mean(axis=1)
        quiet = np.convolve(energy, np.ones(SPLIT_QUIET_FRAMES), mode="valid")
        cut = lo + (int(np.argmin(quiet)) + SPLIT_QUIET_FRAMES // 2) * SPLIT_FRAME
        pieces.append(audio[start:cut])
        start = cut
    pieces.append(audio[start:])
    return pieces


@torch.inference_mode()
def _generate(model, processor, audios: list[np.ndarray], long_form: bool, prompt_ids=None) -> list[str]:
    # long_form=True (không cắt ở 30 giây, Whisper đi theo timestamp) không còn được transcribe dùng: xem _split_long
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
            prompt_ids=prompt_ids,
        )
    # skip_special_tokens cũng bỏ phần gợi ý (<|startofprev|> ...) ở đầu chuỗi sinh ra
    return [text.strip() for text in processor.batch_decode(ids, skip_special_tokens=True)]


def _collect(obj, out: list, key: str = "") -> None:
    """Chuỗi nằm dưới các khóa tên người / địa điểm / tiêu đề trong tool_results (kể cả danh sách như members),
    theo thứ tự gặp; bỏ email và chuỗi phần lớn là chữ số (số điện thoại, mã)."""
    if isinstance(obj, dict):
        for k, value in obj.items():
            _collect(value, out, k)
    elif isinstance(obj, list):
        for value in obj:
            _collect(value, out, key)
    elif isinstance(obj, str) and key in _VOCAB_KEYS and "@" not in obj and sum(c.isdigit() for c in obj) * 2 < len(obj):
        out.append(obj)


def build_vocab(context: dict, history: list[dict], catalog: dict | None = None) -> list[str]:
    """Từ gợi ý cho ASR, chỉ lấy từ input của mẫu (không đọc <split>_environment/, luật 1): tên người dùng; tên người,
    địa điểm, tiêu đề trong tool_results của lịch sử (lượt gần nhất trước); địa chỉ và thành phố trong hồ sơ; tên app
    đã cài (name_vi trong catalog của split) nếu truyền catalog. Thứ tự là độ ưu tiên khi phải cắt cho vừa VOCAB_MAX_TOKENS."""
    profile = context.get("user_profile") or {}
    out = [profile.get("name")]
    for turn in reversed(history):
        _collect(turn.get("tool_results"), out)
    out += [profile.get(k) for k in ("home_address", "work_address", "city")]
    if catalog:
        names = {a["id"]: a.get("name_vi") for a in catalog.get("apps", [])}
        out += [names.get(app) for app in context.get("installed_apps") or {}]
    return list(dict.fromkeys(s.strip() for s in out if isinstance(s, str) and s.strip()))


@torch.inference_mode()
def _generate_qwen3(model, processor, audios: list[np.ndarray]) -> list[str]:
    # Ép tiếng Việt (prefill "language Vietnamese<asr_text>"); processor pad bên trái, tự xử lý audio dài hơn 30 giây.
    # Greedy (luật 10): do_sample=False, num_beams=1
    inputs = processor.apply_transcription_request(audio=audios, language=["vi"] * len(audios))
    inputs = inputs.to(model.device, model.dtype)
    ids = model.generate(**inputs, do_sample=False, num_beams=1)
    texts = processor.decode(ids[:, inputs["input_ids"].shape[1]:], return_format="transcription_only")
    return [t.strip() for t in texts]


def _generate_ct2(model, audio: np.ndarray) -> str:
    # Greedy một lượt: beam 1, một giá trị temperature, tắt các ngưỡng kích hoạt dãy dự phòng (luật 10);
    # không VAD, không nối ngữ cảnh đoạn trước; audio dài hơn 30 giây faster-whisper tự chia đoạn
    segments, _ = model.transcribe(
        audio,
        language="vi",
        task="transcribe",
        beam_size=1,
        best_of=1,
        temperature=0.0,
        compression_ratio_threshold=None,
        log_prob_threshold=None,
        no_speech_threshold=None,
        condition_on_previous_text=False,
        without_timestamps=True,
        vad_filter=False,
    )
    return "".join(s.text for s in segments).strip()


def _under_1000(ws: list[str]) -> int | None:
    """Giá trị một cụm số dưới 1000 ("hai trăm lẻ năm", "bốn mươi lăm", nói tắt "chín lăm"); None nếu không chắc."""
    d = [_DIGIT.get(w) for w in ws]
    n, i = 0, 0
    if len(ws) >= 2 and ws[1] == "trăm" and d[0] is not None and ws[0] not in _AFTER_DIGIT_ONLY:
        n, i = 100 * d[0], 2
    rest, rd = ws[i:], d[i:]
    if not rest:
        return n if i else None
    if rest[0] in ("lẻ", "linh"):
        return n + rd[1] if i and len(rest) == 2 and rd[1] else None
    if rest[0] == "mười":
        if len(rest) == 1:
            return n + 10
        return n + 10 + rd[1] if len(rest) == 2 and rd[1] is not None else None
    if len(rest) >= 2 and rest[1] == "mươi" and rd[0] is not None and rd[0] > 1 and rest[0] not in _AFTER_DIGIT_ONLY:
        if len(rest) == 2:
            return n + 10 * rd[0]
        return n + 10 * rd[0] + rd[2] if len(rest) == 3 and rd[2] is not None else None
    if i or rest[0] in _AFTER_DIGIT_ONLY or rd[0] is None:  # "hai trăm năm" (205 hay 250?) để nguyên
        return None
    if len(rest) == 1:
        return rd[0]
    if len(rest) == 2 and rd[0] and rd[1] is not None:  # nói tắt: "chín lăm" = 95, "hai sáu độ" = 26
        return 10 * rd[0] + rd[1]
    return None


def _wrap(toks: list[str], a: int, b: int, s: str) -> str:
    """Thay toks[a:b] bằng s, giữ dấu câu dính ở đầu và cuối cụm."""
    first, last = toks[a], toks[b - 1]
    return first[: len(first) - len(first.lstrip(_PUNCT))] + s + last[len(last.rstrip(_PUNCT)):]


def _segment(toks: list[str], cores: list[str], a: int, b: int) -> list[str]:
    out = []
    while a < b and (cores[a] in _AFTER_DIGIT_ONLY or cores[a] in ("lẻ", "linh", "mươi")):
        out.append(toks[a])  # "thứ tư", "ngày mốt", "tiền lẻ": không mở đầu một số
        a += 1
    if a == b:
        return out
    seg = cores[a:b]
    value = _under_1000(seg)
    open_end = b < len(toks) and toks[b - 1].rstrip(_PUNCT) == toks[b - 1]
    f = cores[b] if open_end else ""
    f2 = cores[b + 1] if open_end and b + 1 < len(toks) else ""
    percent = f == "phần" and f2 == "trăm"
    if any(w in _STRUCT for w in seg):
        convert = not (seg[-1] == "trăm" and f in ("rưỡi", "rưởi"))  # "một trăm rưỡi" để nguyên
    elif len(seg) == 2:  # "hai ba ngày" là khoảng 2–3 ngày, chỉ đổi khi chắc là một số
        convert = seg[1] in _AFTER_DIGIT_ONLY or f == "độ" or percent
    else:
        convert = f in _SCALE or f in _UNIT or percent
    if value is None or not convert:
        return out + toks[a:b]
    return out + [_wrap(toks, a, b, str(value))]


def normalize_numbers(text: str) -> str:
    """Đổi số đọc bằng chữ sang chữ số, giữ nguyên đơn vị như câu gốc của train hay viết:
    "năm trăm nghìn" -> "500 nghìn", "hai triệu năm trăm nghìn" -> "2 triệu 500 nghìn",
    "tám giờ kém mười lăm" -> "8 giờ kém 15", "bốn lăm phút" -> "45 phút", "sáu rưỡi" -> "6 rưỡi".
    Chỉ đổi khi chắc là số: cụm có mười/mươi/trăm/lẻ, số nói tắt có mốt/tư/lăm, hoặc một chữ số đứng trước
    nghìn/triệu/tỷ, giờ/phút/giây/độ/rưỡi, phần trăm. "ba" (bố), "năm nay", "một chút", "thứ tư" giữ nguyên.
    Dãy từ 7 chữ số trở lên (số điện thoại đọc từng số) ghép thành một số. Luật viết tay, không học từ dữ liệu test."""
    toks = text.split()
    cores = [t.strip(_PUNCT).lower() for t in toks]
    is_num = [c in _DIGIT or c in _STRUCT for c in cores]
    out, i = [], 0
    while i < len(toks):
        if not is_num[i]:
            out.append(toks[i])
            i += 1
            continue
        j = i + 1  # cụm từ số liên tiếp, dừng sau từ có dấu câu
        while j < len(toks) and is_num[j] and toks[j - 1].rstrip(_PUNCT) == toks[j - 1]:
            j += 1
        if j - i >= 7 and all(cores[k] in _DIGIT for k in range(i, j)):
            out.append(_wrap(toks, i, j, "".join(str(_DIGIT[cores[k]]) for k in range(i, j))))
        else:
            k = i
            for m in range(i, j + 1):  # "không" là phủ định nên tách cụm tại đó và giữ nguyên
                if m == j or cores[m] == "không":
                    out += _segment(toks, cores, k, m)
                    if m < j:
                        out.append(toks[m])
                    k = m + 1
        i = j
    return " ".join(out)


def transcribe(paths: list[str], vocab: list[str] | None = None) -> list[str]:
    """vocab: từ gợi ý (vd. build_vocab(context, history, catalog)) đưa vào Whisper qua prompt_ids, cắt còn
    VOCAB_MAX_TOKENS token. Không truyền thì chạy như cũ. Hiện chỉ dùng cho Whisper qua Transformers."""
    if not paths:
        return []
    model, processor = _load()
    audios = [_read(p) for p in paths]
    prompt_ids = None
    if vocab and not (CT2 or _qwen3):
        prompt_ids = processor.get_prompt_ids(", ".join(vocab), return_tensors="pt")[: 1 + VOCAB_MAX_TOKENS]
        prompt_ids = prompt_ids.to(model.device)
    if CT2 or _qwen3:
        if CT2:
            texts = [_generate_ct2(model, a) for a in audios]
        else:
            texts = []
            for start in range(0, len(audios), BATCH_SIZE):
                texts += _generate_qwen3(model, processor, audios[start:start + BATCH_SIZE])
        return [normalize_numbers(t) for t in texts] if NORMALIZE else texts
    texts = [""] * len(paths)
    # File dài tới 30 giây: chạy theo lô như trước, thứ tự và thành phần lô không đổi
    group = [i for i, a in enumerate(audios) if len(a) <= MAX_SHORTFORM]
    for start in range(0, len(group), BATCH_SIZE):
        batch = group[start:start + BATCH_SIZE]
        for i, text in zip(batch, _generate(model, processor, [audios[i] for i in batch], False, prompt_ids)):
            texts[i] = text
    # File dài hơn 30 giây: cắt ở chỗ lặng, nhận dạng từng đoạn như file ngắn rồi nối lại
    for i, audio in enumerate(audios):
        if len(audio) > MAX_SHORTFORM:
            pieces, parts = _split_long(audio), []
            for start in range(0, len(pieces), BATCH_SIZE):
                parts += _generate(model, processor, pieces[start:start + BATCH_SIZE], False, prompt_ids)
            texts[i] = " ".join(part for part in parts if part)
    return [normalize_numbers(t) for t in texts] if NORMALIZE else texts
