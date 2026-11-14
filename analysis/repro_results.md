# Kết quả analysis/repro_check.py

Việc ngày 14/11 (CAP_NHAT 13/11 tối): tìm vì sao 5 mẫu val (`train_0267`, `train_0996`, `train_1049`, `train_1144`, `train_1146`) cho kết quả khác nhau giữa ba lượt chạy image `lifemate:v3` trên RTX 5090. Chỉ đo, không sửa code suy luận.

**Kết luận:** trên Kaggle T4, ASR và cả pipeline lặp lại 300/300 mẫu. Cả 5 mẫu lệch trên RTX 5090 đều có một token mà hai lựa chọn đứng đầu gần bằng nhau, nằm đúng ở tham số bị lệch. ASR, prefix cache và hạn giờ không phải nguyên nhân trên T4.

Cách đo: Kaggle T4 (fp16), 300 mẫu val (`analysis/splits/val_ids.txt`), hạn 300 s, `LIFEMATE_ASR_BATCH=4`, `VLLM_USE_FLASHINFER_SAMPLER=0`, ASR `mattmoon31/zac2026-asr-phowhisper-medium-lora`, LLM `phonlm/zac2026-agent-qwen3-4b-sft-v1`. Kernel `phonlm/lifemate-t4-repro` (asr1, asr2, pipe1, pipe2; mỗi lượt một tiến trình) và `phonlm/lifemate-t4-repro-probe` (`--phases probe`), chạy ở commit `2578dba` (cùng nội dung với commit `e12cfcb` của nhánh sau khi rebase lên `main`). Chi tiết từng lượt: docstring của `analysis/repro_check.py`.

## Bảng 1 — so các lượt chạy (300 mẫu val)

| So sánh | Mẫu khác | Ghi chú | Nguồn |
|---|---|---|---|
| ASR T4 lượt 1 với lượt 2 (hai tiến trình) | 0 | transcript giống hệt | `--report` |
| ASR chạy riêng với ASR trong pipeline (GPU có thêm vLLM) | 0 | transcript giống hệt | `--report` |
| Pipeline T4 lượt 1 với lượt 2 (hai tiến trình) | 0 | `tool_calls` và `state_hash` giống hệt; cả 857 lượt sinh cùng đầu ra và cùng số token lấy từ prefix cache; 0 mẫu bị giới hạn theo giờ | `--report` |
| Pipeline T4 với lượt có `logprobs=2` | 0 | bật logprobs không đổi kết quả | `--report` |
| RTX 5090: val1 / val2 / notebook với nhau | 1–5 | 5 mẫu ở đầu file | CAP_NHAT 13/11 (tối) |
| T4 với RTX 5090 val2 | 2 | `train_0777`, `train_1335`: khác ổn định giữa hai loại GPU | CAP_NHAT 14/11 (sáng) |

Hai dòng cuối do Trí so trên máy Trí (`outputs/rental/`, không có trong git); bốn dòng đầu lập lại được bằng lệnh `--report` ở cuối file.

Điểm val của cả ba lượt pipeline trên T4 (pipe1, pipe2, probe): **50,86** (`analysis/scorer.py`), bằng điểm RTX 5090 lượt 1 và 2. Thời gian mỗi mẫu trên T4: trung bình 16,7 s, chậm nhất 48,2 s (hạn 300 s nên không mẫu nào dừng vì giờ).

## Bảng 2 — token sát nút ở 5 mẫu lệch trên RTX 5090 (lượt probe trên T4)

"Chênh" là logprob của token được chọn trừ logprob của token đứng thứ hai. "Lượt sinh" đếm từ 1.

| Mẫu | Lượt sinh | Token được chọn / đứng thứ hai | Chênh | Vị trí trong lời gọi | Khớp chỗ lệch trên RTX 5090 |
|---|---|---|---|---|---|
| `train_0267` | 4 | `2` / `1` | 0,0156 | `banking.transfer`, `beneficiary_id` (`ben_02`) | lời gọi thứ 4, khác `beneficiary_id` |
| `train_0996` | 1 | `c` / `C` | 0,0156 | `home_security.get_camera`, `location` (`cổng nhà`) | lời gọi đầu tiên, khác `location` |
| `train_1049` | 2 | `7` / `5` | 0,0312 | `bike_rental.reserve` thứ hai, `bike_id` (`bike_730`) | lời gọi thứ 3, khác `bike_id` |
| `train_1144` | 3 | `EUR` / `USD` | 0,0156 | `exchange_rate.get_rate`, `from_currency` | lời gọi thứ 3, khác `from_currency` |
| `train_1146` | 2 | `location` / `end` | 0,0469 | `calendar.create_event`, tên tham số sau `start` | lời gọi thứ 3, khác `location` và `end` |

Ở `train_1049` và `train_1146`, lượt sinh thứ 2 chứa hai lời gọi, nên token sát nút nằm ở lời gọi thứ 3 của mẫu.

## Số mẫu có token sát nút (300 mẫu val)

| Chênh nhỏ nhất của mẫu dưới | 0,02 | 0,05 | 0,1 | 0,25 | 0,5 | 1,0 |
|---|---|---|---|---|---|---|
| Số mẫu | 11 | 25 | 41 | 75 | 121 | 167 |

- Mọi giá trị chênh ghi được (831 token có chênh dưới 2,0) đều là bội của 1/128, tức logit ở fp16 chỉ có các bước cỡ 1/128–1/64 ở vùng giá trị này. Chênh 0,0156 = 1/64, 0,0312 = 2/64, 0,0469 = 3/64: ở 5 mẫu trên, hai token chỉ cách nhau 1–3 bước làm tròn của fp16. Đây là cách hiểu của Phong từ số đo, chưa kiểm bằng cách đọc logit trực tiếp.
- 4 mẫu có hai token đứng đầu **bằng nhau tuyệt đối** (chênh 0): `train_0469` (` vào` / ` lúc` trong `content` của `notes.create`), `train_1094` (`."` / `"}}` trong `content` của `chat_ott.send_message`), `train_1646` (`Vi` / `Viet` trong `program` của `loyalty.get_points`), `train_1679` (` tr` / ` nhà` trong `content` của `notes.append`). Bốn mẫu này không nằm trong 5 mẫu lệch trên RTX 5090, và trên T4 ba lượt vẫn chọn cùng một token.
- 7 mẫu còn lại dưới 0,02 (chênh 0,0156): `train_0087`, `train_0267`, `train_0773`, `train_0973`, `train_0996`, `train_1144`, `train_1587`.

## Đã loại trừ và chưa kiểm được

- **Đã loại trừ trên T4:** ASR (transcript giống hệt giữa hai tiến trình, và giữa lúc chạy riêng với lúc chạy chung GPU với vLLM); prefix cache (857/857 lượt sinh cùng số token cache giữa hai lượt); hạn giờ (0 mẫu bị giới hạn theo giờ ở hạn 300 s); việc bật logprobs.
- **Chưa kiểm được:** vì sao RTX 5090 cho kết quả khác giữa các lượt còn T4 thì không. Việc này cần thuê lại RTX 5090; trên T4 không tái hiện được. Giả thuyết còn lại: sai số tính toán giữa các lượt chạy trên RTX 5090 đủ đổi lựa chọn ở token cách nhau 1–3 bước fp16.

## Nguyên văn đầu ra `--report`

Lệnh (sau khi chép `probe.*` từ `outputs/kaggle/lifemate-t4-repro-probe/` sang `outputs/kaggle/lifemate-t4-repro/`):

    uv run python analysis/repro_check.py --report outputs/kaggle/lifemate-t4-repro

```
asr1_vs_asr2: 0/300 mẫu khác transcript []; trong 5 mẫu đích: []
asr1_vs_pipe1_transcripts: 0/300 mẫu khác transcript []; trong 5 mẫu đích: []
pipe1_vs_pipe2: 0/300 mẫu khác tool_calls/state_hash []; khác transcript 0; mẫu có lượt sinh khác 0; lượt sinh khác số token cache 0/857 (0 mẫu); mẫu bị giới hạn theo giờ 0
pipe1_vs_probe: 0/300 mẫu khác tool_calls/state_hash []; khác transcript 0; mẫu có lượt sinh khác 0; lượt sinh khác số token cache 0/857 (0 mẫu); mẫu bị giới hạn theo giờ 0
probe: số mẫu có token sát nhau (top1 - top2 dưới ngưỡng): {'0.02': 11, '0.05': 25, '0.1': 41, '0.25': 75, '0.5': 121, '1.0': 167}
  train_0267: lượt 3 token 33 '2'/'1' 0.0156; lượt 3 token 22 '1'/'2' 1.6094
  train_0996: lượt 0 token 18 'c'/'C' 0.0156; lượt 3 token 27 'X'/'Min' 0.2031; lượt 0 token 14 ' {"'/' {}' 1.2813; lượt 3 token 34 '"}}\n'/' em' 1.3906; lượt 0 token 21 ' nhà'/'"}}\n' 1.5938
  train_1049: lượt 1 token 48 '7'/'5' 0.0312; lượt 0 token 16 ' {"'/' {}' 0.1562; lượt 1 token 21 '2'/'7' 1.5
  train_1144: lượt 2 token 19 'EUR'/'USD' 0.0156; lượt 0 token 8 '.get'/'.convert' 0.2812; lượt 4 token 25 '+'/' +' 0.9375; lượt 1 token 26 'USD'/'V' 1.3437; lượt 2 token 26 'V'/'USD' 1.5625
  train_1146: lượt 1 token 83 'location'/'end' 0.0469; lượt 1 token 81 '",'/'"}}\n' 0.1562; lượt 1 token 28 '\n'/'<|im_end|>' 0.3906; lượt 1 token 24 '9'/'4' 0.4219; lượt 0 token 6 'home'/'calendar' 0.625; lượt 1 token 65 '5'/'4' 0.7188
```

Trong đầu ra này, "lượt" và "token" đếm từ 0.
