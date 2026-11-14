# Cập nhật cho Huy và Phong

File này ghi những thay đổi của kế hoạch và repo, mục mới nhất ở trên cùng. Claude của Huy và Phong đọc file này trước tiên mỗi phiên (`git fetch -q origin && git show origin/main:docs/CAP_NHAT.md`), rồi mới đọc chi tiết trong `docs/Ho-so-chien-luoc.md` và `docs/HUONG_DAN_NOP_CODE.md`. 11 luật trong `CLAUDE.md` luôn đứng trên mọi gợi ý ở đây.

## 14/11/2026 (sáng) — nguyên nhân kết quả chưa lặp lại: token sát nút trên RTX 5090; giữ nguyên image `v3`

Kernel của Phong (`phonlm/lifemate-t4-repro`, `phonlm/lifemate-t4-repro-probe`, commit `2578dba`, Kaggle T4, hạn 300 s, `LIFEMATE_ASR_BATCH=4`, `VLLM_USE_FLASHINFER_SAMPLER=0`). Claude bên Trí tải kết quả và so với ba lượt trên RTX 5090 ngày 13/11.

| So sánh (300 mẫu val) | Mẫu khác | Ghi chú |
|---|---|---|
| ASR T4 lượt 1 với lượt 2 (hai tiến trình) | 0 | transcript giống hệt |
| Pipeline T4 lượt 1 với lượt 2 (hai tiến trình) | 0 | cả 857 lượt sinh cùng số token lấy từ prefix cache |
| Pipeline T4 với lượt có `logprobs` | 0 | bật logprobs không đổi kết quả |
| RTX 5090: val1 / val2 / notebook với nhau | 1–5 | 5 mẫu trong mục 13/11 (tối) |
| T4 với RTX 5090 val2 | 2 | `train_0777`, `train_1335`: khác ổn định giữa hai loại GPU |

- **Điểm T4 cả ba lượt: 50,86**, bằng điểm RTX 5090 lượt 1 và 2.
- **Nguyên nhân:** cả 5 mẫu lệch trên RTX 5090 đều có một token mà hai lựa chọn đầu gần bằng nhau, đúng ở tham số bị lệch (chênh logprob 0,016–0,047): `train_0267` '2'/'1' ở `beneficiary_id`; `train_0996` 'c'/'C' ở `location`; `train_1049` '7'/'5' ở `bike_id`; `train_1144` 'EUR'/'USD' ở `from_currency`; `train_1146` 'location'/'end'. Trên RTX 5090, sai số tính toán nhỏ giữa các lượt chạy đủ đổi lựa chọn ở những token này; trên T4 thì không. ASR và hạn giờ không liên quan.
- **Quy mô:** 11/300 mẫu có token chênh dưới 0,02; 25/300 dưới 0,05. Mỗi lượt chạy trên máy chấm có thể đổi vài mẫu, điểm lệch khoảng ±0,1.
- **Quyết định (Trí chốt 14/11): giữ nguyên image `lifemate:v3`** làm bản nộp ngày 16/11, không dùng lượt Test Solution 15/11. Lý do: ảnh hưởng nhỏ hơn mức nhiễu; BTC đã nói nếu chạy lại ra khác thì lấy trung bình 5 lần; một cách sửa (vd. chế độ tất định của vLLM) chỉ kiểm được bằng cách thuê lại RTX 5090, và có thể đổi tốc độ hay điểm của image đã qua Test Solution. Hệ quả còn lại: trường `time` (chỉ dùng khi bằng điểm) có thể không được BTC dùng nếu điểm của notebook lệch `predict.sh`.

### Việc đổi theo

- **Phong:** xong. PR #16 đã gộp (`analysis/repro_check.py`, `analysis/repro_results.md`). Phong thêm hai chi tiết: mọi giá trị chênh đều là bội của 1/128, nên ở 5 mẫu lệch hai token chỉ cách nhau 1–3 bước làm tròn fp16; và 4 mẫu có hai token bằng nhau tuyệt đối (`train_0469`, `train_1094`, `train_1646`, `train_1679`) nhưng trên T4 vẫn ổn định.
- **Huy:** không đổi; kiểm image `v3` (mục 13/11 sáng).

## 13/11/2026 (tối) — việc của Phong ngày 14/11: tìm nguyên nhân kết quả chưa lặp lại

Đọc mục 13/11 (chiều) ngay dưới trước. Bối cảnh: image `lifemate:v3` đã qua Test Solution và sẽ nộp ngày 16/11. **Việc này chỉ tìm nguyên nhân, không sửa code suy luận, không đổi image.** Nếu tìm ra cách sửa chắc chắn và rất nhỏ thì báo Trí; Trí quyết có build lại và dùng lượt Test Solution 15/11 hay không.

### Đã biết (ba lượt val trên RTX 5090, cùng image, cùng thứ tự mẫu)

| Mẫu | Lượt 1 so với lượt 2 và notebook | Khác ở đâu |
|---|---|---|
| `train_0267` | khác (lượt 2 = notebook) | lời gọi thứ 4: cùng tool, khác `beneficiary_id`; sau đó lượt 1 gọi thêm 2 lời |
| `train_0996` | khác (lượt 2 = notebook) | lời gọi đầu tiên: cùng tool, khác `location`; `state_hash` vẫn giống |
| `train_1049` | khác (lượt 2 = notebook) | lời gọi thứ 3: cùng tool, khác `bike_id` |
| `train_1144` | khác (lượt 2 = notebook) | lời gọi thứ 3: cùng tool, khác `from_currency`; lượt 2 gọi thêm 1 lời |
| `train_1146` | lượt 1 = lượt 2, notebook khác | lời gọi thứ 3: khác `location` và `end`; `state_hash` vẫn giống |

- Mọi chỗ khác đều là **giá trị tham số**, không phải tên tool. Thời gian mỗi mẫu 1–2 giây, nên không liên quan hạn giờ.
- Lượt 2 và notebook trùng nhau ở 4/5 mẫu; lượt 1 là lượt lệch. Ba lượt là ba container riêng, không dùng chung cache.
- Trên T4 ngày 1/11 (SFT v0), 100/100 mẫu trùng nhau giữa hai lần chạy.
- Chưa biết khác nhau bắt đầu từ transcript ASR hay từ lượt sinh của LLM. Máy thuê đã trả nên chưa kiểm được.

### Việc cần làm (Kaggle T4, không cần GPU thuê)

1. **Tách ASR khỏi LLM.** Chạy `lifemate.asr.transcribe` trên 300 mẫu val hai lần, ở hai tiến trình riêng, đúng cách `predict.py` gọi (audio lịch sử và lượt cuối một lần, lô 4). So transcript từng mẫu, nhất là 5 mẫu trên. Nếu ASR đã khác thì nguyên nhân ở ASR (fp16, cách ghép lô).
2. **Nếu ASR giống hệt:** chạy `scripts/predict.py` trên val hai lần trong hai tiến trình riêng, giữ `agent.TRACE` của từng mẫu (như `analysis/eval_agent_gold.py`). Với mẫu khác nhau, tìm lượt sinh đầu tiên có đầu ra khác, và so `cached` (số token lấy từ prefix cache) của lượt đó giữa hai lần. Giả thuyết cần kiểm: prefix cache trúng nhiều hay ít làm prefill chia khúc khác nhau, sai số fp16 đủ đổi một token khi hai lựa chọn sát nhau.
3. **Nếu T4 không tái hiện được** (hai lần trùng 300/300): ghi rõ như vậy. Khi đó khác biệt chỉ xuất hiện trên RTX 5090, và kết luận dừng ở các giả thuyết kèm cách kiểm nếu thuê lại GPU.
4. **Báo Trí trước 20:00 ngày 14/11:** nguyên nhân (hoặc mức đã loại trừ được), số mẫu bị ảnh hưởng, và có cách sửa nhỏ nào không (vd. một tham số của vLLM). Không mở PR sửa code suy luận khi Trí chưa đồng ý; script đo đặt trong `analysis/` thì mở PR bình thường.

Chỉ dùng train và val (luật 4). Kết quả ba lượt trên RTX 5090 nằm ở máy Trí (`outputs/rental/`), không có trong git; cần file nào thì nhắn Trí.

## 13/11/2026 (chiều) — chạy image `lifemate:v3` trên RTX 5090 thuê: val 50,86, khoảng 1 giây mỗi mẫu

Máy thuê Vast.ai (máy ảo Ubuntu 22.04, 1 RTX 5090 32 GB, driver 580.95.05). Máy tải đúng file `lifemate_v3_1311.tar.gz` từ link Drive (MD5 khớp), `docker load`, rồi chạy như BTC: `--network none`, một GPU, `/bin/bash /code/predict.sh`, hạn 25 s mặc định. Script: `scripts/rental/`. Log và kết quả: `outputs/rental/201.188.68.110/` trên máy Trí.

| Lượt | Mẫu | Điểm | TB / p95 / chậm nhất (s) | Vượt 25 s | Lỗi |
|---|---|---|---|---|---|
| val lượt 1 (`predict.sh`) | 300 | **50,86** | 0,99 / 1,72 / 3,12 | 0 | 0 |
| val lượt 2 (`predict.sh`) | 300 | 50,86 | 0,99 / 1,70 / 3,11 | 0 | 0 |
| val bằng `predict_notebook.ipynb` | 300 | 50,75 | 0,99 / 1,71 / 3,12 | 0 | 0 |
| public test | 634 | (không chấm được) | 1,01 / 1,88 / 3,00 | 0 | 0 |

- **Điểm val ở hạn 25 s trên RTX 5090 bằng đúng điểm ở hạn 75 s trên T4 (50,86).** Trên T4 ở 25 s chỉ được 44,18. Hạn giờ không còn ràng buộc trên máy chấm.
- **Tốc độ đo trong warmup:** prefill 8.192 token mất 0,4 s (T4: khoảng 29 s); sinh 134–154 token/giây (T4: 12–19). Nạp mô hình 101–102 s.
- **Public test:** 625/634 mẫu giống hệt file nộp lần 4 (T4, 75 s, public 45,65).
- **Chưa tất định hoàn toàn:** hai lượt val khác nhau ở 4/300 mẫu (`train_0267`, `train_0996`, `train_1049`, `train_1144`), notebook khác lượt 1 ở 5 mẫu (thêm `train_1146`, chỉ khác `state_hash`). Không mẫu nào gần hạn giờ, nên nguyên nhân không phải thời gian; chưa biết do ASR hay LLM. Điểm lệch tối đa 0,11. BTC nói nếu chạy lại ra khác thì lấy trung bình 5 lần, và chỉ dùng trường `time` khi điểm của `jupyter_submission.jsonl` bằng `submission.jsonl`. Trên T4 ngày 1/11, 100/100 mẫu trùng nhau.
- **Bài thử nhiều app trên RTX 5090, hạn 25 s** (20 mẫu mỗi mức): gốc 62,33; 25 app 64,95; 34 app 42,33; 40 app 39,08; 46 app 35,08. Không bản nào dừng vì giờ, không lỗi. Khớp bảng 120 s trên T4: giới hạn ở mức 34 app trở lên là do prompt dài, không do tốc độ. Không cần `phong/trim-by-time`.
- **Bài thử ASR trong image:** 19 ca, không ca nào lỗi.

### Việc đổi theo

- **Phong:** xem 4–5 mẫu không tất định ở trên (kết quả hai lượt trong `outputs/rental/…/result/val1.jsonl`, `val2.jsonl`; Trí gửi nếu cần). Mục tiêu: biết khác nhau bắt đầu từ transcript ASR hay từ lượt sinh của LLM. Chỉ tìm nguyên nhân, chưa sửa; image `v3` đã qua Test Solution và đổi gì cũng phải thử lại.
- **Huy:** không đổi; kiểm image `v3` theo checksum ở mục dưới.

## 13/11/2026 (sáng) — hướng dẫn Docker của BTC: image đóng gói lại thành `lifemate:v3`, đang chờ Test Solution

**Checksum ở mục dưới (image `v2`) không còn dùng.** Image định nộp hiện tại là `lifemate:v3`.

- **Lượt Test Solution đầu (1:11 ngày 13/11, image `v2`) lỗi ở bước kiểm tra image:** `/code/predict.sh not found`. Link Drive, tải file và MD5 đều qua. Lỗi trước khi chạy giải pháp nên lượt được trả lại.
- **BTC có tài liệu `Docker_Guide_ZAC2026_LifeMate.pdf`** (Portal → LifeMate → Overview → Submission Guidance → Docker Guide). Đội chưa đọc tài liệu này trước 13/11. Các yêu cầu chính:
  - Code ở `/code`. BTC chạy `docker run --gpus '"device=0"' -v <dữ liệu>:/data:ro -v <kết quả>:/result <image> /bin/bash /code/predict.sh`, không có mạng.
  - Dữ liệu ở `/data/private_test/…`; kết quả ở `/result/submission.jsonl` (code tự tạo `/result`), mỗi dòng có thêm `time` = mili giây của mẫu, tính từ trước khi tạo ToolEnv và đọc audio. In thời gian nạp mô hình và thời gian dự đoán ra stdout.
  - `/code/start_jupyter.sh` (JupyterLab cổng 9777, mật khẩu `zac2026`) và `/code/predict_notebook.ipynb`: BTC chạy mọi ô để đo thời gian, notebook ghi `/result/jupyter_submission.jsonl`. Điểm của file này phải bằng `submission.jsonl` thì BTC mới dùng trường `time`.
  - `/code/training_code/` chứa mã nguồn và dữ liệu train kèm README. Mô hình gốc không được nằm trong image (chỉ bản đã fine-tune).
  - Máy chấm: 1 RTX 5090 32 GB, driver 595.58.03, CUDA 13.2. Base image phải có CUDA không cao hơn 13.2; ví dụ của BTC là `nvidia/cuda:13.2.0-devel-ubuntu22.04`.
- **Đã sửa (`a188a4a`, tag `image-v3`):**
  - Dockerfile chuyển sang `/code`; thêm `predict.sh`, `start_jupyter.sh`, `predict_notebook.ipynb`, `training_code/` (README và liên kết tới `training/`, `analysis/`, `training_data/`).
  - `scripts/predict.py` tách thành `setup` / `warm` / `predict_one` / `run`, thêm trường `time`, mặc định ghi `/result/submission.jsonl`. Notebook dùng lại đúng các hàm này. `lifemate/agent.py` và `lifemate/asr.py` không đổi.
  - Thêm `jupyterlab` 4.6.4 vào nhóm `infer`. `uv.lock` khóa lại với mốc phát hành trước 25/10/2026 (luật 6): 33 gói mới, và 6 gói phụ hạ một bậc (`cachetools`, `ctranslate2`, `grpcio`, `nvidia-ml-py`, `nvitop`, `sse-starlette`).
- **Kiểm trong `lifemate:v3`** (image ID `a2e131a12632`, `--network none`, RTX 5070, mô hình thu nhỏ): `predict.sh` thoát 0 và có `time`; notebook chạy hết, ra cùng kết quả với `predict.sh`; LLM hỏng thì thoát 1; JupyterLab khởi động; ba bài test, `build_sft.py` (`0cc6e2bc…`) và `test_asr_edge.py` đều đạt. Mô hình 4B thật chưa chạy trong image.
- **File đã gửi Test Solution sáng 13/11:** `lifemate_v3_1311.tar.gz`, 14.716.039.906 byte, MD5 `e08ba857257dd63d8500cfb34f11b2dc`, SHA-256 `36f1e41f8b2974c275a160ca30ea11630a218a76d8d8ed70e6a8b7bbdf251a75`. 
- **Kết quả: “Test passed. Your solution runs correctly”** (xong 9:15 ngày 13/11, Test time 9 phút, MD5 `e08ba857…`). Bản này thoát mã 1 nếu LLM không nạp được, nên “passed” nghĩa là ASR và mô hình 4B đã nạp và chạy trên máy BTC, với base image hiện tại. BTC không cho điểm, số mẫu hay thời gian từng mẫu. **Đây là file ứng viên để nộp ngày 16/11: không build hay nén lại nếu không có lý do; đổi gì cũng phải qua một lượt Test Solution mới (còn lượt 14 và 15/11).**
- **Chưa quyết:** image dùng base `python:3.11-slim` với thư viện CUDA 12.9 cài bằng pip, không phải base `nvidia/cuda`. Nếu Test Solution chạy được thì giữ; nếu BTC bắt buộc base của họ thì phải build lại.

### Việc đổi theo

- **Huy:** khi kiểm image, dùng file và checksum `v3` ở trên. Lệnh chạy thử trong image giờ là `/bin/bash /code/predict.sh`, code ở `/code`.
- **Phong:** `scripts/predict.py` đã đổi cấu trúc (không đổi cách gọi `run_agent`). Chạy lại ba bài test và `prompt_ids_digest` trên `main` từ `a188a4a`, báo Trí. File kết quả giờ có thêm trường `time`; script nào đọc file nộp cần bỏ qua trường này.

## 13/11/2026 (rạng sáng) — Claude bên Trí làm thay phần ASR của Huy; image định nộp build từ `0f3e2e1`

Huy bận tới 13/11, nên việc 1 của Huy trong mục 12/11 (khuya) đã được làm thay. **Hạn 12:00 ngày 13/11 của Huy bỏ.** `main` hiện tại: `0f3e2e1` trở đi.

- **Bài thử audio bất thường** (`analysis/test_asr_edge.py`, bảng ở `analysis/asr_edge_results.md`): 19 ca dựng từ audio `train_ids`, không ca nào lỗi. Đổi tần số lấy mẫu (8 / 44,1 / 48 kHz), stereo, int24, float32, flac, rất nhỏ, bị clip: transcript giống hệt file gốc. 13 và 26 file một lần gọi: đủ transcript.
- **Sửa lỗi audio dài hơn 30 giây** (`lifemate/asr.py`, `f146ec8`): long-form theo timestamp của Whisper bỏ sót cả câu ở giữa file (file ghép 127 giây mất hai câu, WER 18,5%). Giờ file dài được cắt ở chỗ lặng thành đoạn 10–30 giây, nhận dạng như file ngắn rồi nối lại: WER 7,2%, nhanh hơn, hai lần chạy cùng transcript. Không thêm thư viện.
- **Bằng chứng không đổi điểm:** transcript của 300 mẫu val, gọi `transcribe` đúng như `predict.py`, giống hệt từng byte trước và sau khi sửa. File tới 30 giây vẫn chạy đúng lô như cũ; train và val không có file nào dài hơn 30 giây.
- **Chưa sửa:** audio không có tiếng nói (0,1 s, im lặng, nhiễu trắng) không lỗi nhưng mô hình bịa ra một câu. Train không có audio như vậy.
- Số đo trên chạy ngoài Docker trên RTX 5070 Laptop của Trí, không phải T4.
- **Image định nộp `lifemate:v2`** (image ID `af3dcd8167ce`, build từ `0f3e2e1`, tag git `image-v2`). Kiểm trong container `--network none` trên RTX 5070: ba bài test qua, `build_sft.py` ra `0cc6e2bc…`, `test_asr_edge.py` 19 ca không lỗi; mô hình thu nhỏ chạy hai lượt đều thoát 0 và ra file giống hệt; LLM hỏng thì thoát 1 và vẫn đủ dòng. Mô hình 4B thật chưa chạy trong image trên GPU nào.
- **File nộp thử:** `lifemate_v2_1311.tar.gz`, 14.671.450.674 byte, MD5 `efef0f8c0f5139bf06371e1277fd4523`, SHA-256 `a0834f939d472c23001c154820b774cff93d540c9ce76e97746045ffbeea9166`. Trí upload lên Drive, gửi Test Solution lượt 13/11 và gửi link cho Huy.

- **Phong đã kiểm `main` `15bc4e6`** (0:40 ngày 13/11; cùng code với `0f3e2e1` của image): `test_prompt_overflow`, `test_block_rules`, `test_scorer` qua; `prompt_ids_digest` 300/300 giống hệt digest lúc G2 (transcript đúng và ASR); `build_sft.py` ra 1.207 mẫu, sha256 `0cc6e2bc…`. Mô tả phần Agent đã gửi Trí; còn PR bảng 120 s.

- **Bảng 120 s của bài thử nhiều app** (kernel của Phong, Claude bên Trí lập bảng; `analysis/many_apps_results.md`): không bản nào dừng vì giờ, nhưng điểm vẫn thấp hơn bản gốc 62,33: 34 app 44,00; 40 app 39,08; 46 app 35,08 (còn đủ app đáp án 20/20). Vậy với prompt 12.200–12.900 token, mô hình tự kém đi, không chỉ do T4 chậm; ở 25 app (tới 11.800 token) thì không kém. Dữ liệu SFT dài tối đa 10.240 token và 18 app. Chưa đổi gì: hạ ngân sách prompt là thay đổi sau G2, chỉ có 20 mẫu mỗi mức, và train không có mẫu nào trên 18 app. Phong không cần mở PR bảng 120 s nữa.

### Việc còn lại của Huy (khi rảnh, trước 15/11)

1. Đọc lại `f146ec8` và `analysis/asr_edge_results.md`; thấy gì sai ở cách cắt thì báo Trí ngay.
2. Khi Trí gửi link Drive, MD5 và SHA-256: kiểm image như mục 10/11 (khuya).
3. Mô tả phần ASR cho form nộp: Claude bên Trí đã soạn nháp, Trí gửi qua Zalo để Huy sửa.

### Phong

Việc 13/11 giữ như mục 12/11 (khuya), nhưng chạy trên `main` từ `0f3e2e1` (có thêm bản sửa `lifemate/asr.py`; `lifemate/agent.py` vẫn không đổi từ G2).

## 12/11/2026 (khuya) — PR #14 và #15 đã gộp; `predict.py` thoát mã lỗi khi LLM hỏng; lịch 13–15/11

Mốc G4 (12/11) trễ: image định nộp chưa build, buổi thuê GPU chưa diễn ra. Test Solution còn 3 lượt (13, 14, 15/11). Hạn nộp chính thức vẫn là 23:59 ngày 16/11. `main` hiện tại: `5f0d354`.

- **PR #14** (Phong, README) đã gộp (`c91316e`). **PR #15** (Phong, `analysis/run_many_apps.py` và `analysis/many_apps_results.md`) đã gộp (`5ab963f`). Cả hai không đổi code suy luận.
- **`scripts/predict.py` thoát mã 1 khi LLM không nạp được hoặc mọi mẫu đều lỗi** (`5f0d354`, Trí duyệt 12/11). File kết quả vẫn ghi đủ dòng trước khi thoát. Lần chạy bình thường, kể cả khi vài mẫu lỗi, vẫn thoát 0 và đầu ra không đổi. Lý do: trước đây nếu vLLM hỏng thì file vẫn đúng định dạng, Test Solution báo “Test passed” và đội không xem được log; giờ lượt thử sẽ báo lỗi kèm log trên chính máy BTC. Đã thử ngoài Docker trên RTX 5070: LLM nạp hỏng thì thoát 1 và đủ 3 dòng; mô hình thu nhỏ chạy bình thường thì thoát 0, 0 lỗi. Chưa thử trong image.
- **Image định nộp build ngay từ `main`, không chờ bản sửa audio dài của Huy** (Trí chốt 12/11).

### Thử nhiều app với mô hình 4B thật (Phong, PR #15)

20 mẫu val × 5 mức số app, Kaggle T4, transcript đúng, thời gian chưa gồm ASR. Bảng đầy đủ: `analysis/many_apps_results.md`.

| Mức app | Điểm ở 25 s | Điểm ở 75 s | Không lời gọi (25 s / 75 s) | Bản bị bớt schema | Prompt lượt đầu đưa vào mô hình ở 75 s |
|---|---|---|---|---|---|
| gốc (4–14 app) | 57,33 | 62,33 | 0 / 0 | 0 | 2.859–6.425 |
| 25 | 0,00 | 64,95 | 20 / 0 | 0 | 8.695–11.780 |
| 34 | 13,33 | 22,33 | 12 / 5 | 8 | 11.484–12.452 |
| 40 | 21,50 | 29,83 | 2 / 0 | 20 | 11.366–12.366 |
| 46 (cả catalog) | 21,50 | 27,33 | 3 / 1 | 20 | 11.637–12.773 |

- **Nhánh bớt schema của PR #12 chạy đúng với mô hình thật:** 0 lỗi ở cả 200 bản; ở hạn 25 s không bản nào vượt 30 s (chậm nhất 23,6 s); prompt cộng phần sinh lớn nhất 13.089 token, trong khi không bớt thì prompt lên tới 16.465 ở mức 46 app.
- **Đủ giờ thì thêm app không làm mô hình kém đi:** 25 app ở 75 s được 64,95 (bản gốc 62,33). Mô hình hiếm khi đề xuất tool của app thêm vào (0–3 trong 20 bản mỗi mức).
- **Trên T4 ở 25 s, prompt 8–12K token chưa bị bớt thì không kịp prefill:** mức 25 app cả 20 bản không có lời gọi; mức 34 app, đúng 12 bản không bị bớt cũng không có lời gọi. Đây là giới hạn đã ghi ngày 05/11. Train và val nhiều nhất 18 app (tối đa 7.890 token) nên không rơi vào vùng này.
- **Ở 75 s, điểm các mức 34–46 app thấp chủ yếu vì T4:** prompt khoảng 12K token prefill gần hết giờ, 8–11 trong 20 bản dừng vì giờ dù còn đủ app của đáp án (20/20). Kernel 120 s cho ba mức này đang chạy để tách phần do T4.
- **Chưa sửa gì.** Bớt schema theo giờ (`phong/trim-by-time`) chỉ xét khi có số đo prefill trên GPU của máy chấm hoặc GPU thuê.

### Phong (13/11)

1. Trên `main` từ `5f0d354`: chạy lại `test_prompt_overflow`, `test_block_rules`, `test_scorer`, `prompt_ids_digest` (so với digest lúc G2) và lệnh `build_sft.py` của README (sha256 `0cc6e2bc…`). `lifemate/agent.py` không đổi từ G2; `scripts/predict.py` chỉ thêm phần mã thoát. Báo Trí commit đã kiểm.
2. Mô tả phần Agent cho ô “Describe your solution”: tối đa 500 ký tự, tiếng Việt và tiếng Anh, gửi Trí qua Zalo.
3. Khi kernel 120 s xong: PR nhỏ thêm bảng vào `analysis/many_apps_results.md`.
4. Nếu Test Solution báo lỗi ở bước suy luận, Trí gửi log để Phong xem phần agent.

### Huy (13/11)

1. **Hạn 12:00 ngày 13/11** cho nhánh `huy/asr-edge`: `analysis/test_asr_edge.py`, bảng kết quả, và bản sửa audio dài hơn 30 s kèm bằng chứng transcript 300 mẫu val giống hệt. Kịp và review đạt thì build lại image một lần cho lượt Test Solution 14/11. Không kịp thì image nộp không có bản sửa này (train không có audio nào dài quá 30 s).
2. Mô tả phần ASR: tối đa 300 ký tự, tiếng Việt và tiếng Anh, gửi Trí qua Zalo.
3. Khi Trí gửi link Drive, MD5 và SHA-256: kiểm image như mục 10/11 (khuya).

### Trí + Claude

Build image từ `main`, kiểm trong container (gồm cả hai ca mã thoát), upload Drive, gửi Test Solution lượt 13/11, gửi Huy link và checksum. Chốt buổi thuê GPU.

## 10/11/2026 (khuya) — việc của Huy và Phong ngày 11/11 và 12/11

Đọc mục Test Solution ngay dưới trước. Tình hình tối 10/11:

- Image định nộp chưa build lại, buổi thuê GPU chưa diễn ra. Trí sẽ review PR, build image ứng viên và gửi Test Solution của BTC (mỗi ngày 1 lượt, đóng 23:59 ngày 15/11).
- **Thay đổi nào muốn vào image thì PR phải xong trước tối 11/11.** Từ 12/11 chỉ sửa khi Test Solution hoặc GPU thuê lộ ra lỗi.
- Huy: việc 2 của mục 06/11 (`analysis/test_asr_edge.py`) chưa có nhánh nào trên GitHub.
- Phong: `phong/readme-g3` (`ddf6b6e`, chỉ sửa README) đã push 9/11, gộp sạch với `main`, đang chờ Trí review. Phong không cần làm gì thêm với PR này trừ khi Trí nhận xét.

### Huy

**11/11: làm xong việc 2 của mục 06/11 (thử ASR với audio bất thường).**

1. Nếu đã làm dở trên máy: push nhánh `huy/asr-edge` ngay, chưa xong cũng push.
2. `analysis/test_asr_edge.py` gọi đúng `lifemate.asr.transcribe`, audio dựng từ audio **train** (luật 4). Đủ các ca của mục 06/11: dài 35 / 60 / 120 s; 0,1 s, 0,5 s, 3 s im lặng, 3 s nhiễu trắng; 8 / 44,1 / 48 kHz, stereo, int16 / int24 / float32, flac; rất nhỏ, bị clip; một mẫu 13+ lượt audio.
3. Chạy trên Kaggle T4 bằng `scripts/kaggle_t4.py --split train --script analysis/test_asr_edge.py`, với đúng mô hình ASR của bản cuối (2 epoch).
4. PR kèm bảng: mỗi ca một dòng, có lỗi không, transcript có hợp lý không, số giây trên T4.
5. Ca nào lỗi hoặc chậm bất thường mới sửa `lifemate/asr.py`, và phải kèm bằng chứng transcript của 300 mẫu val giống hệt trước khi sửa. Không lỗi thì không sửa gì.

**12/11: kiểm image định nộp (việc 4 của mục 06/11) và viết mô tả phần ASR.**

1. Khi Trí gửi link Drive, MD5 và SHA-256: tải file, chạy `md5sum <file>` và `sha256sum <file>`, so cả hai. Lệch thì dừng và báo Trí.
2. Máy có Docker: `docker load -i <file>`, rồi với `--network none` kiểm trong image (thư mục làm việc `/app`):
   - có `README.md` (phần ASR như PR #13), `lifemate/`, `scripts/`, `training/`, `analysis/`, `models/asr`, `models/llm`;
   - `sha256sum training_data/asr_oof_train.jsonl` bắt đầu bằng `44ed0364`;
   - nhận dạng 5 file audio train bằng `lifemate.asr.transcribe` (gắn thư mục chứa `train/` vào `/data:ro`; không có GPU thì chạy CPU, chậm hơn) và so với transcript Huy đã có.
3. Máy không có Docker: chỉ làm bước 1 và báo Trí.
4. Viết mô tả phần ASR cho ô “Describe your solution” của form nộp (cả form tối đa 1.000 ký tự): tối đa 300 ký tự, một bản tiếng Việt và một bản tiếng Anh, gửi Trí qua Zalo.
5. Buổi thuê GPU: Trí chưa chốt giờ; khi có thì làm như việc 3 của mục 06/11.

### Phong

**11/11: thử nhánh bớt schema với mô hình 4B thật.**

Phần bớt schema của PR #12 mới chạy với LLM giả. Việc thử với mô hình thật nằm trong danh sách buổi thuê GPU, nhưng làm trước được trên Kaggle T4:

1. Script `analysis/run_many_apps.py`, chạy bằng `scripts/kaggle_t4.py --split train --script analysis/run_many_apps.py`.
2. Lấy khoảng 20 mẫu của `val_ids` (cả app đã thấy lẫn chưa thấy). Mỗi mẫu tạo thêm các bản cài 25, 34, 40 và 46 app bằng cách thêm app của catalog **train** vào `installed_apps` (như `context_for` trong `analysis/test_prompt_overflow.py`). Chạy đúng `run_agent` với transcript đúng.
3. Chạy hai lần: hạn 25 s (mặc định) và hạn 75 s. Ở 25 s trên T4, prompt bị bớt theo giờ; ở 75 s mới bớt theo ngân sách 12.928 token như trên GPU nhanh của máy chấm.
4. Báo theo từng mức số app: số bản lỗi (phải 0), số bản không có lời gọi nào, số bản vượt 30 s (phải 0), token prompt lớn nhất (phải ≤ 16.384), tỉ lệ bản còn đủ app của đáp án, điểm so với bản gốc.
5. Chỉ dùng catalog và mẫu của train (luật 4).
6. Có lỗi thì sửa theo kiểu sửa lỗi của G2: digest prompt lượt đầu của 300 mẫu val không đổi (`analysis/prompt_ids_digest.py`), `build_sft.py` vẫn ra sha256 `0cc6e2bc…`, PR trước tối 11/11. Không lỗi thì PR chỉ gồm script và bảng kết quả, mở trong ngày 12/11 cũng được.

**12/11: xác nhận `main` trước khi Trí chốt image, viết mô tả phần Agent.**

1. Sau khi các PR đã gộp, ở `main` mới nhất chạy lại: `analysis/test_prompt_overflow.py`, `analysis/test_block_rules.py`, `analysis/test_scorer.py`, `analysis/prompt_ids_digest.py` (so với digest lúc G2) và lệnh `build_sft.py` của README (sha256 `0cc6e2bc…`). Báo Trí commit đã kiểm.
2. Viết mô tả phần Agent cho ô “Describe your solution”: tối đa 500 ký tự, một bản tiếng Việt và một bản tiếng Anh, gửi Trí qua Zalo.
3. Nếu Trí gửi log của một lượt Test Solution lỗi ở bước chạy suy luận: tìm nguyên nhân phần agent, báo lại trước khi sửa.
4. Buổi thuê GPU: Trí chưa chốt giờ; khi có thì cùng chạy các lệnh train phần Agent của README trong container (vài bước).

### Chung

- Không đổi mô hình, không sửa `scripts/predict.py` và Dockerfile, không dùng gì của public test (luật 4).
- Mỗi việc một nhánh và một PR; Claude hỏi trước khi push; cần Trí quyết thì nhắn Zalo.

## 10/11/2026 (đêm) — BTC mở Test Solution (thử Docker image trên máy BTC); checksum nộp là MD5

BTC gửi email lúc 11:11 ngày 10/11. Chi tiết và nguồn của từng điểm nằm ở mục 18 của `docs/Ho-so-chien-luoc.md`.

- **Test Solution:** Portal → LifeMate → tab “Test Solution”. Nhập link Google Drive của file image và **Checksum MD5**, bấm Submit Test. BTC tải file, so checksum, nạp image, chạy suy luận rồi kiểm tra file output. Một lượt có thể mất vài giờ, tới 24 giờ.
- **Hạn mức:** mỗi đội 1 lượt mỗi ngày (tính theo ngày GMT+7), đóng **23:59 ngày 15/11**. Lỗi về link, checksum hay tải file thì được làm lại, tối đa 5 lần. Kết quả không tính vào 2 lượt nộp chính thức và không dùng để chấm.
- **Lượt lỗi xem được log, lượt qua thì không.** Lỗi: có lý do và tối đa 2.000 dòng log cuối. Qua: chỉ có “Test passed” và tổng thời gian thử, không có điểm.
- **Checksum BTC hỏi là MD5, không phải SHA-256.** Tab Test Solution và form Solution Submission đều có ô “Checksum MD5” (32 ký tự hex). Từ nay mỗi file image tính cả `md5sum` (cho BTC) và `sha256sum` (đội tự đối chiếu).
- **Trang FAQ:** BTC gom câu hỏi thường gặp vào một trang, link nằm trong email gửi Trí. Trí đọc rồi chép các câu liên quan vào mục 18.

### Hai điều cần biết khi đọc kết quả

- **“Test passed” chưa chứng minh mô hình chạy đúng.** `scripts/predict.py` bắt mọi lỗi và vẫn ghi đủ dòng (luật 9). Nếu LLM nạp hỏng, `get_llm()` báo lỗi ở mọi mẫu: file kết quả toàn dòng rỗng nhưng đúng định dạng, container thoát bình thường. BTC có thể báo “passed” và đội không xem được log. Buổi chạy image trên GPU thuê vì vậy vẫn cần. Trí chưa quyết có cho `predict.py` thoát với mã lỗi khi mô hình không nạp được hay không.
- **Form nộp chính thức có thể chỉ mở trong ngày 16/11.** Mã giao diện cổng thi (đọc ngày 10/11) chỉ hiện nút “Submit solution” từ 0:00 tới 23:59 ngày 16/11. Đây chưa phải thông báo của BTC; Trí sẽ hỏi. Nếu đúng vậy thì 12/11 (G4) là ngày chốt image và qua Test Solution, còn form gửi sáng 16/11.

### Tình trạng image

Trên Drive đội mới có bản thử upload `noi-bo/lifemate_v1_thu-upload_0511.tar.gz` (14,67 GB, MD5 `3c80fdbee4a6b95a32c412c388054fb7`, SHA-256 `b1b25ee1…`). Bản này build trước bản sửa FlashInfer (`912814b`), nên một lượt thử với nó chỉ kiểm được link, checksum, `docker load` và định dạng output. Image định nộp (build từ `main` hiện tại, có README mới) chưa có trên Drive.

### Việc đổi theo

- **Trí:** build và upload image định nộp, gửi Test Solution mỗi ngày một lượt (11–15/11) tới khi “Test passed”, ghi kết quả từng lượt vào file này. Đọc trang FAQ. Hỏi BTC ba điều ở cuối mục 18.
- **Huy** (việc 4 của mục 06/11): khi tải lại image nộp từ link Drive, so **cả MD5 lẫn SHA-256** với số Trí gửi (`md5sum <file>`, `sha256sum <file>`) rồi mới chạy thử. Ngày làm theo lịch Trí báo.
- **Phong:** chưa có việc mới. Nếu một lượt thử lỗi ở bước chạy suy luận, Trí gửi log để Phong xem phần agent.
- G2 vẫn đóng băng: không ai sửa `predict.py` hay Dockerfile vì thông báo này khi Trí chưa quyết.
- Hồ sơ rev 173: thêm mục 18, thêm việc “Chạy Test Solution” vào giai đoạn 3 của checklist, sửa bước tạo checksum ở giai đoạn 4 (MD5 và SHA-256). Bản giải thích (`LifeMate-de-hieu.md`) mục 2 và mục 10: checksum BTC hỏi là MD5, thêm dòng Test Solution.

## 06/11/2026 — việc của Huy tới G3 (10/11)

Sau G2 (đọc mục ngay dưới), phần ASR không đổi mô hình nữa. Việc của Huy là làm cho BTC tái tạo được bước train ASR và chắc rằng ASR không làm hỏng mẫu nào ở private test. Bắt đầu bằng `git switch main && git pull`.

### Phát hiện: nhánh audio dài hơn 30 giây chưa từng chạy

Claude bên Trí đếm trên **train**: 5.036 file audio (lượt cuối và lịch sử) đều là wav 16 kHz mono, dài 0,99–22,3 s (trung vị 4,1 s), không file nào dài quá 30 s. Một mẫu có tới 13 lượt audio. Vì vậy:
- `lifemate/asr.py` có nhánh long-form cho audio dài quá 30 s, nhánh đổi tần số lấy mẫu (`np.interp`) và nhánh đưa về mono, nhưng **chưa nhánh nào từng chạy trên dữ liệu thật**.
- Private test do BTC sinh giống train nên khả năng gặp không cao. Nhưng nếu gặp mà lỗi thì mẫu đó mất trắng điểm, cũng như chuyện tràn ngữ cảnh bên agent (PR #12).

### Việc của Huy (theo thứ tự)

1. **Xong 6/11: PR #13 đã merge** (`0d43f00`; Trí sửa thêm một câu ở `8f04db1`: gợi ý từ vựng làm điểm cả pipeline *giảm*, 19,49 so với 20,83). Image sẽ build lại trước G3 để có README mới. Nội dung việc này lúc giao: **6–7/11: hoàn thiện phần ASR trong `README.md`, mở PR trước tối 7/11.** README đã có bảng mô hình (LoRA r 32), lệnh `kaggle_asr.py` và lệnh tạo transcript chia đôi. Còn thiếu:
   - WER val lượt cuối: zero-shot 28,7% → 2 epoch 12,0% (app đã thấy 10,2%, app chưa thấy 14,6%), cách đo (`analysis/eval_asr.py`, `val_ids`).
   - Siêu tham số thật của bản 2 epoch: lr, batch × tích lũy, augment, seed, dữ liệu gồm audio lượt cuối và lịch sử của `train_ids`, cách gộp LoRA vào trọng số.
   - Mục **"ASR không cần Kaggle"** giống mục "SFT v1 không cần Kaggle" của Phong: lệnh `training/asr/finetune_asr.py` chạy thẳng và lệnh gộp LoRA. **Chạy thử thật vài bước** (`--max-steps 20`, trên Kaggle T4, đóng code bằng `git archive` như `kaggle_asr.py`), so loss với log kernel 2 epoch rồi mới ghi vào README.
   - Transcript chia đôi: cách tạo (2 kernel đổi vai a/b), file trong image `training_data/asr_oof_train.jsonl` (sha256 `44ed0364…`), WER 12,3% / 12,2%.
   - Ghi rõ **TTS đã thử nhưng không dùng** cho mô hình cuối (WER 11,4% nhưng cả pipeline 49,65 so với 50,76). Mục "Dữ liệu tổng hợp" hiện viết như thể TTS có dùng.
   - Chế độ suy luận: greedy, fp16, lô 4, long-form khi audio dài quá 30 s.
2. **7–8/11: thử ASR với audio bất thường, dựng từ audio train** (không dùng audio public test, luật 4). Viết `analysis/test_asr_edge.py` gọi đúng `lifemate.asr.transcribe`. Các ca cần thử:
   - Audio dài: ghép audio train thành 35, 60 và 120 s.
   - Audio ngắn và lạ: 0,1 s, 0,5 s, 3 s im lặng, 3 s nhiễu trắng.
   - Định dạng khác: 8 / 44,1 / 48 kHz, stereo, PCM int16 / int24 / float32, flac.
   - Âm lượng bất thường: rất nhỏ, bị clip.
   - Một mẫu có 13+ lượt audio.

   Ca nào cũng phải không lỗi và có thời gian hợp lý. Ghi bảng thời gian từng ca trên T4 (chạy được bằng `scripts/kaggle_t4.py` với script trong `analysis/`). Nếu có ca lỗi thì sửa `lifemate/asr.py`, nhưng phải chứng minh transcript của 300 mẫu val giống hệt trước khi sửa. Mở PR kèm bảng kết quả.
3. **Buổi thuê GPU (Trí chốt ngày 7–8/11):** cùng Trí chạy image `lifemate:g2` trên GPU thuê. Phần ASR cần đo: thời gian ASR mỗi mẫu, nhất là mẫu nhiều lượt audio, và chạy `analysis/test_asr_edge.py` trong image. Danh sách việc khác ở mục 06/11 bên dưới.
4. **11–12/11 (G4):** tải lại image nộp từ link Drive, so sha256, chạy thử. Đây là bước người thứ hai kiểm tra trước khi Trí gửi form.

Mỗi việc một nhánh `huy/...` và một PR. Claude của Huy hỏi Huy trước khi push; Trí review rồi merge. Gặp gì cần Trí quyết thì nhắn qua Zalo.

## 06/11/2026 (rạng sáng) — G2: đóng băng tính năng; sửa lỗi vLLM không khởi động trên GPU Ampere/Blackwell

**G2 đã đóng băng.** Từ nay `main` chỉ nhận sửa lỗi, tài liệu và các việc của Docker. Image cho giai đoạn 3: `lifemate:g2`, build từ `912814b`.

- **PR #12 (Phong, chống tràn ngữ cảnh) đã merge** (`0abd252`). Trí kiểm lại: digest prompt lượt đầu của 300 mẫu val giống hệt `main` cũ (cả transcript đúng lẫn ASR, cả nhánh hết giờ); `build_sft.py` ra sha256 `0cc6e2bc…` (chạy cả ngoài lẫn trong image); `test_prompt_overflow`, `test_block_rules`, `test_scorer` đều qua; bước bớt schema khi cài 46 app chỉ tốn 0,3–1,2 s. **Phong: làm việc 3 từ `main` mới.**
- **Lỗi nghiêm trọng đã sửa (`912814b`).** Máy của Trí có RTX 5070 Laptop, cùng kiến trúc Blackwell (sm_120) với RTX 5090 của máy chấm. Chạy `predict.py` trong image, `--network none`, với một Qwen3 2 lớp trọng số ngẫu nhiên có cùng cấu hình attention (mô hình 4B không vừa GPU 8 GB). Kết quả: vLLM không khởi động được. Lúc warmup, vLLM chạy thử bộ lấy mẫu top-k/top-p của FlashInfer, FlashInfer phải biên dịch kernel bằng `nvcc` mà image không có. Hệ quả: mọi mẫu không có lời gọi nào. Theo điều kiện chọn trong mã vLLM, A30 (sm_80) nhiều khả năng cũng lỗi y như vậy. Trước giờ image chưa từng khởi động vLLM trên GPU nào, còn Kaggle có sẵn `nvcc` nên không lộ ra.
  - Cách sửa: `ENV VLLM_USE_FLASHINFER_SAMPLER=0` trong Dockerfile. Agent luôn greedy, mà khi greedy vLLM lấy argmax, không đi qua bộ lấy mẫu này, nên đầu ra không đổi. Attention vẫn là FlashAttention 2.
  - Sau khi sửa: vLLM khởi động, warmup chạy xong, 3 mẫu val 0 lỗi. Image `lifemate:g2` mới (biến môi trường nằm sẵn trong image) chạy 2 lần: 0 lỗi, nạp mô hình khoảng 240 s, file kết quả giống hệt nhau. Mô hình ngẫu nhiên không gọi tool nào, nên lần này chỉ chứng minh pipeline chạy ổn định, chưa chứng minh tính tất định của mô hình thật. Mô hình 4B thật vẫn phải chạy hôm thuê GPU.
  - Bài học: mọi lần chạy thử trên Kaggle đều có `nvcc`, còn máy chấm thì không. Hôm thuê GPU phải chạy **chính image**, không chạy code trần.
- **Việc 3 của Phong:** kernel Kaggle đang chạy từ `0abd252`. Từ đó tới `88bf81a` chỉ đổi Dockerfile và tài liệu, nên không phải chạy lại. Kernel chỉ xác nhận các lệnh README chạy đúng trên Kaggle (có `nvcc`), chưa thay được một lần chạy trong image. Môi trường train (extra `agent`) không có vLLM hay FlashInfer, nên lỗi `nvcc` ở trên không chạm bước train (Phong kiểm qua `uv.lock`, chưa chạy thử). Sau G2, `main` vẫn nhận PR sửa README.
- **Danh sách cho buổi thuê GPU (bàn 7–8/11), thêm vào những việc đã có** (chạy val và public bằng chính image, đo thời gian ở 25 s, chạy 2 lần so hash, trên cả Ampere lẫn RTX 5090):
  - Chạy các lệnh train của README ngay trong container `lifemate:g2` (có mạng), vài bước là đủ.
  - Chạy vài mẫu tổng hợp cài đủ 46 app với **mô hình 4B thật**: phần bớt schema của PR #12 mới chỉ chạy với LLM giả.
- **Ghim digest base** `python:3.11-slim-bookworm@sha256:6cbe849b…`: tag này đã trỏ sang bản mới so với lúc build `lifemate:v1`, nên build lại ở máy khác (vd. máy thuê) có thể ra base khác.
- **Upload Drive từ nhà:** image 14,67 GB mất khoảng 1 giờ 35 phút (23:20 → 0:55, khoảng 2,6 MB/s), Drive báo đúng số byte. Tính cách upload thẳng từ máy thuê GPU khi bàn buổi thuê (7–8/11).
- Hồ sơ mục 9: đã tick G2 và luật chặn (14.2), thêm số đo 25 s, kết quả thử trên Blackwell và tốc độ upload.

## 05/11/2026 (tối) — Phong: đo tốc độ 25 s đạt; Trí duyệt cách chống tràn ngữ cảnh

**Việc 1 đạt.** Kernel `phonlm/lifemate-t4-final-asr2-sft1-rules-val-tl25` (bản cuối, code giống `main`), 300 mẫu val, Kaggle T4, giới hạn 25 s: **44,18** (seen 45,45 / unseen 42,26). Trung bình 14,20 s/mẫu, chậm nhất 23,76 s. Vượt 25 s: 0; vượt 30 s: 0; lỗi: 0; `--validate` sạch. So với 75 s (50,86), giới hạn 25 s trên T4 mất 6,68 điểm (seen −9,76, unseen −1,97). Máy chấm (A30 hoặc RTX 5090) nhanh hơn T4 nhiều, nên **hôm thuê GPU phải đo điểm ở 25 s** để biết lấy lại được bao nhiêu. Dòng số liệu vào `analysis/runs.csv` qua PR của việc 2.

**Phong đo thêm (chỉ dùng catalog train):**
- Mỗi app thêm khoảng 340 token (mục dưới đã sửa). 40 app vẫn sinh được lượt đầu, 46 app thì không.
- Trên T4, prefill 8.192 token chưa cache mất 28,98 s. Nếu chỉ bớt schema cho vừa ngân sách token (12.928) thì vẫn hết giờ, nên khi đã bớt thì phải bớt tới khi vừa cả token lẫn giờ.
- **Lỗi thật trong `to_function`:** `x-one-of` lồng nhau gây TypeError, nên mẫu nào cài app có kiểu đó sẽ không có lời gọi nào. Train có 6 tool dùng `x-one-of`, không cái nào lồng nhau, nên sửa lỗi này (`map(str, g)`) không đổi prompt nào của train và val.
- Sửa (a) không đổi val: trên vết chạy gold 75 s, prompt + `max_new` lớn nhất chỉ khoảng 9.500 token, không mẫu nào dừng vì ngữ cảnh.

**Trí duyệt việc 2 theo cách Phong đề xuất:**
- Bớt schema bằng một hàm riêng (không nằm trong `build_prompt`, vì `build_sft.py` dùng kết quả của `build_prompt` và các bước sau trong mẫu phải dùng lại schema đã bớt). Chỉ bắt đầu bớt khi vượt ngân sách token, nên val không đổi; đã bớt thì bớt tới khi vừa cả token lẫn giờ.
- Bớt nguyên app, schema còn lại giữ đúng dạng lúc train; `sys.ask_missing_info` không bao giờ bỏ. Thứ tự giữ: app có trong lịch sử, rồi app khớp từ với lời người dùng (trọng số 1/số app chứa từ đó). Ước lượng trên `train_ids` khi cài đủ 46 app, ở ngân sách 12.928 token: 93,1% mẫu (transcript đúng) / 92,3% (ASR) còn đủ app của đáp án, so với 60,1% nếu bớt ngẫu nhiên (số đo của `analysis/trim_recall.py` trong PR #12; bản đầu ghi 93,4 / 92,6 / 63,4 theo ước lượng trước khi code).
- **Thêm hai điểm:** (1) chỉ ở nhánh bớt schema, `history_reads` tính theo phần lịch sử còn trong prompt. Hiện nó tính trên toàn bộ lịch sử, nên khi lịch sử bị bỏ hết, mô hình không thấy kết quả cũ mà gọi đọc lại vẫn bị `BLOCK_READ_IN_HISTORY` chặn. (2) Chỉ bớt danh sách tool đưa vào prompt; `kinds` và `specs` dùng cho luật chặn giữ danh sách đầy đủ.
- Tách ba commit: sửa `to_function`, sửa (a), sửa (b). **Điều kiện merge:** digest prompt lượt đầu của 300 mẫu val (gold và ASR, `analysis/prompt_ids_digest.py`) giống hệt trước khi sửa; `build_sft.py` ra sha256 `0cc6e2bc…`; test không cần GPU qua. Mở PR trước tối 6/11.
- Giới hạn còn lại, chấp nhận: mẫu tràn mất toàn bộ lịch sử; prompt khoảng 5.500–12.928 token vẫn có thể hết giờ trên T4 như hiện tại (sửa chỗ này đổi kết quả val, phải đo lại cả pipeline; xem lại sau buổi thuê GPU).

**Việc 3:** không để token GitHub trên Kaggle; đóng code bằng `git archive` như `scripts/kaggle_t4.py` và `training/agent/kaggle_sft.py` (cũng là đúng các file đi vào image). Dùng `--warmup 8` cho khớp v1 (5% của 144 bước). Lịch learning rate cosine giảm theo `max_steps`, nên chỉ so sát loss khoảng 9 bước đầu với log v1, các bước sau chỉ so xu hướng. PR README riêng thêm cả số đo 25 s; pull `main` trước vì Huy đang viết phần ASR cùng file.

## 05/11/2026 (chiều) — việc của Phong tới G3 (10/11)

Bản cuối đã chốt (ASR 2 epoch + SFT v1 + luật chặn). Mai 6/11 là G2: đóng băng tính năng, sau đó chỉ sửa lỗi. Từ nay việc của Phong là giữ cho bản cuối không mất điểm vô ích ở private test: không mẫu nào quá giờ, không mẫu nào bị bỏ trống vì prompt quá dài, và BTC train lại được theo README.

### Rủi ro mới: prompt vượt 16K khi người dùng cài nhiều app

Claude bên Trí đo trên **train** (chỉ dùng tokenizer, không cần GPU). Prompt lượt đầu gồm system prompt và schema tool của các app đã cài:

| | Số token |
|---|---|
| 1.545 mẫu train: trung vị / p95 / lớn nhất | 4.352 / 6.511 / **7.693** (18 app; mỗi app thêm khoảng 340 token, system prompt và `sys.ask_missing_info` chiếm 951) |
| Ngân sách của `build_prompt` (16.384 − 384 − 3.072) | 12.928 |
| Cài cả 46 app của train | **16.259** |

Khi đã bỏ hết lịch sử mà prompt vẫn vượt ngân sách, `build_prompt` vẫn trả về prompt đó. Sau đó `run_agent` dừng ngay ở lượt đầu vì `len(ids) + max_new > MAX_MODEL_LEN`, nên mẫu không có lời gọi nào. Mẫu cài từ khoảng 34 app (hoặc có app mới với schema dài) bắt đầu vượt ngân sách; Phong đo: 40 app (15.441 token) vẫn sinh được lượt đầu, 46 app (16.413 token) thì không có lời gọi nào. (Bản đầu của mục này ghi 430 token mỗi app và 30 app: sai, đã sửa tối 5/11.) Val nhiều nhất 18 app nên chưa gặp, nhưng private test có app mới mà ta chưa biết cỡ schema.

### Việc của Phong (theo thứ tự)

1. **Hôm nay (5/11): gửi số liệu kernel đo tốc độ 25 s của bản cuối**: điểm, số giây trung bình và chậm nhất mỗi mẫu, số mẫu vượt 25 s và vượt 30 s. Thêm một dòng vào `analysis/runs.csv` (gộp vào PR của việc 2). Điều kiện đạt: 0 mẫu vượt 30 s. Nếu có mẫu vượt, xem `TRACE` của mẫu đó và báo Trí trước khi sửa.
2. **5–6/11 (trước G2), nhánh `phong/prompt-overflow`: chống tràn ngữ cảnh.** Phần sửa chỉ có tác dụng khi prompt vượt ngân sách, nên không đổi gì trên train và val:
   - (a) Trong `run_agent`: nếu còn chỗ cho ít nhất `MIN_NEW_TOKENS` token thì giảm `max_new` cho vừa 16.384, thay vì dừng.
   - (b) Trong `build_prompt`: nếu bỏ hết lịch sử mà vẫn vượt ngân sách thì bớt schema. Luôn giữ `sys.ask_missing_info`, app có trong lịch sử và app khớp lời người dùng; bớt dần app ít liên quan nhất (hoặc rút gọn mô tả) cho tới khi vừa. Chọn cách đơn giản nhất và ghi rõ cách làm trong docstring.
   - Test không cần GPU, dùng LLM và env giả như `analysis/test_block_rules.py`, kèm tokenizer Qwen thật. Dựng ngữ cảnh tổng hợp từ catalog **train** với 18, 25, 30, 40 và 46 app, có cả lịch sử dài. Mẫu nào cũng phải ra prompt ≤ 16.384 − `MIN_NEW_TOKENS` và không lỗi. Thêm vài schema lạ (thiếu `parameters`, thiếu `kind`, `x-one-of` lồng nhau, enum dài) để chắc `to_function` không lỗi.
   - Chứng minh không đổi điểm bằng hai cách: (i) ids prompt lượt đầu của 300 mẫu val giống hệt trước và sau khi sửa; (ii) chạy lại lệnh `build_sft.py` của SFT v1 trong README, ra đúng sha256 `0cc6e2bc…`. Đạt cả hai thì không cần đo lại cả pipeline.
   - Không dùng `public_test_tools_catalog.json`, `public_test/` hay số liệu public để thiết kế hay thử (luật 4, buổi Zoom 3/11).
   - Mở PR kèm kết quả test; Trí review rồi merge.
3. **7–9/11: chạy thử mục "SFT v1 không cần Kaggle" của README** trên một Kaggle T4 sạch: clone `main`, làm đúng từng lệnh. Gồm `uv sync --frozen --extra agent`, `build_sft.py` (sha256 phải khớp), rồi `sft_lora.py --max-steps 20`; so loss các bước đầu với log của kernel train v1 (`lifemate-agent-sft-v1`). (Bản đầu ghi thư mục `logs/` trên HF: sai, repo HF của v1 chỉ có `merged/`.) Lệnh nào sai thì sửa README trong một PR riêng (pull `main` trước, vì Huy đang viết phần ASR cùng file). BTC sẽ tái tạo theo đúng các lệnh này. Bản chạy trong container sẽ thử lại vài bước hôm thuê GPU.

## 05/11/2026 (sáng) — nộp lần 4 (bản cuối): public 45,65, hạng mục SLM

- **Lần nộp 4 = bản cuối** (ASR 2 epoch + SFT v1 + luật chặn, kernel `mattmoon31/lifemate-t4-final-v1rules-public-tl75`, commit f032f36, cùng code `lifemate/` và `predict.py` với main): **public 45,65**. So với lần 3 (v1 chưa có luật chặn, 45,91), chỉ 8/634 mẫu đổi lời gọi: chênh −0,26, nằm trong mức nhiễu; trên val luật chặn +0,58. **Giữ nguyên bản cuối.** Không xem từng mẫu public để chỉnh luật (luật 4).
- **Hạng mục chọn theo từng lần nộp** (cột Model ở Public Submissions). Các lần 1–3 nằm ở APIs/Others nên đội chưa có hạng; lần 4 chọn SLM nên đã vào cột SLM. Từ nay mọi lần nộp đều chọn **SLM** (hệ 4,786B tham số, không gọi API).
- **Kernel đo tốc độ 25 s** (Phong, commit 6028f94) cũng đo đúng bản cuối; còn chờ số liệu. Điều kiện qua: 0 mẫu quá 30 s.
- **Train lại trong image:** image không cài git nên `training/agent/build_sft.py` lỗi FileNotFoundError; đã sửa ở 91c436a (thiếu git thì trả về chuỗi rỗng). Chạy lệnh dựng dữ liệu SFT v1 của README trong `lifemate:v1`: exit 0, 1.207 mẫu, sha256 `train.jsonl` `0cc6e2bc…` khớp bản đã train v1. Image `lifemate:v1` đã build lại. Phần `uv sync --extra agent` + `sft_lora.py` trong container chưa chạy thử (cần mạng, GPU): thử vài bước khi thuê GPU.
- PR #11 (Phong, README phần Agent, thêm commit f4cd767: bỏ biến offline khi train lại trong image) **đã merge** (b685d3c). Huy làm phần ASR trong README thì pull main trước.

## 05/11/2026 — chốt bản cuối; bàn giao phần ASR cho Huy

**Bản cuối (chốt 5/11): ASR 2 epoch + SFT v1 + luật chặn (PR #10 đã merge).** Cả pipeline trên val: 50,86 (seen 55,21 / unseen 44,23), cao nhất cả tổng lẫn nhóm app mới. SFT v2 không hơn (50,19; unseen 40,47) nên dừng ở v1. Mô hình v1: HF private `zac2026-lifemate/agent-qwen3-4b-sft-v1`. Image `lifemate:v1` có thêm code train, `analysis/`, dữ liệu tự sinh (theo yêu cầu BTC ở buổi Zoom 3/11). Từ 6/11 (G2) chỉ sửa lỗi.

### Bàn giao ASR (Claude bên Trí làm thay Huy 31/10–3/11)

- **ASR dùng cho bản cuối: PhoWhisper-medium + LoRA 2 epoch** (WER val lượt cuối 12,0%), không đổi.
- **PR #7 (`huy/asr-tts`) đã merge** 1/11 (`980967e`): giữ toàn bộ phần TTS của Huy; gỡ xung đột bằng một bản `--eval-ids`, bỏ `train_half_a/b.txt`, dùng `analysis/splits/oof_fold_a/b.txt`.
- **ASR có TTS** (chạy lại phần của Huy trên tài khoản mattmoon31, câu khuôn từ `train_ids_noleak.txt`, kernel `lifemate-asr-tts` và `lifemate-asr-ft-medium-tts`): WER 11,4%, chữ số sai giảm khoảng 1/4 nhưng tên riêng không giảm; cả pipeline 49,65 so với 50,76 (trong mức nhiễu) nên không dùng.
- **Transcript chia đôi cho SFT v1:** mỗi nửa `train_ids` do LoRA học nửa kia nhận dạng (WER 12,2–12,3%), Kaggle Dataset `mattmoon31/zac2026-asr-oof-transcripts`.
- **Lỗi ASR trên val:** tên riêng ở app chưa thấy sai 25% (app quen 13%); lỗi ở lượt cuối kéo điểm xuống, lỗi ở lịch sử gần như không. Hai lần WER giảm mà điểm không tăng (gợi ý từ vựng, TTS): thước đo chốt vẫn là điểm cả pipeline.
- Huy làm tiếp: `git switch main && git pull`.

### Việc của Huy (5/11 → 10/11)

1. **Đọc các mục CAP_NHAT từ 31/10** và Hồ sơ mục 16–17 (bài học ZAC các năm, buổi Zoom với BTC).
2. **Viết phần ASR trong `README.md`** để BTC tái tạo được bước train (BTC yêu cầu image chứa code và tài liệu đủ để tái tạo cả train lẫn suy luận): dữ liệu và cách chia (`train_ids`), cấu hình LoRA, lệnh `training/asr/kaggle_asr.py` ra đúng mô hình 2 epoch, cách gộp LoRA, WER; cách tạo transcript chia đôi; ghi rõ TTS đã thử nhưng không dùng. Mở PR.
3. **Chạy thử Docker trên GPU thuê cùng Trí** (nếu Trí duyệt thuê; máy chấm là A30 hoặc RTX 5090): build image trên máy thuê từ repo và mô hình HF, chạy val và public, đo thời gian thật từng mẫu (mẫu chậm nhất phải dưới 30 s ở giới hạn 25 s), chạy 2 lần so hash. Claude viết sẵn hướng dẫn và script khi Trí chốt nơi thuê.

## 04/11/2026 (tối) — buổi Zoom với BTC (3/11): image phải chứa cả code train và dữ liệu tự sinh

Chi tiết: Hồ sơ mục 17. Những điểm đổi việc của đội:
- **Image Docker phải chứa toàn bộ mã nguồn và tài liệu để tái tạo cả train lẫn suy luận**, kèm checkpoint đã fine-tune và mọi dữ liệu đội tự sinh hay xử lý để train (transcript chia đôi, danh sách mẫu lặp, câu TTS nếu dùng). Trí + Claude sửa Dockerfile.
- **Không dùng public test dưới bất kỳ hình thức nào**, kể cả schema trong `public_test_tools_catalog.json` hay `public_test/zaic_tools` để sinh dữ liệu.
- **Được dùng trạng thái app của tập train** (kể cả `train_environment`) làm điểm xuất phát để sinh mẫu mới, và được dùng mô hình lớn hay API để sinh dữ liệu, miễn nộp dữ liệu và cách tạo. Chỉ áp dụng lúc train; code suy luận vẫn không đọc `_environment` (luật 1).
- **Chấm điểm:** lời gọi đọc và lời gọi thất bại đều tính vào F1, nên đọc thừa hay gọi bị từ chối đều mất điểm; `sys.ask_missing_info` chấm theo tên tool và danh sách tham số.
- Máy chấm: 1 A30 hoặc 1 RTX 5090. Hạn nộp Docker 23:59 ngày 16/11, tối đa 2 lần, chấm bản cuối; khóa danh sách thành viên từ 0:00 ngày 16/11. BTC đang dựng môi trường để các đội tự thử Docker trước hạn.

## 03/11/2026 (sáng) — BTC trả lời, luật chặn đo cả pipeline

**BTC trả lời email (20:36 ngày 2/11)** (chi tiết: Hồ sơ mục 2):
- Hướng dẫn Docker chi tiết có trong tuần đầu tháng 11; base image dự kiến `nvidia/cuda:13.2.0-devel-ubuntu22.04` (máy chấm hỗ trợ CUDA 13.2, bản cu129 của đội chạy được).
- Dữ liệu chấm ở `/data/private_test/...`, ROOT=`/data`: đúng kiểu `predict.py` đã thử trong image.
- 30 giây/mẫu gồm tiền xử lý và ASR, không tính nạp mô hình và warmup; thời gian đo từng mẫu độc lập.
- Image dự kiến dưới 25 GB. Image hiện tại 22,6 GB chưa nén / 14,7 GB nén; nếu bắt buộc base CUDA devel thì khoảng 30 GB chưa nén. Trí hỏi lại BTC: base có bắt buộc không, 25 GB tính trước hay sau khi nén.

**Luật chặn (PR #10) trên cả pipeline** (val, 75 s, ASR 2 epoch + SFT v1): 50,28 → **50,86** (seen 55,21 / unseen 44,23), +0,58 ± 0,81; 4 mẫu đổi lời gọi, tốt hơn 2, không mẫu nào kém. Đề xuất merge, tắt `BLOCK_ASK_ID_NO_READ` (+0,00 trên gold).

## 02/11/2026 (tối) — lịch tới G2 (6/11)

Tình hình: v0 và v1 ngang nhau cả val (50,76 / 50,28) lẫn public (47,06 / 45,91); v1 hơn khoảng 5 điểm ở app mới nhưng kém khoảng 4 điểm ở app quen. Chưa chốt bản nào cho Docker. Huy quay lại ngày 3/11.

| Ngày | Phong | Huy | Trí + Claude |
|---|---|---|---|
| 2/11 tối – 3/11 sáng | Phân tích vì sao v1 kém ở app quen (dataset `mattmoon31/zac2026-val-pipeline-outputs`); PR luật chặn (14.2) kèm số đo gold 75 s | | Gửi câu hỏi cho BTC; các việc quản trị còn treo |
| 3/11 | Đề xuất v2 (đổi ngẫu nhiên hồ sơ người dùng, lặp mẫu khó, chỉnh tỉ lệ masking / transcript ASR theo kết quả phân tích), chốt với Trí, **bắt đầu train chậm nhất tối 3/11** | Đọc CAP_NHAT 31/10–02/11 (Claude bên Trí làm thay phần ASR từ 31/10); nhận việc mới | Buổi Zoom với BTC: ghi câu trả lời; Claude đo cả pipeline cho PR luật chặn |
| 4/11 | Có v2, gửi điểm gold | Cùng Trí chạy thử Docker trên GPU thuê | Thuê GPU Ampere: chạy image trên val, đo thời gian thật, chạy 2 lần so hash; Claude đo cả pipeline v2 |
| 5/11 | | | Chọn v0 / v1 / v2 + luật chặn theo val (nhất là unseen) và 1 lượt public; build image cuối |
| **6/11** | **G2: đóng băng tính năng**, sau đó chỉ sửa lỗi | | |

Không train v2 nếu tới tối 3/11 chưa có phân tích: khi đó chọn giữa v0 và v1 (+ luật chặn) và dồn sức cho Docker.

## 01/11/2026 (chiều) — ASR có TTS không tăng điểm, SFT v1 ngang v0 trên transcript đúng, việc mới cho Phong

### Số đo (300 mẫu val, Kaggle T4, `--time-limit 75`)

| Cấu hình | Tổng (seen / unseen) | Ghi chú |
|---|---|---|
| ASR 2 epoch + SFT v0 (nộp lần 2) | **50,76** (59,03 / 38,18) | mốc so sánh |
| ASR có TTS + SFT v0 | 49,65 (58,71 / 35,88) | so từng mẫu: tốt hơn 26, kém hơn 28; chênh −1,1 ± 3,9 (trong mức nhiễu) |
| **ASR 2 epoch + SFT v1** | **50,28 (54,66 / 43,62)** | so từng mẫu với v0: tổng −0,5 ± 3,7 (ngang); seen −4,4 ± 5,1; **unseen +5,4 ± 4,9** (tốt hơn 16 / kém hơn 8) |
| Transcript đúng + SFT v1 (Phong đo) | 63,02 (67,56 / 56,12) | v0: 63,38 (69,08 / 54,71); unseen +1,4 dù v0 còn lợi từ 38 mẫu lọt |

- **Chọn SFT v1** cho lần nộp 3 (cùng ASR 2 epoch): tổng ngang v0 nhưng nhóm app chưa thấy tăng 5,4 điểm, đúng nhóm quyết định ở private test; v0 còn được lợi từ 38 mẫu lọt nên mức tăng thật có thể lớn hơn. Nhóm app đã thấy giảm 4,4 (chưa chắc chắn): v2 cần giữ phần tăng ở unseen mà không mất ở seen. **Public lần 3 (ASR 2 epoch + SFT v1): 45,91**, so với v0 47,06 (lần nộp 21:15 là nộp nhầm file lần 2 nên ra lại 47,06; file đúng nộp lúc 21:19). Cả val (−0,5) lẫn public (−1,2) đều cho v1 ngang v0 trong mức nhiễu; hai kết quả khớp nhau nếu v1 hơn khoảng 5 điểm ở app mới và kém khoảng 4 điểm ở app quen. Chưa chốt v0 hay v1 cho Docker; việc của v2 là giữ phần tăng ở app mới mà không mất ở app quen. Từ nay file nộp đặt tên riêng theo lần nộp, không dùng chung tên `submission.jsonl`.
- **ASR có TTS** (chạy lại phần của Huy trên tài khoản mattmoon31, câu khuôn lấy từ `analysis/splits/train_ids_noleak.txt`): WER lượt cuối 11,4% (bản 2 epoch 12,0%); số bị nhận sai giảm khoảng 1/4 nhưng tên riêng không giảm (unseen 26,5% so với 25,2%). Điểm cả pipeline không tăng nên **giữ ASR 2 epoch**. Mô hình có TTS vẫn ở output kernel `mattmoon31/lifemate-asr-ft-medium-tts`.
- Lần thứ hai WER giảm mà điểm không tăng (lần trước: gợi ý từ vựng). Thứ kéo điểm xuống là tên riêng ở lượt cuối, không phải WER chung.
- **Kiểm tra tất định:** chạy lại 100 mẫu val (`analysis/splits/val_first100_ids.txt`) trên máy T4 khác: 100/100 trùng `tool_calls` và `state_hash`.
- Công cụ mới: `scripts/kaggle_t4.py --asr-kernel <slug>` lấy mô hình ASR thẳng từ output kernel (không cần tạo Dataset); `scripts/check_licenses.py` rà giấy phép trong image (178/201 gói OSI, 23 thư viện CUDA của NVIDIA); `README.md` viết lại cho hồ sơ nộp.

### Phát hiện mới: 18 hồ sơ người dùng

Train chỉ có 18 hồ sơ người dùng (`context.user_profile`) và cả 300 mẫu val dùng lại các hồ sơ đó, nên điểm val chưa đo trường hợp private test có người dùng mới. Bài học tương tự từ đội top 6 Liveness 2022 (cùng diễn viên ở train và test, họ che mặt diễn viên khi train). Chi tiết các bài học từ các đội thắng ZAC 2018–2022: Hồ sơ mục 16.

### Việc của Phong (theo thứ tự)

1. **Hôm nay:** luật chặn lời gọi trong `agent.py` (mục 14.2) cho hai lỗi v1 tăng: làm thay vì hỏi (12→16) và thừa lệnh ghi (11→15). Không đụng phần dựng prompt. Đo trên gold 75 s với v1, mở PR kèm số đo.
2. **Đi cùng việc 1:** kiểm tra nhãn hỏi lại / làm luôn trong train có theo một quy tắc nhất quán không (vd. thiếu tham số bắt buộc thì hỏi). Có quy tắc rõ thì viết thành luật thay vì để mô hình đoán; nhãn không nhất quán thì ghi lại để cân nhắc khi dựng v2.
3. **2/11, nếu train v2** (chốt với Trí trước khi train, bắt đầu chậm nhất tối 2/11): đổi ngẫu nhiên tên, địa chỉ trong `user_profile` cho một phần mẫu (như function masking); lặp nhiều hơn các mẫu thuộc nhóm lỗi (hỏi/làm, chọn ID theo điều kiện, tính giờ ở app mới). Khuôn câu và mẫu bỏ lọt dùng `train_ids_noleak.txt` / mặc định của `build_sft.py`.

## 31/10/2026 (chiều) — transcript chia đôi cho SFT v1, phân tích lỗi ASR, PR #7, Docker có mô hình

Claude của Huy hết hạn mức tới thứ Ba 3/11. Từ nay tới hết 3/11, Claude bên Trí làm phần ASR (vai A); Huy chỉ làm tay những việc không cần Claude. Ngày 3/11 có mục bàn giao lại cho Huy.

### Transcript chia đôi cho SFT v1 (Phong dùng)

Kaggle Dataset private **`mattmoon31/zac2026-asr-oof-transcripts`** (Trí share cho `phonlm`). File `asr_oof_train.jsonl`, 1.245 dòng, đủ mẫu `train_ids`:

- `id`; `transcript` = ASR lượt cuối; `history` = ASR các lượt user có audio trong lịch sử, đúng thứ tự (đúng cách `scripts/predict.py` gán `turn["transcript"]`); `fold` = `a` hoặc `b`.
- Chia `train_ids` thành `analysis/splits/oof_fold_a.txt` / `oof_fold_b.txt` (622 / 623 mẫu, seed 2026). Mỗi nửa do một PhoWhisper-medium + LoRA cùng công thức bản 12,0% **chỉ học nửa kia** nhận dạng, nên có lỗi ASR thật: WER lượt cuối 12,3% (nửa A) và 12,2% (nửa B), ngang mô hình đầy đủ trên val (12,0%).
- Không có câu gốc, không có mẫu val hay test. Không chép file này vào git hay gửi qua Zalo; trên Kaggle thì gắn dataset làm input của kernel SFT.
- Gợi ý cho `build_sft.py`: thêm tùy chọn đọc file này và dùng transcript ASR thay câu gốc cho một phần mẫu (vd. một nửa), cả lượt cuối lẫn lịch sử; nhãn (lời gọi tool) giữ nguyên.

### Lỗi ASR trên val (bản 2 epoch, lượt cuối)

| | App đã thấy | App chưa thấy |
|---|---|---|
| WER | 10,2% | 14,6% |
| Tên riêng (từ viết hoa) bị nhận sai | 13,0% | **25,2%** |
| Số, giờ, tiền bị nhận sai | 10,1% | 12,1% |
| Từ thường bị nhận sai | 8,6% | 12,4% |

Điểm cả pipeline (SFT v0, 75 s) theo mẫu: lượt cuối nhận đúng nguyên văn được trung bình 80 (seen) / 60 (unseen) điểm trên 100, sai thì 50 / 40; sai tên riêng kéo xuống 40 / 30. Lỗi ở các lượt trong lịch sử gần như không ảnh hưởng. Đây là tương quan, nhưng đủ để ưu tiên: **giảm lỗi tên riêng ở lượt cuối** (bản ASR có TTS của Huy nhắm đúng việc này) và **SFT v1 học trên transcript có lỗi**.

### Repo và Docker

- **PR #7 (`huy/asr-tts`) đã merge** (`980967e`): `training/asr/synth_text.py` (câu TTS chỉ sinh từ `train_ids`, thay tên / địa điểm / số ngẫu nhiên), `kaggle_asr.py --tts-texts` / `--synth-from`, `finetune_asr.py --extra-manifest`, `kaggle_asr.py --eval-ids`. VieNeu-TTS-v3-Turbo: Apache-2.0, công bố 5/6/2026 (gói `vieneu` 3.8.3: 23/9/2026), chỉ dùng sinh dữ liệu (luật 5). Gỡ xung đột: giữ một bản `--eval-ids`, bỏ `analysis/splits/train_half_a/b.txt`, dùng `oof_fold_a/b.txt`. Huy: lần sau làm tiếp thì `git switch main && git pull`.
- **Docker** (`07a6cb4`): image `lifemate:sft-v0` có sẵn ASR 2 epoch + SFT v0 (build: `docker build --build-context models=../models -t lifemate:sft-v0 .`, trọng số ở `models/` của workspace, ngoài repo), bỏ 8,2 GB cache uv. Kiểm tra trong container `--network none` đạt: thư viện, GPU, cả hệ 4,786B tham số (luật 6), tự nhận split, ASR. LLM 4B chạy thật để buổi thuê GPU (4–5/11).

### Việc tiếp theo

- **Phong:** gửi kết quả phân tích lỗi SFT v0 (bộ gold 75 s) và PR dữ liệu v1 (function masking, nén schema giữ mô tả, đọc transcript chia đôi). Sáng 1/11 chốt thành phần v1 rồi train.
- **Huy (làm tay, không cần Claude):** khi kernel ASR + TTS xong, tạo Kaggle Dataset từ output (Private, share `mattmoon31` quyền Can view, chỉ để thư mục mô hình có `config.json`) và nhắn Trí tên dataset; Trí đo cả pipeline với SFT v0 rồi so với 50,76 (nhất là unseen 38,18).
- **Claude bên Trí (thay Huy tới 3/11):** đo bản ASR có TTS khi có dataset; chọn hướng cải thiện ASR tiếp theo theo bảng lỗi ở trên.

## 31/10/2026 (rạng sáng) — SFT v0 vào pipeline, nộp lần 2: 47,06 public

### Số đo trên Kaggle T4 (300 mẫu val)

| Cấu hình | Giới hạn | Điểm (seen / unseen) | Giây/mẫu TB / chậm nhất | Vượt 30 giây |
|---|---|---|---|---|
| Agent nhánh prefill, hệ số an toàn 1,05 (PR #5), transcript đúng | 25 s | 24,58 (21,03 / 29,99) | 14,5 / 23,8 | 0 |
| SFT v0 + agent hệ số 1,05, transcript đúng | 25 s | 54,18 (56,05 / 51,33) | 13,0 / 23,7 | 0 |
| SFT v0 + agent hệ số 1,05, transcript đúng | 75 s | 63,38 (69,08 / 54,71) | 15,1 / 45,3 | (đo chất lượng) |
| ASR 2 epoch + agent gốc `1ed316a` | 75 s | 20,83 (20,44 / 21,42) | 18,0 / 45,9 | (đo chất lượng) |
| **Nộp lần 2:** ASR 2 epoch + SFT v0 + agent hệ số 1,05 | 75 s | **50,76 (59,03 / 38,18)** | 17,7 / 49,9 | (đo chất lượng) |

**Đã nộp lần 2 lúc 2:57 ngày 31/10: 47,06 điểm public** (G1: 23,67). File nộp chạy trên Kaggle T4 với `--time-limit 75` (634 dòng, 0 lỗi, `--validate` sạch), commit `fd09950`, code suy luận giống hệt `main` (`57f22ba`). Mô hình SFT v0: repo HF private `zac2026-lifemate/agent-qwen3-4b-sft-v0` (`merged/` để chạy, `adapter/` để train tiếp, `logs/`), Kaggle Dataset `phonlm/zac2026-agent-qwen3-4b-sft-v0`. Số chi tiết trong `analysis/runs.csv`.

### Repo

- PR #5 (agent tính thời gian prefill, hệ số an toàn 1,05) và PR #6 (code SFT trong `training/agent/`) đã merge vào `main` (`f14daac`, `57f22ba`). PR #6 đóng tay vì nhánh đích là `phong/prefill-budget`.
- Nhánh mới tách từ `main` mới. Prompt của SFT v0 dựng bằng `lifemate/agent.py` (khác `main` chỉ ở `SPEED_SAFETY`), nên mọi thay đổi phần dựng prompt trong `agent.py` đều phải train lại mô hình.

### Rút ra

1. **SFT là đòn bẩy lớn nhất:** cả pipeline tăng từ 20,83 lên 50,76 trên val, public từ 23,67 lên 47,06.
2. **ASR làm mất 12,6 điểm** (transcript đúng 63,38, qua ASR còn 50,76); riêng nhóm app chưa thấy mất 16,5, app đã thấy mất 10,1. Đây là phần mất lớn nhất hiện nay.
3. **T4 chậm làm SFT v0 mất 9,2 điểm** (54,18 ở 25 s so với 63,38 ở 75 s; agent gốc chỉ mất 2,3) vì mô hình SFT gọi tool nhiều lượt hơn, và prefill prompt dài trên T4 rất chậm (không có FlashAttention, Hồ sơ mục 7). A30 có FlashAttention nên nhiều khả năng lấy lại phần lớn, nhưng chưa đo. Kế hoạch đã có việc thuê GPU 24 GB để chạy thử Docker (Hồ sơ mục 9, giai đoạn 3); đề xuất làm sớm, khoảng 4–5/11, sau buổi Zoom 3/11 với BTC.
4. **App chưa thấy là điểm yếu:** unseen của val 38,18 so với seen 59,03. Public test có 11 app không có trong train (Hồ sơ mục 3) và điểm public (47,06) thấp hơn val (50,76), ngược với G1; khớp với điểm yếu này. Vẫn chọn thay đổi theo điểm unseen của val, không theo public. Không đưa schema, tên tool hay dữ liệu gì của 11 app public test vào dữ liệu train (luật 4).

### Ưu tiên tới G2 (6/11)

- **Phong (SFT v1):** trên T4 mỗi lần train khoảng 7,5 giờ cộng 1 giờ đo, nên trước 6/11 chỉ train được 1 lần, cùng lắm 2; v0 giữ làm dự phòng.
  1. Phân tích lỗi SFT v0 trên bộ transcript đúng 75 s (không lẫn mẫu bị cắt vì hết giờ): sai tham số, chọn sai tool hay thiếu lời gọi; tách seen/unseen.
  2. Thành phần v1 (chốt sau bước 1): function masking (Hồ sơ mục 11, áp cho một phần mẫu, vẫn bỏ 4 app giữ riêng); nén schema kiểu an toàn, giữ nguyên mô tả tool và tham số; transcript có lỗi ASR thật (bản chia đôi của Huy, hoặc PhoWhisper gốc trộn một phần với transcript đúng). Thêm app giả lập (Hồ sơ mục 9) nếu kịp.
  3. Chưa train v1 khi chưa chốt thành phần; xem quota GPU Kaggle trước khi train. Sau v1 thì khóa phần dựng prompt trong `agent.py`.
  4. Chọn v1 thay v0 khi điểm cả pipeline trên val ở 75 s cao hơn, nhất là phần unseen, và trên T4 ở 25 s mẫu chậm nhất vẫn dưới 30 s.
- **Huy (ASR):**
  1. ASR giờ là chỗ lấy lại được nhiều điểm nhất. Bản ASR mới (vd. thêm audio TTS) chốt bằng điểm cả pipeline với SFT v0 ở 75 s, không chỉ WER: đưa `merged/` lên HF hoặc Kaggle Dataset rồi báo Trí, Trí chạy đo.
  2. Đề xuất cho SFT v1: transcript "chia đôi" cho `train_ids`: train LoRA ASR trên một nửa, nhận dạng nửa còn lại và ngược lại, xuất file `{id, transcript}` cho Phong. ASR hiện tại đã học trên chính `train_ids` nên chép lại train gần như không sai, không dùng được cho việc này. Chỉ `train_ids`, không dùng val hay public test. Báo Trí và Phong nếu không kịp.
  3. Phân tích lỗi ASR riêng trên nhóm unseen (tên riêng, từ riêng của app chưa thấy).
- **Trí:** đưa ASR 2 epoch + SFT v0 vào image Docker (khung đã chạy được từ 27/10) để kịp chạy thử trên GPU thuê; hỏi BTC ở buổi Zoom 3/11 (driver/CUDA, cách đo 30 giây); rà và đo mọi PR.

## 30/10/2026 (rạng sáng) — phân tích lỗi agent, bảng xếp hạng public, ưu tiên giai đoạn 2

### Số đo trên Kaggle T4 (300 mẫu val)

| Cấu hình | Điểm (seen / unseen) | Giây/mẫu TB / chậm nhất | Vượt 30 giây |
|---|---|---|---|
| Agent `1ed316a`, transcript đúng | 23,57 (21,42 / 26,85) | 14,3 / 33,5 | 3 |
| Nhánh `phong/prefill-budget` (`59dc8c7`), transcript đúng | 23,58 (20,48 / 28,31) | 13,9 / 23,3 | 0 |
| **G1:** ASR medium + LoRA (lô 4) + agent `1ed316a` | 16,84 (14,77 / 20,00) | 15,0 / 35,2 | 3 |
| ASR zero-shot + agent `1ed316a` | 11,42 (10,44 / 12,91) | 15,2 / 37,8 | 7 |

**Đã nộp G1 lúc 2:17 ngày 30/10: 23,67 điểm public** (lần nộp thử không gọi tool: 5,99). Điểm public cao hơn val local (16,84) với cùng cấu hình, trong khi lần nộp thử thì khớp (val 6,00, public 5,99): nhiều khả năng public test dễ hơn tập val tách từ train. Đội theo dõi qua các lần nộp sau; không phân tích nội dung public test để chỉnh tập val (luật 4).

G1 nộp đúng dòng in đậm. Public test đã chạy xong (634 dòng, 0 lỗi, `--validate` sạch) và PR #3 đã merge vào `main` lúc 2:15 sáng 30/10 (commit `e1699b9`), code suy luận giống hệt bản tạo file nộp. Phong: merge `main` mới vào các nhánh đang làm (`phong/prefill-budget`, `phong/sft-v0`) trước khi mở PR, để PR chỉ còn phần thay đổi mới.

### Bảng xếp hạng public: không dùng làm chuẩn

Các đội đầu bảng đạt 95–98 điểm, và ngay ngày đầu mở đề (26/10) đã có 96,39. Bảng public chỉ chấm file mỗi đội tự nộp; các luật bắt buộc (offline, LLM dưới 5B, 30 giây/mẫu trên A30, không gán nhãn tay cho test) chỉ được kiểm khi BTC chạy lại Docker trên private test. Đội không làm bất cứ cách nào trái luật 4 và 5 để đuổi theo số public; mục tiêu là điểm val thật, đo đúng luật.

### Agent đang mất điểm ở đâu (transcript đúng, 247/300 mẫu sai)

| Nguyên nhân | Số mẫu | Cách lấy lại |
|---|---|---|
| Nộp thiếu lệnh ghi vì bị cắt khi hết giờ trên T4 (agent còn định gọi tiếp) | 72 | Máy chấm A30 nhanh hơn nhiều; nhánh prefill; nén schema |
| Nộp thiếu lệnh ghi vì agent tự dừng | 52 | LoRA SFT |
| Sai tham số lệnh ghi / lệnh đọc (nhãn của `analysis/error_report.py`) | 81 / 78 | LoRA SFT, `env.validate` trước khi gọi |
| ASR (từ 23,57 xuống 16,84) | khoảng 6,7 điểm | Epoch 2, ưu tiên tên riêng và số |

Tự xuất báo cáo lỗi trên máy mình (file chứa dữ liệu train, không gửi qua Zalo hay git): `uv run python analysis/error_report.py --root ../data/lifemate/train+public_test --submission <file nộp trên val> --ids analysis/splits/val_ids.txt --out outputs/errors.md`.

Đã đo: cấu hình G1 với `--time-limit 75` được **19,10** (seen 17,52 / unseen 21,50), không mẫu nào chạm 75 giây, so với 16,84 khi giới hạn 25 giây. Vậy T4 chậm chỉ làm mất khoảng 2,3 điểm; phần lớn điểm còn thiếu là do chất lượng agent và ASR. Cách đo từ nay: đo **chất lượng** trên T4 bằng `--predict-args "--time-limit 75"` (gần với máy chấm A30 nhanh hơn), còn **tốc độ** đo riêng bằng giới hạn mặc định 25 giây (đếm số mẫu vượt 30 giây). Ghi cả hai vào `analysis/runs.csv`.

### Ưu tiên giai đoạn 2 (31/10 → 6/11)

- **Phong:** (1) sau khi nộp G1, push `phong/prefill-budget` và mở PR; (2) bắt đầu ngay LoRA SFT cho Qwen3-4B trên quỹ đạo của `train_ids` (không dùng mẫu val hay test để train), đây là đòn bẩy lớn nhất; (3) nén schema, PR riêng; (4) hệ số an toàn 1,15 → 1,05 chỉ giữ khi đo trên val có lợi.
- **Huy:** (1) epoch 2 cho medium + LoRA; (2) giảm lỗi tên riêng và số (vd. sinh thêm audio TTS có tên người, số tiền, giờ); (3) merge PR #2 khi Huy rảnh. Chi tiết cho ngày 30/10:
  - PR #2: **đã merge vào `main`** (commit `7e0a305`). Mặc định không đổi: chép lời 61 file audio val giống hệt bản trước. Huy merge `main` mới vào nhánh `huy/asr-vocab` trước khi mở PR gợi ý từ vựng.
  - Epoch 2: **xong**: Trí chấm lại được WER lượt cuối 12,0% (CER 7,1%), đã cập nhật Kaggle Dataset `mattmoon31/zac2026-asr-phowhisper-medium-lora` lên bản này (kernel mới tự dùng bản mới nhất). Quy ước cũ: chỉ thay bản đang dùng khi WER lượt cuối trên val thấp hơn 13,2% (cách đo như cũ, tách seen/unseen). Nếu tốt hơn: đưa bản `merged/` mới lên repo HF `zac2026-lifemate/asr-phowhisper-medium-lora` rồi báo Trí cập nhật Kaggle Dataset.
  - Phân tích lỗi của medium + LoRA theo loại từ (từ khóa hành động, tên riêng, số, từ tiếng Anh/mã), như bảng đã làm cho bản gốc, để biết sau LoRA còn sai nhiều nhất ở đâu.
  - Gợi ý từ vựng: **PR #4 đã merge** (commit `e111cf6`, mặc định tắt); `predict.py` bật bằng `LIFEMATE_ASR_VOCAB=1` (commit `fe60f14`). Kết quả cả pipeline trên T4 (300 mẫu val, `--time-limit 75`): ASR 2 epoch không gợi ý **20,83** (seen 20,44 / unseen 21,42), tăng 1,7 so với ASR 1 epoch (19,10); bật gợi ý chỉ được 19,49 (unseen giảm từ 21,42 xuống 19,24). **Gợi ý từ vựng để tắt**; lần nộp tới dùng ASR 2 epoch.
  - (Mô tả ban đầu) Thử gợi ý từ vựng (Hồ sơ mục 14.4) chỉ bằng thông tin có trong input của mẫu: `context.user_profile` (name, home_address, work_address, city), tên app trong `installed_apps`, tên người và địa điểm trong `tool_results` của lịch sử. Đưa vào Whisper qua `prompt_ids` (Transformers) hoặc `initial_prompt`/`hotwords` (faster-whisper). Chỉ giữ khi WER (nhất là tên riêng) trên val giảm thật và transcript không bị lặp lại đoạn gợi ý. Cần thêm tham số tùy chọn cho `transcribe()` (vd. `transcribe(paths, vocab=None)`, vẫn chạy như cũ khi không truyền); báo Trí để `predict.py` truyền vào.
  - Luôn: chỉ train trên `train_ids`, val chỉ để đo, không dùng public/private test (luật 4).
- **Trí:** rà và merge PR, đo mọi thay đổi trên T4, ghi `analysis/runs.csv`.

## 29/10/2026 (tối) — đính chính cách đặt bộ nhớ cho vLLM

Mục bên dưới từng ghi "thay `gpu_memory_utilization` bằng `kv_cache_memory_bytes`". Như vậy là thiếu, Phong phát hiện khi chạy thử. Lúc khởi động, vLLM 0.32 luôn kiểm tra bộ nhớ GPU còn trống có ít nhất `gpu_memory_utilization` × tổng bộ nhớ (mặc định 0.9), kể cả khi đã đặt `kv_cache_memory_bytes`. ASR nạp trước chiếm khoảng 1,9 GB, nên để mặc định 0.9 thì vLLM không khởi động được.

Cách đặt đúng: giữ `gpu_memory_utilization` (vd. 0.8, đủ thấp để qua bước kiểm tra khi ASR đã nạp) và đặt thêm `kv_cache_memory_bytes` khoảng 2,5 GiB nếu muốn KV cache cùng cỡ trên T4 và A30. Khi có `kv_cache_memory_bytes`, cỡ KV cache lấy theo giá trị này; `gpu_memory_utilization` chỉ còn dùng cho bước kiểm tra lúc khởi động.

Thêm một đính chính (Huy phát hiện): Qwen3-ASR-1.7B thực tế có 2,04B tham số (HF ghi 2,35B), cộng Qwen3-4B (4,02B) là trên 6B nên vi phạm luật 6. Bản 0.6B hợp lệ nhưng WER gốc 34,5%, kém PhoWhisper-medium. Hồ sơ mục 11 đã sửa. Đội chốt ASR là PhoWhisper-medium + LoRA của Huy (WER val 13,2–13,3%).

## 29/10/2026 — môi trường CUDA 12.9, đo trên Kaggle T4, bài học từ Zalo AI Summit 2025

### Việc làm ngay (cả hai)

1. Commit việc đang dở trên nhánh của mình.
2. Lấy `main` mới, đứng ở nhánh của mình (Huy: `huy/asr-v2`, Phong: `phong/agent-zeroshot`): `git fetch origin && git merge origin/main`. Trí đã thử merge `huy/asr-v2` với `main`: không xung đột.
3. Cài lại môi trường vì torch đổi sang bản CUDA 12.9 (tải lại khoảng 3 GB):
   - Huy: `uv sync --extra asr --extra dev`
   - Phong: `uv sync --extra agent --extra dev`
4. Kiểm tra: `uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` phải in `2.13.0+cu129 True`.
5. Nếu merge báo xung đột ở `uv.lock`: giữ cả hai phần thay đổi trong `pyproject.toml`, chạy `uv lock` để tạo lại, không sửa tay `uv.lock`.

### Đã thay đổi trong repo

| Thay đổi | Ý nghĩa | Chi tiết |
|---|---|---|
| torch, torchvision, torchaudio, torchcodec và vLLM chuyển sang bản CUDA 12.9 | BTC chưa cho biết driver máy chấm; CUDA 13 cần driver từ 580, CUDA 12.9 chạy từ driver 525.60.13 | Hồ sơ mục 2 |
| `scripts/kaggle_t4.py` | Chạy `predict.py` trên Kaggle T4 bằng một lệnh: kernel private, chạy đúng commit HEAD của nhánh, tải kết quả về `outputs/kaggle/<slug>/`; không cần notebook hay token GitHub trên Kaggle | `HUONG_DAN_NOP_CODE.md` bản 4 |
| `kaggle_t4.py --env TÊN=GIÁ_TRỊ` | Truyền biến môi trường cho `predict.py` trên Kaggle, vd. `--env LIFEMATE_ASR_BATCH=4` | `--help` của script |
| Bảng cấu hình an toàn, số đo T4, bài học Zalo AI Summit | Tóm tắt ở dưới | Hồ sơ mục 2, 7, 15 |

### Cấu hình an toàn cả đội dùng chung (đến khi BTC trả lời)

- Mô hình: Qwen3-4B-Instruct-2507 (LLM) và PhoWhisper-medium (ASR), tổng khoảng 4,8B tham số.
- Kiểu số float16 cho cả ASR và LLM trên mọi máy: T4 không có bf16, còn A30 chạy fp16 nhanh như bf16, nên số đo trên T4 dùng đúng kiểu số của máy chấm.
- Greedy, temperature 0, seed cố định; vLLM `max_model_len=16384`.
- Một GPU, xử lý tuần tự từng mẫu; nạp và làm nóng mô hình trước vòng lặp.

### Số đo trên Kaggle T4 (vLLM 0.32, fp16, sau khi làm nóng)

| Phép đo | Kaggle T4 |
|---|---|
| ASR PhoWhisper-medium, 634 mẫu public | trung bình 1,98 giây/mẫu, chậm nhất 5,22 giây |
| Sinh token | 19 token/giây (ngữ cảnh ngắn), 12 token/giây (ngữ cảnh 10k token) |
| Prefill 10k token: chưa có cache / đã có prefix cache | 42 giây / 0,3 giây |
| Nạp vLLM / làm nóng | 165 giây / 57 giây |
| Đỉnh bộ nhớ ASR ở mẫu 13 file audio | 3,9 GB với lô 16 / 2,3 GB với lô 4 |

Prefill chậm vì T4 không có FlashAttention; A30 có nên sẽ nhanh hơn nhiều, Trí sẽ đo lại trên GPU Ampere. Trên T4, vLLM với `gpu_memory_utilization=0.8` chiếm khoảng 11,7 GiB nên ASR lô 16 hết bộ nhớ ở mẫu nhiều audio: chạy chung thì đặt `LIFEMATE_ASR_BATCH=4`.

### Bài học từ Zalo AI Summit 2025 (chi tiết ở Hồ sơ mục 15)

- Vô địch RoadBuddy ZAC 2025 (CtelAI, 0,713) chỉ hơn đội nhì 0,008; bằng điểm thì xét thời gian. Từng điểm và từng giây đều có giá trị.
- Đội dẫn vòng loại AeroEyes thua khi bay thật vì nhận nhầm. Với LifeMate, một lệnh ghi thừa hay sai làm lệch state hash và mẫu đó mất trọn điểm; private test có app mới, nên chọn thay đổi theo điểm phần unseen của val chứ không theo điểm public.
- Zalo dùng mô hình nhỏ fine-tune cho sản phẩm thật: mô hình 3B/7B làm phân loại ý định và trích xuất thông tin ngang mô hình 70B; mọi mô hình NLP trong trợ lý giọng nói Kiki Auto chỉ khoảng 0,1B tham số.
- Dữ liệu train của Zalo do LLM lớn sinh, LLM tự kiểm rồi người kiểm lại; luôn có một lớp luật để sửa nhanh ca lỗi và một bước kiểm tra trước khi trả kết quả.
- Đổi một chữ trong prompt hay đổi phiên bản mô hình là kết quả có thể đổi: chấm lại đủ 300 mẫu val sau mỗi thay đổi.

### Việc của Huy (A)

- Tiếp tục `huy/asr-v2` (chuẩn hóa số), mục tiêu WER dưới 20%.
- Tách WER theo giọng thật và giọng tổng hợp, theo vùng miền nếu dữ liệu có nhãn.
- Rà các mô hình ASR mới: giấy phép OSI, công bố trước 26/10/2026, cả hệ dưới 6B tham số (LLM đã chiếm khoảng 4B); so với PhoWhisper-medium trên 300 mẫu val.
- Khi sinh audio bằng TTS, dùng giọng cả 3 miền.
- ASR chạy chung GPU với vLLM: khi ghép G1, Trí đặt `LIFEMATE_ASR_BATCH=4`. Nếu đổi cách gom lô trong `asr.py`, giữ đỉnh bộ nhớ ở mẫu 13 file không quá khoảng 2,5 GB.
- Đo trên Kaggle T4 (cần Trí thêm bạn vào dataset Kaggle trước): `uv run python scripts/kaggle_t4.py --split train --ids analysis/splits/val_ids.txt --slug lifemate-t4-val-huy --no-smoke`.

### Việc của Phong (B)

- Sáng 29/10: push `phong/agent-zeroshot`, mở Pull Request theo mẫu, nhắn Trí. Chỉ sửa `lifemate/agent.py` và file trong `analysis/`.
- LLM dùng `dtype="float16"`. Đặt thêm `kv_cache_memory_bytes` khoảng 2,5 GiB (đủ 16.384 token) để KV cache có cùng cỡ trên T4 và A30, nhưng vẫn phải giữ `gpu_memory_utilization` (vd. 0.8): xem đính chính 29/10 ở đầu file.
- `warmup()` chạy thử một prompt dài và một lượt sinh, để Triton biên dịch kernel trước khi tính giờ từng mẫu.
- Prompt: chỉ đưa tool của app đã cài, nén schema, phần chung cố định ở đầu để trúng prefix cache, giới hạn số token sinh mỗi bước.
- Chạy val trên Kaggle thêm `--env LIFEMATE_ASR_BATCH=4`.
- Giai đoạn 2 (LoRA): dữ liệu chưng cất từ LLM lớn, kiểm tự động bằng schema tool (`env.validate` với app có trong `zaic_tools`), người xem ngẫu nhiên vài chục mẫu trước khi train; xem thêm các bộ tool-calling công khai ở Hồ sơ mục 11 (ToolACE, APIGen-MT). Không dùng mẫu public hay private test để train (luật 4).
- Rà các LLM dưới 5B mới (OSI, công bố trước 26/10/2026) xem có bản nào tốt hơn Qwen3-4B-Instruct-2507.

### Mốc gần nhất

| Ngày | Việc |
|---|---|
| 29/10 | Phong mở PR agent zero-shot; Trí chấm trên transcript đúng và transcript ASR, đo bộ nhớ chung |
| 30/10 | Trí ghép ASR + agent, chạy public test trên Kaggle T4, nộp lần đầu (G1) |
| 31/10 → 6/11 | Giai đoạn 2: Huy giảm WER, Phong LoRA và nén schema; đóng băng tính năng ngày 6/11 (G2) |
