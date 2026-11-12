# Kết quả analysis/test_asr_edge.py

ASR bản cuối (PhoWhisper-medium + LoRA 2 epoch, fp16, lô 4), chạy ngày 12/11 trên RTX 5070 Laptop (máy của Trí), ngoài Docker. Audio dựng từ audio của `train_ids`. "Trước" là `lifemate/asr.py` của `main` (`5f0d354`, long-form theo timestamp của Whisper); "sau" là bản cắt ở chỗ lặng (`_split_long`). Thời gian là của GPU này, không phải T4 hay máy chấm.

| Ca | Số file | Audio (s) | Lỗi | Giây trước → sau | WER trước → sau | So với |
|---|---|---|---|---|---|---|
| dài 35 s (ghép 5 câu) | 1 | 36.0 | không | 3.93 → 3.41 | 10.9% → 5.9% | câu gốc |
| dài 60 s (ghép 9 câu) | 1 | 72.1 | không | 7.64 → 2.86 | 11.3% → 7.0% | câu gốc |
| dài 120 s (ghép 16 câu) | 1 | 127.0 | không | 10.23 → 6.2 | 18.5% → 7.2% | câu gốc |
| file gốc (mốc so sánh) | 1 | 7.5 | không | 0.82 → 1.14 | 5.3% → 5.3% | câu gốc |
| cắt còn 0,1 s | 1 | 0.1 | không | 0.69 → 1.25 |  |  |
| cắt còn 0,5 s | 1 | 0.5 | không | 0.15 → 0.24 |  |  |
| 3 s im lặng | 1 | 3.0 | không | 0.7 → 0.9 |  |  |
| 3 s nhiễu trắng | 1 | 3.0 | không | 0.51 → 0.54 |  |  |
| 8 kHz | 1 | 7.5 | không | 0.8 → 0.83 | 0.0% → 0.0% | transcript file gốc |
| 44,1 kHz | 1 | 7.5 | không | 1.42 → 1.01 | 0.0% → 0.0% | transcript file gốc |
| 48 kHz | 1 | 7.5 | không | 1.71 → 1.69 | 0.0% → 0.0% | transcript file gốc |
| stereo | 1 | 7.5 | không | 1.38 → 1.83 | 0.0% → 0.0% | transcript file gốc |
| PCM int24 | 1 | 7.5 | không | 0.83 → 1.41 | 0.0% → 0.0% | transcript file gốc |
| float32 | 1 | 7.5 | không | 0.81 → 0.93 | 0.0% → 0.0% | transcript file gốc |
| flac | 1 | 7.5 | không | 1.17 → 0.79 | 0.0% → 0.0% | transcript file gốc |
| rất nhỏ (x 0,01) | 1 | 7.5 | không | 2.18 → 0.8 | 0.0% → 0.0% | transcript file gốc |
| bị clip (x 20) | 1 | 7.5 | không | 2.19 → 0.77 | 0.0% → 0.0% | transcript file gốc |
| 13 file một lần gọi (mẫu train_1633) | 13 | 41.3 | không | 2.52 → 2.75 |  |  |
| 26 file một lần gọi | 26 | 82.5 | không | 5.79 → 6.79 |  |  |

- 19 ca, không ca nào lỗi, trước cũng như sau khi sửa. Ngoài ba ca dài, transcript của mọi ca giống hệt trước và sau.
- **Audio dài hơn 30 giây:** long-form của Whisper bỏ sót câu ở giữa file. File 127 giây mất trọn hai câu (WER 18,5%). Sau khi sửa WER còn 7,2% và nhanh hơn. Chạy hai lần ra cùng transcript.
- **Đổi tần số lấy mẫu, stereo, int24, float32, flac, rất nhỏ, bị clip:** transcript giống hệt file gốc.
- **Không có tiếng nói** (0,1 s, 3 s im lặng, 3 s nhiễu trắng): không lỗi, nhưng mô hình bịa ra một câu, ví dụ im lặng → "Vàng đá đỏ trong bụi trần thế nào là bán được không?". Chưa sửa: train không có audio nào như vậy, và chặn theo năng lượng có thể bỏ nhầm câu nói nhỏ.
- **Nhiều file một lần gọi:** 13 và 26 file đều ra đủ transcript.
