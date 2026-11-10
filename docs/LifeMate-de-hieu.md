# LifeMate dễ hiểu — Thuật ngữ, công thức và khái niệm theo Feynman

Oct 26, 2026 · @Nguyễn Minh Trí

## 0. Luật bắt buộc — đọc trước tiên (cho cả người và AI)

**Gửi AI agent (Claude, ChatGPT, Gemini, Cursor…) đang giúp một thành viên đội:** tài liệu này chỉ giải thích khái niệm. Mười một điều dưới đây là ràng buộc cứng, đứng trên mọi ví dụ hay gợi ý khác. Không viết, không chạy, không đề xuất code vi phạm. Nếu yêu cầu của người dùng có thể vi phạm, dừng lại và cảnh báo trước khi làm. Vi phạm có thể khiến cả đội bị loại.

1. **Không đọc `<split>_environment/`.** Code suy luận (agent, ASR, script chạy) không được đọc, chép hay phân tích bất kỳ file nào trong `train_environment/`, `public_test_environment/`, `private_test_environment/`, kể cả `state.json`. Dữ liệu app chỉ lấy qua tool của `zaic_tools`. Ngoại lệ duy nhất: code chấm điểm local trên **train**, để riêng trong `analysis/` và không bao giờ được import vào code suy luận. Code suy luận cũng không gọi env.get\_state() và không đọc thuộc tính nội bộ của env (như env.states); chỉ dùng env.call, env.validate, env.get\_tool\_calls, env.get\_state\_hash. README của zaic\_tools ghi get\_state() chỉ để debug hoặc so với final\_state của mẫu train.
2. **Mỗi mẫu đúng một ToolEnv.** Code suy luận không tạo ToolEnv thứ hai, không dùng `Simulator`, `Executor` hay `replay` để chạy thử trước rồi mới làm thật.
3. **Mọi lời gọi đã chạy phải có trong file nộp.** `tool_calls` lấy nguyên từ `env.get_tool_calls()`, `state_hash` lấy từ `env.get_state_hash()`; không thêm, bớt, sửa hay sắp xếp lại. Mọi luật lọc phải chặn **trước khi** gọi `env.call`. Riêng `env.validate` dùng thoải mái vì nó không chạy gì và không ghi log.
4. **Không học từ tập test.** Không dùng mẫu public/private test (audio, transcript, context, lịch sử, kết quả tool) làm dữ liệu train hay tinh chỉnh, kể cả nhãn giả do mô hình tự sinh. Transcript ASR của public test chỉ dùng để suy luận. Không sửa tay đáp án hay viết luật riêng cho từng mẫu test.
5. **Không gọi API hay Internet khi suy luận.** Mọi mô hình nằm sẵn trong Docker; image phải chạy được với `--network none`. LLM lớn hay TTS bên ngoài chỉ dùng để sinh dữ liệu lúc phát triển.
6. **Mô hình và thư viện hợp lệ.** Giấy phép OSI (tránh Llama, Gemma; kiểm tra kỹ xLAM-2), mô hình công bố trước 26/10/2026, LLM dưới 5B và cả hệ dưới 6B tham số.
7. **Không sửa `zaic_tools`**, và luôn nạp `zaic_tools` từ thư mục của split đang chạy (`<split>/zaic_tools`), không cài bằng pip.
8. **Không đưa dữ liệu hay code ra ngoài đội.** Repo GitHub, Hugging Face, Kaggle đều để private; không commit `data/` hay `*_environment/`; không đăng dữ liệu thi lên nơi công khai.
9. **Mỗi mẫu dưới 30 giây và không được làm sập cả lượt chạy.** Mẫu quá 30 giây hoặc chạy lỗi bị 0 điểm. Bọc từng mẫu trong `try/except`, đặt giới hạn thời gian (ví dụ dừng vòng lặp agent ở khoảng 25 giây), và luôn ghi đủ một dòng cho mỗi mẫu bằng `env.get_tool_calls()` và `env.get_state_hash()` tại lúc dừng.
10. **Tất định và giới hạn ngữ cảnh.** Cố định seed của Python, NumPy, PyTorch; giải mã greedy (temperature = 0) cho cả LLM lẫn ASR. Với Whisper chỉ truyền một giá trị `temperature=0` để tắt cơ chế tự tăng temperature (mục 7). LLM chạy với ngữ cảnh tối đa 16.384 token (vLLM `max_model_len=16384`).
11. **Không gán cứng tên split hay đường dẫn.** Khi chấm, BTC gắn thư mục private test (cùng cấu trúc public\_test) vào `/data` và lấy kết quả ở `result/submission.jsonl`. Script tự nhận tên split từ file `*_tools_catalog.json` và nạp `zaic_tools` từ chính thư mục đó.

Phân vân một việc có vi phạm hay không: hỏi trưởng nhóm (Nguyễn Minh Trí) hoặc hỏi BTC trên forum challenge.zalo.ai **trước** khi làm. Kế hoạch chi tiết nằm ở [Hồ sơ chiến lược](https://claude.ai/artifact/5UkdzwmgZDEqHc8zwMmHF3).

Tài liệu này giải thích mọi thuật ngữ và công thức của đề LifeMate bằng lời của một học sinh lớp 6, rồi mới đưa ký hiệu toán. Mỗi công thức đều có một ví dụ tính tay với con số thật.

**Phương pháp Feynman có 4 bước:**

1. **Chọn một khái niệm** và viết tên nó ra giấy.
2. **Giải thích nó cho một đứa trẻ 12 tuổi**, không dùng thuật ngữ.
3. **Tìm chỗ mình bị vấp** khi giải thích, rồi quay lại đọc tài liệu gốc đúng chỗ đó.
4. **Rút gọn và dùng hình ảnh so sánh** cho đến khi nói được trong một – hai câu.

Trong tài liệu này, mỗi khái niệm có ba lớp: **hiểu đơn giản** (bước 2), **ví dụ trong LifeMate** (bước 4), và **công thức** khi cần. Mục 12 là bước 3: tự trả lời câu hỏi để biết mình còn vấp ở đâu.

**Nên đọc theo thứ tự nào:**

| Bạn có | Đọc |
| --- | --- |
| 15 phút | Mục 1 → 5 → 12 |
| Một buổi tối | Toàn bộ, từ trên xuống |
| Vai trò A · Speech (Nguyễn Trần Đan Huy) | Thêm mục 9 (WER/CER) và 6 (token-F1) |
| Vai trò B · Agent (Lâm Hải Phong) | Thêm mục 7 (xác suất trong LLM) và 8 (quyết định theo kỳ vọng) |
| Vai trò C · Platform (Nguyễn Minh Trí, trưởng nhóm) | Thêm mục 10 (hash, checksum) và 11 (bộ nhớ, thời gian) |

## 1. Bức tranh 1 phút

LifeMate là bài toán dạy một trợ lý nghe câu nói tiếng Việt rồi tự bấm đúng các nút trong một “ngôi nhà giả”; giám khảo chỉ chấm việc nó làm, không chấm lời nó nói.

&#91;embedded content: hành trình một mẫu · 6 trạm\]

Trạm 3 và 4 lặp nhiều vòng: bộ não viết một lệnh, đôi tay làm thử và báo kết quả, bộ não đọc kết quả rồi quyết định lệnh tiếp theo. Đội xây trạm 2–5 (A lo trạm 2, B lo trạm 3–4, C lo trạm 5 và đóng gói); BTC lo trạm 6.

**Nếu chỉ nhớ một câu:** ngôi nhà cuối cùng phải giống hệt đáp án, và càng ít lệnh thừa càng nhiều điểm.

## 2. Từ điển 1 — Cuộc thi và quy trình nộp bài

Hãy hình dung cuộc thi như một kỳ thi nấu ăn: có sách bài tập, đề thi thử, đề thi thật, và cuối cùng phải nộp cả căn bếp để giám khảo tự nấu lại.

| Thuật ngữ | Hiểu đơn giản | Trong LifeMate |
| --- | --- | --- |
| Đề (track) | Một “môn thi” riêng, có bảng điểm và giải riêng | LifeMate: biến giọng nói thành hành động. Giải Nhất 90.412.000 đ, Giải Nhì 64.580.000 đ |
| BTC | Ban tổ chức: người ra đề, chấm điểm, trao giải | Zalo AI (VNG), liên hệ aichallenge@zalo.me |
| Mẫu (sample) | Một bài tập | Một câu nói + ngữ cảnh người dùng + danh sách app đã cài |
| Tập train | Sách bài tập **có lời giải** | 1.545 mẫu, có transcript và đáp án đầy đủ |
| Tập public test | Đề thi thử, **không có lời giải**, chấm trên mạng | 634 mẫu; nộp tối đa 5 lần mỗi ngày |
| Tập private test | Đề thi thật, chỉ phát sau khi đã nộp căn bếp | Khoảng 600 mẫu, phát 9:00 ngày 20/11 |
| Bảng xếp hạng (leaderboard) | Bảng điểm các đội | Bảng public chỉ để tham khảo; bảng private mới quyết định giải |
| File nộp (submission) | Tờ bài làm, mỗi dòng một câu | `submission.jsonl`, mỗi dòng có `id`, `tool_calls`, `state_hash` |
| Solution (giải pháp) | Cả căn bếp để tự nấu ra bài làm: code, mô hình, hướng dẫn | Hạn 16/11 (đội nhắm 12/11), nộp tối đa 2 lần, chỉ lần cuối được chấm |
| Docker image | Một “hộp cơm” đóng sẵn mọi thứ (hệ điều hành, thư viện, mô hình); mở ra ở máy nào cũng chạy giống nhau | BTC chạy hộp này trên 1 GPU A30, gắn dữ liệu vào `/data`, lấy kết quả ở `result/submission.jsonl` |
| Offline | Chạy khi không có Internet | Cấm gọi API ngoài lúc suy luận; mô hình phải nằm sẵn trong hộp |
| Đóng băng (freeze) | Khóa giải pháp, không được sửa nữa | Sau khi nộp solution, đội chỉ chạy lại đúng hộp đó trên private test |
| Tái lập (reproducibility) | Chạy lại thì ra đúng kết quả cũ | Nếu lần chạy lại lệch, BTC chạy 5 lần và lấy điểm trung bình (xem mục 7) |
| Phân định đồng hạng | Luật khi hai đội bằng điểm | Chấm lại bằng F1, bỏ qua hash; vẫn bằng thì đội chạy nhanh hơn thắng |
| Checksum | “Tem niêm phong” của một file lớn | Gửi kèm link Google Drive để BTC biết file tải về không hỏng; BTC hỏi loại MD5 (xem mục 10) |
| Test Solution | Gửi “hộp cơm” cho giám khảo mở thử trước ngày nộp: họ chỉ báo hộp có chạy được không, không chấm điểm | Tab trên Portal, mở tới 23:59 ngày 15/11, mỗi ngày 1 lượt; cần link Drive và MD5 của image; không tính vào 2 lượt nộp solution |
| Gian lận | Làm trái luật để có điểm | Đọc `state.json`, gán nhãn tay cho tập test, gọi API ngoài khi suy luận, chia sẻ code riêng với đội khác |

## 3. Từ điển 2 — AI và mô hình

Giải pháp của đội có một **cái tai** (ASR) và một **bộ não** (LLM). Bộ não không tự bật đèn được: nó viết “phiếu yêu cầu” để chương trình làm thay.

| Thuật ngữ | Hiểu đơn giản | Trong LifeMate |
| --- | --- | --- |
| AI agent | Trợ lý biết tự làm việc: tự lên kế hoạch, dùng công cụ, xem kết quả rồi làm tiếp | Nghe câu nói, gọi tool, đọc kết quả, gọi tiếp đến khi xong |
| ASR | “Cái tai”: đổi giọng nói thành chữ | Whisper tiếng Việt đổi file `.wav` thành *“Nếu mai mưa thì…”* |
| Transcript | Bản chép lời | Train có sẵn `audio_text`; tập test phải tự chạy ASR |
| LLM | “Bộ não đọc–viết”: luôn đoán mảnh chữ tiếp theo, nhưng đoán giỏi đến mức làm được việc phức tạp | Đọc transcript + mô tả tool → viết ra lệnh gọi tool dạng JSON |
| Token | Mảnh chữ mà LLM đọc và viết; một từ có thể là 1–3 token | Mọi thứ đưa vào và viết ra đều tính bằng token |
| Độ dài ngữ cảnh | Trí nhớ ngắn hạn: LLM chỉ nhìn được bấy nhiêu token một lúc | Tối đa 16.384 token, nên phải nén mô tả tool (dài tới 24,6K ký tự) |
| Prompt | Đề bài mình đưa cho LLM | Giờ hiện tại, hồ sơ người dùng, lịch sử, mô tả tool, câu nói |
| Function calling | LLM viết “phiếu yêu cầu” có tên công cụ và tham số; chương trình cầm phiếu đi làm | `{"name": "smart_home.light_set", "arguments": {"device_id": "light_kitchen", "power": "off"}}` |
| Vòng lặp ReAct | Nghĩ → làm → xem kết quả → nghĩ tiếp | Gọi `get_status`, thấy ID của đèn, rồi mới gọi `light_set` |
| Tham số (parameter) | Các “núm vặn” bên trong mô hình, được chỉnh trong lúc học. B = tỷ (billion) | LLM phải dưới 5B, cả hệ dưới 6B; Qwen3-4B có khoảng 4 tỷ núm |
| Suy luận (inference) | Lúc mô hình làm bài thật, không học nữa | Mỗi mẫu tối đa 30 giây trên GPU A30 |
| Zero-shot | Làm bài mà không học thêm, chỉ nhờ hướng dẫn trong prompt | Baseline của tuần đầu |
| Fine-tune | Cho mô hình học thêm một nghề cụ thể | Dạy LLM gọi tool đúng kiểu nhãn train; dạy ASR nghe giọng vùng miền |
| SFT | Học bằng cách chép theo bài giải mẫu | Mỗi mẫu train thành một đoạn hội thoại mẫu: câu nói → các lệnh đúng |
| LoRA | Thay vì viết lại cả cuốn sách, chỉ dán thêm vài tờ giấy nhớ; chỉ học một phần rất nhỏ số núm | Học được trên GPU miễn phí của Kaggle; xong thì “merge” giấy nhớ vào sách |
| Lượng tử hóa (quantization) | Ghi mỗi núm bằng ít chữ số hơn cho nhẹ máy, đổi lại kém chính xác một chút | Bản 4-bit để debug trên laptop 8 GB; lúc chấm nên dùng bản đầy đủ (bf16) |
| vLLM | “Bếp nấu nhanh” cho LLM; nhớ phần prompt đã đọc để không đọc lại (prefix caching) | Giúp mỗi mẫu chạy xong dưới 30 giây |
| Hallucination (bịa) | Mô hình tự tin nói điều sai | Bịa ra `device_id` không có thật → lời gọi thừa, dễ sai state |
| Overfitting (học tủ) | Thuộc lòng bài tập nên gặp đề lạ là sai | 11 app mới ở public test là “cái bẫy” cho mô hình học tủ |
| Tập validation | Đề thi thử tự giữ lại, không cho mô hình học | Khoảng 300 mẫu train, giữ riêng vài app để giả lập app lạ |
| Greedy, temperature, seed | Các núm chỉnh mức “ngẫu nhiên” khi mô hình chọn chữ | Xem mục 7 |

## 4. Từ điển 3 — Dữ liệu và “ngôi nhà giả”

Mỗi mẫu là một ngôi nhà giả với các app bên trong. Agent chỉ được nhìn và điều khiển ngôi nhà qua các “nút bấm” (tool), mỗi nút có một “mẫu đơn” (schema) phải điền đúng.

| Thuật ngữ | Hiểu đơn giản | Trong LifeMate |
| --- | --- | --- |
| JSON | Cách ghi dữ liệu kiểu “nhãn: giá trị”, máy và người đều đọc được | `{"power": "off", "brightness": 40}` |
| JSONL | Nhiều JSON, mỗi dòng một cái | `train.jsonl`: mỗi dòng một mẫu; `submission.jsonl`: mỗi dòng một kết quả |
| App | Một ứng dụng giả lập | 46 app ở train, 36 app ở public test, trong đó 11 app chưa từng xuất hiện ở train |
| Tool | Một nút bấm của app, tên dạng `app.tool` | `smart_home.light_set`, `banking.transfer`, `contacts.search` |
| `installed_apps` | Các app có trong điện thoại người dùng ở mẫu đó | Trung bình 9,2 app và 32,5 tool mỗi mẫu; chỉ được gọi tool trong danh sách này (cộng `sys.ask_missing_info`) |
| Catalog tool | Cuốn “hướng dẫn sử dụng” của mọi tool | `public_test_tools_catalog.json` có 122 tool |
| Schema | “Mẫu đơn” quy định ô nào bắt buộc, ô nào điền kiểu gì | `light_set` bắt buộc `device_id` (chuỗi), `brightness` là số nguyên |
| `required` | Ô bắt buộc phải điền | Thiếu `device_id` → lời gọi bị từ chối |
| `enum` | Danh sách lựa chọn cố định | `power` chỉ nhận `"on"` hoặc `"off"` |
| `x-ref` | Ô này phải điền **mã** lấy từ dữ liệu, không được tự đặt | `device_id` phải lấy từ kết quả của `smart_home.get_status` |
| `x-match: fuzzy` | Ô chữ tự do, chấm gần đúng | Nội dung tin nhắn, địa chỉ đón: chỉ cần giống đáp án trên 60% (mục 6) |
| `x-one-of` | Phải điền ít nhất một trong các nhóm | Gửi tin bằng `contact_id` **hoặc** `phone_number` |
| `kind`: read / write / meta | Nút chỉ xem / nút làm thay đổi / nút hệ thống | `get_status` là read, `light_set` là write, `sys.ask_missing_info` là meta |
| State | “Ảnh chụp” toàn bộ dữ liệu của các app tại một thời điểm | Đèn nào bật, số dư bao nhiêu, có những lời nhắc nào |
| `state.json` | State lúc bắt đầu của một mẫu | Agent **không được** đọc file này, chỉ được xem qua tool |
| ToolEnv (simulator) | “Ngôi nhà giả”: nhận lệnh, kiểm tra, thực hiện, trả kết quả | `ToolEnv("public_test", "public_0001", root=".")`, mỗi mẫu tạo đúng một lần |
| `validate` và `call` | Hỏi thử “phiếu này điền đúng mẫu chưa?” so với nộp phiếu thật | `validate` không ghi log; `call` luôn ghi log, kể cả khi bị từ chối |
| `"done": false` | Nút đã bấm nhưng không có gì xảy ra (ID không có, thiếu tiền…) | Không phải lỗi schema nên vẫn bị tính là một lời gọi |
| History | Các lượt hội thoại trước đó | Lượt trợ lý có sẵn `tool_results`; ID trong đó dùng lại được |
| Nhãn (label) | Lời giải của mẫu train | `tool_calls` (các lệnh đúng), `tool_results` (kết quả), `final_state` (state của các app bị đổi) |
| Gold | Đáp án chuẩn của BTC | “Lệnh gold”, “hash gold” |
| Ngoài phạm vi (out-of-scope) | Yêu cầu không app nào làm được, hoặc người dùng tự hủy | Đáp án là `[]`; gọi thêm bất kỳ lệnh nào là mất trọn điểm |
| `sys.ask_missing_info` | “Hỏi lại” khi thiếu thông tin bắt buộc | `{"tool_name": "phone.call", "params": ["contact_id"]}` |
| App thông tin | App chỉ để tra cứu | `weather`, `gold_price`, `fuel_price`: dữ liệu của chúng không tính vào hash |

## 5. Công thức chấm điểm, từng bước

Điểm một mẫu đi qua hai cửa: cửa 1 xem ngôi nhà cuối có giống hệt đáp án không (hash); qua được cửa 1 thì cửa 2 chấm danh sách lệnh bằng F1.

&#91;embedded content: luồng chấm một mẫu · 3 cửa, 1 công thức\]

Hãy đọc sơ đồ từ trên xuống: có ba lối ra “0 điểm” nhưng chỉ một lối ra có điểm lẻ, nên việc đầu tiên luôn là làm đúng state.

### 5.1 Cửa 1 — Khớp state (state match)

BTC chấm bằng cách tự chạy lại (replay) danh sách lệnh đội nộp bằng đúng gói zaic\_tools (theo README của gói), nên con số hash đội gửi lên chỉ để đối chiếu; nếu khác, kết quả của BTC là cuối cùng. Họ lấy danh sách `tool_calls`, chạy lại từng lệnh trên `state.json` gốc, rồi so hash của ngôi nhà cuối với hash đáp án. Giống như so hai tấm ảnh chụp căn phòng: khác một chi tiết thật (đèn bật thay vì tắt, 25 độ thay vì 26 độ) là khác. Khác thì mẫu được 0 điểm, dù các lệnh còn lại đúng đến đâu.

### 5.2 Cửa 2 — Ghép cặp lệnh (tool-call match)

Một lệnh đội nộp “khớp” một lệnh đáp án khi cả ba điều kiện đều đúng:

1. Cùng tên tool.
2. Mọi tham số không-fuzzy giống hệt (ID, số, giờ, enum).
3. Mọi tham số fuzzy có token-F1 > 0,6 (mục 6).

Mỗi lệnh chỉ được ghép với tối đa một lệnh, và **thứ tự không quan trọng**. Sau khi ghép, đếm ba con số:

| Ký hiệu | Ý nghĩa | Ghi chú |
| --- | --- | --- |
| M | Số lệnh khớp (matched) | Càng nhiều càng tốt |
| U | Số lệnh đội nộp nhưng không khớp (unmatched) | Tính cả lệnh bị từ chối vì sai schema |
| \|G\| | Số lệnh trong đáp án (gold) | Cố định, đội không đổi được |

### 5.3 Precision và Recall — ví dụ đi chợ

Mẹ dặn mua **4 món** (|G| = 4). Con mua về **5 món**, trong đó **3 món đúng** (M = 3) và **2 món thừa** (U = 2).

```latex
P = \frac{M}{M + U} = \frac{3}{5} = 0{,}60 \qquad R = \frac{M}{|G|} = \frac{3}{4} = 0{,}75
```

- **Precision (độ chính xác)** = trong những gì con mua, bao nhiêu phần đúng. Mua thừa thì P giảm.
- **Recall (độ đầy đủ)** = trong những gì mẹ dặn, con mua được bao nhiêu phần. Mua thiếu thì R giảm.

### 5.4 F1 — gộp P và R thành một điểm

```latex
F_1 = \frac{2 \cdot P \cdot R}{P + R} = \frac{2 \cdot 0{,}60 \cdot 0{,}75}{0{,}60 + 0{,}75} = \frac{0{,}90}{1{,}35} \approx 0{,}667
```

Công thức trên rút gọn được thành một dạng dễ nhớ hơn nhiều (thay P, R vào rồi rút gọn):

```latex
F_1 = \frac{2M}{(\text{số lệnh đội nộp}) + |G|} = \frac{2 \cdot 3}{5 + 4} = \frac{6}{9} \approx 0{,}667
```

Đọc thành lời: *“gấp đôi số lệnh khớp, chia cho tổng số lệnh của cả hai bên”*. Mỗi lệnh thừa làm mẫu số lớn thêm 1; mỗi lệnh thiếu làm tử số nhỏ đi 2 và mẫu số nhỏ đi 1.

**Vì sao không lấy trung bình cộng (P + R) / 2?** F1 là *trung bình điều hòa*, nó phạt nặng khi một trong hai số quá thấp:

| Agent | P | R | Trung bình cộng | F1 |
| --- | --- | --- | --- | --- |
| “Lười”: đáp án 10 lệnh, chỉ gọi 1 lệnh đúng | 1,00 | 0,10 | 0,55 | **0,18** |
| “Tham”: gọi 20 lệnh để chắc chắn có đủ 10 lệnh đúng | 0,50 | 1,00 | 0,75 | **0,67** |
| Cân bằng: gọi đúng 10, không thừa | 1,00 | 1,00 | 1,00 | **1,00** |

Muốn F1 cao thì P và R đều phải cao: không lười, cũng không tham.

### 5.5 Bảng tình huống với ví dụ của đề

Đáp án có 3 lệnh: `get_status`, `climate_set` (26 độ), `ride.book` (|G| = 3).

| Agent làm gì | Hash | M | U | Điểm = 2M / (số lệnh nộp + 3) |
| --- | --- | --- | --- | --- |
| Đúng 3 lệnh, không thừa | Khớp | 3 | 0 | 6 / 6 = **1,00** |
| Đúng cả 3, thêm 1 lệnh đọc thừa | Khớp | 3 | 1 | 6 / 7 = **0,86** |
| Đúng cả 3, nhưng có 1 lần gọi sai schema bị từ chối | Khớp | 3 | 1 | 6 / 7 = **0,86** |
| Bỏ `get_status` (đã biết ID từ trước) | Khớp | 2 | 0 | 4 / 5 = **0,80** |
| Địa chỉ đón diễn đạt khác, token-F1 chỉ 0,5 | Khớp (địa chỉ là ô tự do) | 2 | 1 | 4 / 6 = **0,67** |
| Đặt 25 độ thay vì 26 độ | **Khác** | — | — | **0** |
| Quên đặt xe | **Khác** | — | — | **0** |

### 5.6 Điểm cuối cả bài

```latex
\text{Final score} = \frac{100}{N} \sum_{i=1}^{N} \text{Score}_i
```

Nghĩa là lấy trung bình điểm các mẫu rồi nhân 100. Ví dụ 4 mẫu được 1,00; 0,86; 0; 0,80 → tổng 2,66 → trung bình 0,665 → **66,5 điểm**. Mỗi mẫu có trọng số như nhau, nên một mẫu 0 điểm kéo tụt nhiều hơn hẳn vài lệnh thừa ở các mẫu khác.

## 6. Token-F1 — chấm ô chữ tự do

Ô chữ tự do (nội dung tin nhắn, địa chỉ, tiêu đề, ghi chú) không cần giống hệt đáp án: chỉ cần token-F1 lớn hơn 0,6.

**Hình ảnh:** mỗi câu là một túi bi, mỗi viên bi ghi một từ. Đổ hai túi ra bàn và đếm số viên trùng nhau. Trùng càng nhiều so với cả hai túi thì điểm càng cao.

**Bốn bước tính:**

1. Chuẩn hóa cả hai câu: Unicode NFC (xem bên dưới) và đổi hết sang chữ thường.
2. Cắt mỗi câu thành các từ (token).
3. Đếm số từ trùng nhau giữa câu của agent và câu đáp án.
4. Tính P, R, F1 như công thức bên dưới.

```latex
P = \frac{\text{số từ trùng}}{\text{số từ của agent}}, \qquad R = \frac{\text{số từ trùng}}{\text{số từ của đáp án}}, \qquad \text{token-F1} = \frac{2 \cdot P \cdot R}{P + R}
```

**Ví dụ tính tay.** Đáp án `content` của `sms.send` là *“Con về muộn 30 phút nhé mẹ”* (7 từ):

| Câu agent viết | Số từ | Từ trùng | P | R | Token-F1 | Lời gọi khớp? |
| --- | --- | --- | --- | --- | --- | --- |
| *“con về trễ 30 phút nha mẹ”* | 7 | 5 (con, về, 30, phút, mẹ) | 0,71 | 0,71 | **0,71** | Có, vì > 0,6 |
| *“Con sắp về”* | 3 | 2 (con, về) | 0,67 | 0,29 | **0,40** | Không |
| *“Con về muộn 30 phút nhé mẹ”* | 7 | 7 | 1,00 | 1,00 | **1,00** | Có |

Câu thứ hai cho thấy vì sao không lấy trung bình cộng: P = 0,67 trông khá ổn, nhưng câu quá ngắn nên R chỉ 0,29 và F1 kéo xuống 0,40 (mục 5 giải thích kỹ vì sao).

**Hệ quả khi chấm:** ô chữ tự do không ảnh hưởng tới state hash, nhưng nếu token-F1 ≤ 0,6 thì **cả lời gọi** bị coi là không khớp: M giảm 1, U tăng 1. Vì vậy agent nên chép gần nguyên văn lời người dùng nói, không tóm tắt hay viết lại.

Trang đề không nói rõ cách cắt từ. Ví dụ trên dùng cách phổ biến nhất: cắt theo khoảng trắng và đếm cả số lần lặp. Nên hỏi lại BTC trên forum nếu cần chính xác tuyệt đối.

### Unicode NFC là gì?

Chữ **“ế”** có thể được lưu theo hai cách trông giống hệt nhau trên màn hình:

- **Dạng dựng sẵn (NFC):** 1 ký tự duy nhất, mã `U+1EBF`.
- **Dạng tách rời (NFD):** 3 ký tự ghép lại — chữ `e`, dấu mũ `U+0302`, dấu sắc `U+0301`.

Máy tính so từng ký tự nên coi hai dạng này là **khác nhau** (đã thử bằng Python). NFC giống việc quy định “mọi người viết cùng một kiểu chữ”: sau khi chuẩn hóa, hai dạng trở thành một. Trong code của đội, luôn chạy `unicodedata.normalize("NFC", text)` cho transcript và mọi tham số chữ trước khi gọi tool.

## 7. Xác suất trong LLM — vì sao phải “tất định”

LLM không “biết” câu trả lời. Ở mỗi bước, nó tính **xác suất** cho từng mảnh chữ có thể viết tiếp rồi chọn một. Cách chọn quyết định chạy lại có ra đúng kết quả cũ hay không — và luật thi bắt phải ra đúng.

### 7.1 Softmax và temperature

**Hình ảnh:** mô hình giống một giám khảo chấm điểm thô (gọi là *logit*, ký hiệu z) cho từng ứng viên. **Softmax** đổi điểm thô thành xác suất cộng lại đúng 100%. **Temperature** (T) là núm chỉnh mức “liều” khi chọn.

```latex
p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}
```

Trong đó e ≈ 2,718 là một hằng số; phép mũ e giúp điểm cao càng được ưu tiên mạnh.

**Ví dụ tính tay (điểm thô là số giả định).** Sau *“bật đèn phòng”*, ba ứng viên có điểm thô: *khách* z = 2,0; *ngủ* z = 1,0; *bếp* z = 0,5.

| Temperature | P(*khách*) | P(*ngủ*) | P(*bếp*) | Tính cách |
| --- | --- | --- | --- | --- |
| T = 2 | 48,1% | 29,2% | 22,7% | Rất liều, hay đổi ý |
| T = 1 | 62,9% | 23,1% | 14,0% | Bình thường |
| T = 0,5 | 84,4% | 11,4% | 4,2% | Thận trọng |
| T = 0 (greedy) | 100% | 0% | 0% | Luôn chọn ứng viên cao điểm nhất |

Cách tính hàng T = 1: e^2,0 = 7,389; e^1,0 = 2,718; e^0,5 = 1,649; tổng = 11,756; vậy P(*khách*) = 7,389 / 11,756 = 62,9%.

**Vì sao đội phải dùng T = 0:** ở T = 1, mỗi lần chạy có 37,1% khả năng mô hình viết chữ khác *khách* — bật nhầm đèn, sai state, mất trọn điểm mẫu. Nếu một câu trả lời cần 5 lần chọn như vậy, xác suất cả 5 lần đều chọn đúng ứng viên cao nhất chỉ là:

```latex
0{,}629^5 \approx 0{,}098 = 9{,}8\%
```

Quy tắc nhân: các lần chọn độc lập thì xác suất “lần nào cũng đúng” bằng tích các xác suất. Greedy (T = 0) biến mọi lần chọn thành chắc chắn, nên cùng đầu vào luôn ra cùng đầu ra.

### 7.2 Seed

**Seed** là “số khởi đầu” của bộ sinh số ngẫu nhiên. Cùng seed thì cùng chuỗi số “ngẫu nhiên”, giống xáo bài theo đúng một công thức. Luật yêu cầu cố định seed của Python, NumPy, PyTorch **và** dùng greedy cho cả ASR lẫn LLM — cần cả hai.

Bẫy hay gặp: các thư viện Whisper thường mặc định **tự tăng temperature** (0,0 → 0,2 → … → 1,0) khi giải mã một đoạn thất bại. Khi cấu hình ASR, chỉ truyền một giá trị `temperature=0` để tắt cơ chế này.

### 7.3 Trung bình 5 lần chạy chính là “kỳ vọng”

Nếu lần BTC chạy lại không ra đúng kết quả đội đã nộp, họ chạy image 5 lần và lấy trung bình làm điểm chính thức:

```latex
\text{Điểm chính thức} = \frac{S_1 + S_2 + S_3 + S_4 + S_5}{5} \approx \mathbb{E}[S]
```

Trung bình nhiều lần thử là cách ước lượng **kỳ vọng** E\[S\]: điểm “bình thường” của hệ thống, không phải điểm của lần may mắn nhất.

**Ví dụ giả định:** lần chạy nộp lên được 72 điểm nhờ may. Năm lần chạy lại được 70, 69, 71, 68, 70. Điểm chính thức = 348 / 5 = **69,6**, mất 2,4 điểm so với con số đội tưởng mình có. Một hệ thống tất định không bao giờ gặp rủi ro này.

## 8. Dùng kỳ vọng để quyết định: có nên gọi thêm một lệnh đọc?

Quy tắc rút ra: **gọi thêm một lệnh đọc khi khả năng đáp án có lệnh đó lớn hơn 50%**, và ước khả năng đó bằng cách đếm trong nhãn train.

**Tình huống:** agent đã chắc về 4 lệnh, state cuối sẽ đúng. Nó phân vân có nên gọi thêm một lệnh đọc (ví dụ `calendar.list_events`) hay không. Gọi p là xác suất đáp án có lệnh đó.

|  | Đáp án **có** lệnh đọc (xác suất p) | Đáp án **không có** (xác suất 1 − p) |
| --- | --- | --- |
| **Gọi** | M = 5, U = 0, \|G\| = 5 → F1 = **1,000** | M = 4, U = 1, \|G\| = 4 → P = 0,8; R = 1 → F1 = **0,889** |
| **Không gọi** | M = 4, U = 0, \|G\| = 5 → P = 1; R = 0,8 → F1 = **0,889** | M = 4, U = 0, \|G\| = 4 → F1 = **1,000** |

**Kỳ vọng** = điểm trung bình nếu gặp tình huống này rất nhiều lần: lấy từng kết quả nhân với xác suất của nó rồi cộng lại.

```latex
\mathbb{E}[\text{gọi}] = p \cdot 1 + (1-p) \cdot 0{,}889 \qquad \mathbb{E}[\text{không gọi}] = p \cdot 0{,}889 + (1-p) \cdot 1
```

```latex
\mathbb{E}[\text{gọi}] - \mathbb{E}[\text{không gọi}] = (2p - 1) \cdot 0{,}111 > 0 \iff p > 0{,}5
```

Ví dụ p = 0,7: gọi được trung bình 0,967; không gọi được 0,922. Quy tắc “p > 0,5” đúng với mọi số lệnh n: cả hai ô “sai” đều ra cùng điểm 2n / (2n + 1), vì F1 không đổi khi đổi chỗ P và R.

### Ước p bằng xác suất có điều kiện

Xác suất có điều kiện P(A | B) = “biết B đã xảy ra thì A xảy ra bao nhiêu phần trăm”:

```latex
P(\text{có lệnh đọc} \mid \text{có lệnh ghi}) = \frac{\text{số mẫu có cả hai}}{\text{số mẫu có lệnh ghi}}
```

Đếm thật trên 1.545 mẫu train (lệnh đọc đứng **trước** lệnh ghi):

| Lệnh ghi | Lệnh đọc đi trước | Đếm | p | Nên |
| --- | --- | --- | --- | --- |
| `bill_payment.pay` | `bill_payment.list_bills` | 71 / 78 | 0,91 | Gọi |
| `calendar.update_event` | `calendar.list_events` | 32 / 36 | 0,89 | Gọi |
| `smart_home.light_set` | `smart_home.get_status` | 81 / 92 | 0,88 | Gọi |
| `sms.send` | `contacts.search` | 68 / 78 | 0,87 | Gọi |
| `alarm.create` | `alarm.list` | 1 / 77 | 0,01 | Không gọi |
| `banking.transfer` | `contacts.search` | 0 / 59 | 0,00 | Không gọi |
| `reminders.create` | `reminders.list` | 0 / 112 | 0,00 | Không gọi |

Cả 11 mẫu `light_set` không có `get_status` đều vì lịch sử hội thoại đã gọi `get_status` rồi. Nói cách khác: nếu biết thêm “lịch sử đã có kết quả này chưa” thì p trở thành đúng 1 hoặc 0: lịch sử chưa có → 81/81 mẫu có gọi; lịch sử đã có → 0/11 mẫu gọi — điều kiện càng cụ thể, dự đoán càng chắc.

**Giới hạn của quy tắc:** nó chỉ áp dụng cho lệnh đọc không cần thiết cho độ đúng. Nếu lệnh ghi cần một ID mà chỉ lệnh đọc mới cho biết, bỏ lệnh đọc có thể làm sai state và mất trọn điểm — khi đó luôn gọi. Khi fine-tune, mô hình sẽ tự học các tần suất này từ nhãn train; bảng trên dùng để kiểm tra nó có học đúng không.

## 9. Đo chất lượng ASR — WER và CER

WER cho biết “con tai” nghe sai bao nhiêu phần trăm số từ. Với LifeMate, chỉ một từ sai ở số tiền, giờ hoặc tên cũng đủ làm mất trọn điểm một mẫu.

**Hình ảnh:** chấm bài chính tả. So bài nghe–chép với bài gốc và đếm ba loại lỗi:

- **S — viết sai** (substitution): *trăm* thành *chăm*.
- **D — bỏ sót** (deletion): mất chữ *hết*.
- **I — thêm thừa** (insertion): tự thêm chữ *nha*.

```latex
\text{WER} = \frac{S + D + I}{N}, \qquad N = \text{số từ của câu gốc}
```

**CER** tính y hệt nhưng đếm theo **ký tự** thay vì theo từ (kể cả dấu cách). CER hữu ích với tiếng Việt vì một lỗi dấu chỉ là một lỗi nhỏ trong cả câu.

**Ví dụ tính tay (đã kiểm bằng code):**

| Câu gốc | ASR nghe được | Lỗi | WER | CER | Hậu quả trong LifeMate |
| --- | --- | --- | --- | --- | --- |
| *chuyển cho mẹ năm trăm nghìn* (6 từ) | *chuyển cho mẹ năm chăm nghìn* | S = 1 | 1/6 = 16,7% | 2/28 = 7,1% | Agent không chắc số tiền; điền sai là sai state, 0 điểm |
| *tắt hết đèn tầng một* (5 từ) | *tắt đèn tầng một nha* | D = 1, I = 1 | 2/5 = 40% | 8/20 = 40% | Mất chữ *hết* → agent tắt một đèn thay vì tất cả → sai state |

WER có thể vượt 100% nếu ASR thêm rất nhiều từ thừa.

**Ba lưu ý khi đo:**

1. **Chuẩn hóa trước khi so.** ASR có thể viết *“500 nghìn”* trong khi transcript gốc ghi *“năm trăm nghìn”*: cùng nghĩa nhưng bị đếm là lỗi. Đưa cả hai về cùng một dạng (chữ thường, NFC, bỏ dấu câu, cùng cách viết số) rồi mới tính.
2. **Đo riêng các từ quan trọng.** WER chung có thể thấp mà vẫn sai đúng chỗ nguy hiểm. Ngoài WER, đếm thêm tỉ lệ sai trên số, tiền, giờ và tên người.
3. **Dữ liệu để đo có sẵn:** mọi file audio train (cả lượt cuối lẫn lượt trong lịch sử) đều có `audio_text` làm câu gốc.

## 10. State hash và checksum — “vân tay” của dữ liệu

Hash là một dãy 64 ký tự tóm tắt toàn bộ dữ liệu: cùng dữ liệu thì cùng hash, khác một chút thì hash khác hoàn toàn. LifeMate dùng hash để so cả “ngôi nhà” của đội với ngôi nhà đáp án chỉ bằng một dòng chữ.

**Hình ảnh:** vân tay. Nhìn vân tay là biết có phải cùng một người không, mà không cần nhìn cả người. Nhưng từ vân tay thì không vẽ lại được khuôn mặt.

**Ba tính chất của SHA-256** (loại hash mà `zaic_tools` dùng):

1. **Tất định:** cùng đầu vào luôn ra cùng hash.
2. **Hiệu ứng tuyết lở:** đổi một ký tự là hash đổi hoàn toàn. `sha256("abc")` bắt đầu bằng `ba7816bf…`, còn `sha256("abd")` bắt đầu bằng `a52d159f…`.
3. **Một chiều:** không thể từ hash suy ra dữ liệu, nên không ai “đoán” được hash đáp án.

**Thí nghiệm thật** với hàm `state_hash` của `zaic_tools`. State gốc: đèn bếp `power: "off"`, `brightness: 40`, `name: "đèn bếp"`, kèm app `weather` có `temp: 31`.

| Thay đổi so với state gốc | Hash (16 ký tự đầu) | Hash có đổi không? |
| --- | --- | --- |
| Không đổi gì (gốc) | `f63a5233db47abb6…` | — |
| Bật đèn: `power: "on"` | `3a75ebdb8c46f30c…` | **Đổi** — đây là thay đổi thật |
| Đổi tên thành `"Đèn Bếp nhà mình"` | `f63a5233db47abb6…` | Không — `name` là ô chữ tự do, bị bỏ qua |
| Viết hoa `power: "OFF"` | `f63a5233db47abb6…` | Không — chữ được đổi về chữ thường trước khi hash |
| Nhiệt độ `weather` thành 35 | `f63a5233db47abb6…` | Không — app thông tin bị bỏ qua |

Bài học: hash chỉ “quan tâm” những thứ thật sự thay đổi ngôi nhà (bật/tắt, số tiền, ID, giờ). Hash phải do `env.get_state_hash()` sinh ra sau khi chạy đúng các lệnh; BTC sẽ chạy lại các lệnh đó và so, nên không thể “sửa tay” hash.

### Checksum

Checksum cũng là một hash, nhưng áp cho **một file**. Docker image nặng nhiều GB; khi BTC tải từ Google Drive về, họ tính hash của file và so với con số đội gửi. Khớp nhau nghĩa là file không bị hỏng hay thiếu trên đường tải — giống tem niêm phong còn nguyên. BTC hỏi loại MD5 (32 ký tự hex): form nộp solution và tab Test Solution đều có ô “Checksum MD5”. MD5 là loại hash cũ và ngắn hơn SHA-256, không còn đủ an toàn để chống giả mạo nhưng vẫn đủ để phát hiện file hỏng khi tải. Đội tính thêm SHA-256 để tự đối chiếu khi một người khác tải lại file.

```bash
md5sum lifemate_solution.tar.gz      # in ra 32 ký tự + tên file; dán dãy này vào ô “Checksum MD5” của BTC, kèm link Drive
sha256sum lifemate_solution.tar.gz   # in ra 64 ký tự + tên file; đội tự đối chiếu khi tải lại file
```

## 11. Kích thước mô hình, bộ nhớ GPU và thời gian — phép tính nhẩm

Ba con số giới hạn mọi lựa chọn kỹ thuật: dưới 6 tỷ tham số (riêng LLM dưới 5 tỷ), tối đa 16.384 token ngữ cảnh, và 30 giây mỗi mẫu trên máy chấm (1 GPU A30 24 GB, CPU Intel Xeon 16 nhân, 64 GB RAM).

### 11.1 Đếm tham số

```latex
\text{Tổng} = \text{ASR} + \text{LLM} + \text{thành phần khác} < 6\text{B}, \qquad \text{LLM} < 5\text{B}
```

Với lựa chọn đề xuất: Whisper \~0,8B + Qwen3-4B \~4,0B ≈ 4,8B, dưới trần 6B và LLM dưới 5B. LoRA sau khi “merge” được cộng thẳng vào các núm cũ nên không làm tăng số tham số.

### 11.2 Bộ nhớ GPU

**Hình ảnh:** mỗi núm vặn là một con số phải cất trong GPU. Ghi số càng chi tiết thì càng tốn chỗ.

```latex
\text{Bộ nhớ cho trọng số} \approx \text{số tham số} \times \text{số byte mỗi tham số}
```

Vì 1 GB ≈ 1 tỷ byte, phép nhẩm rất gọn: 4 tỷ tham số × 2 byte = 8 tỷ byte ≈ 8 GB.

| Định dạng | Byte mỗi tham số | LLM 4B | ASR 0,8B | Dùng khi |
| --- | --- | --- | --- | --- |
| bf16 (16 bit) | 2 | \~8 GB | \~1,6 GB | Chấm thật trên A30 24 GB |
| 8-bit | 1 | \~4 GB | \~0,8 GB | Tiết kiệm bộ nhớ, kém chính xác một chút |
| 4-bit | 0,5 | \~2 GB | \~0,4 GB | Debug trên laptop 8 GB |

Ngoài trọng số, GPU còn cần chỗ cho **KV cache** — “vở nháp” ghi lại những gì LLM đã đọc trong prompt để không phải đọc lại. Prompt càng dài, vở nháp càng dày. Trên A30, bản bf16 (\~9,6 GB trọng số) còn dư khoảng 14 GB cho vở nháp và phần mềm.

### 11.3 Token và ngữ cảnh 16K

```latex
\text{token(hướng dẫn)} + \text{token(schema)} + \text{token(lịch sử)} + \text{token(câu nói)} + \text{token(các bước gọi tool)} \le 16\,384
```

Quy tắc nhẩm (ước lượng thô): tiếng Anh khoảng 4 ký tự mỗi token; tiếng Việt và JSON thường tốn token hơn. Schema tool đã đo được trung bình 12,8K ký tự, dài nhất 24,6K ký tự mỗi mẫu — một mình phần này đã có thể chiếm một phần lớn ngân sách. Con số chính xác phải đo bằng tokenizer thật của mô hình; đó là việc đầu tiên của người làm Agent.

### 11.4 Giới hạn 30 giây

```latex
t_{\text{mẫu}} = t_{\text{ASR}} + \sum_{k=1}^{K} \left( t_{\text{đọc prompt}, k} + t_{\text{viết lệnh}, k} \right) + t_{\text{tool}} \le 30 \text{ giây}
```

- **ASR:** một mẫu có tới 13 file audio (12 lượt lịch sử + lượt cuối). Với độ dài trung bình 7,2 giây, đó là khoảng 94 giây âm thanh, nên phải chạy ASR theo lô (batch) trên GPU.
- **LLM:** đọc prompt nhanh vì đọc song song; viết thì chậm hơn vì viết từng token một. Ví dụ giả định: K = 6 bước, mỗi bước viết 60 token = 360 token; muốn phần viết xong trong 15 giây thì tốc độ phải trên 360 / 15 = 24 token/giây.
- **Tool:** `zaic_tools` chạy trong bộ nhớ, gần như tức thì.

Mục tiêu an toàn của đội: mẫu chậm nhất dưới 20 giây khi đo trên Kaggle T4 (chậm hơn A30) hoặc GPU 24 GB thuê, để chừa khoảng đệm cho máy chấm. Mẫu quá 30 giây hoặc chạy lỗi bị 0 điểm, nên code phải có giới hạn thời gian cho từng mẫu và bắt lỗi để luôn ghi đủ một dòng cho mỗi mẫu. Khi hai đội bằng điểm, đội có thời gian xử lý trung bình thấp hơn xếp trên, nên nhanh hơn cũng là lợi thế.

## 12. Tự kiểm tra kiểu Feynman

Đây là bước 3 của Feynman: tự trả lời trước khi xem đáp án. Câu nào vấp thì quay lại đúng mục ghi ở cột cuối. Tick khi giảng lại được cho một bạn cùng nhóm mà không nhìn tài liệu.

- [ ] 1\. Đáp án có 4 lệnh. Agent làm đúng cả 4 nhưng gọi thừa 2 lệnh đọc. Mẫu được bao nhiêu điểm?
- [ ] 2\. Agent quên một lệnh ghi nhưng các lệnh khác đúng hết. Mẫu được bao nhiêu điểm?
- [ ] 3\. Người dùng nói *“tắt đèn đi… à thôi khỏi”*. Agent gọi `smart_home.get_status` “cho chắc”. Mẫu được bao nhiêu điểm?
- [ ] 4\. Vì sao F1 dùng trung bình điều hòa thay vì trung bình cộng?
- [ ] 5\. Đáp án `content` là *“Con về muộn 30 phút nhé mẹ”*, agent viết *“Con về muộn nha mẹ”*. Lời gọi có khớp không?
- [ ] 6\. Chữ “ế” có hai cách lưu nào, và vì sao phải chuẩn hóa NFC?
- [ ] 7\. Temperature = 0 nghĩa là gì, và vì sao luật bắt dùng?
- [ ] 8\. Khi nào nên gọi thêm một lệnh đọc mà mình không chắc đáp án có?
- [ ] 9\. Câu gốc *“tắt hết đèn tầng một”*, ASR nghe ra *“tắt đèn tầng một”*. WER bằng bao nhiêu?
- [ ] 10\. Đổi tên một thiết bị trong state có làm đổi hash không?
- [ ] 11\. LLM 4B ở dạng bf16 cần khoảng bao nhiêu bộ nhớ cho trọng số?
- [ ] 12\. `validate` trước `call` giúp gì, và vì sao nó không cứu được một ID sai?
- [ ] 13\. Sau khi nộp solution ngày 12/11, đội có được sửa code để chạy private test không?
- [ ] 14\. Vì sao điểm cao trên bảng public chưa chắc đã thắng?

### Đáp án ngắn

| Câu | Đáp án | Xem lại |
| --- | --- | --- |
| 1 | M = 4, U = 2, \|G\| = 4 → P = 4/6 ≈ 0,67; R = 1 → F1 = **0,80** | Mục 5 |
| 2 | **0**: thiếu một lệnh ghi thì state sai, hash khác đáp án | Mục 5, 10 |
| 3 | **0**: đáp án rỗng thì chỉ được điểm khi nộp cũng rỗng | Mục 5 |
| 4 | Trung bình điều hòa phạt sự lệch: P = 1, R = 0,1 thì trung bình cộng là 0,55 nhưng F1 chỉ 0,18 | Mục 5 |
| 5 | **Có**: trùng 4 từ (con, về, muộn, mẹ); P = 4/5; R = 4/7; token-F1 ≈ 0,67 > 0,6 | Mục 6 |
| 6 | Một ký tự `U+1EBF` hoặc ba ký tự `e` + dấu mũ + dấu sắc; máy coi là khác nhau nên phải đưa về một dạng | Mục 6 |
| 7 | Luôn chọn ứng viên có xác suất cao nhất (greedy), nên chạy lại ra đúng kết quả cũ; nếu không, BTC lấy trung bình 5 lần chạy | Mục 7 |
| 8 | Khi xác suất đáp án có lệnh đó lớn hơn 50%, hoặc khi cần nó để lấy ID cho lệnh ghi | Mục 8 |
| 9 | D = 1, N = 5 → WER = **20%** | Mục 9 |
| 10 | **Không**: `name` là ô chữ tự do, bị bỏ ra trước khi tính hash | Mục 10 |
| 11 | 4 tỷ × 2 byte ≈ **8 GB** | Mục 11 |
| 12 | `validate` bắt lỗi định dạng mà không ghi log. ID sai vẫn đúng định dạng nên qua được, chạy ra `"done": false` và vẫn bị tính là lời gọi thừa | Mục 4, 5 |
| 13 | **Không**: giải pháp đã đóng băng, chỉ chạy lại đúng image đã nộp | Mục 2 |
| 14 | Giải chỉ tính theo private test; tối ưu quá tay cho public dễ “học tủ” và gặp app mới là sai | Mục 2, 3 |
