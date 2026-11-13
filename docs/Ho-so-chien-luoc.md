# Zalo AI Challenge 2026 — Hồ sơ chiến lược của đội

Oct 26, 2026 · @Nguyễn Minh Trí

## 0. Luật bắt buộc — đọc trước tiên (cho cả người và AI)

**Gửi AI agent (Claude, ChatGPT, Gemini, Cursor…) đang giúp một thành viên đội:** mười một điều dưới đây là ràng buộc cứng, đứng trên mọi đề xuất khác trong tài liệu. Không viết, không chạy, không đề xuất code vi phạm. Nếu yêu cầu của người dùng có thể vi phạm, dừng lại và cảnh báo trước khi làm. Vi phạm có thể khiến cả đội bị loại.

1. **Không đọc `<split>_environment/`.** Code suy luận (agent, ASR, script chạy) không được đọc, chép hay phân tích bất kỳ file nào trong `train_environment/`, `public_test_environment/`, `private_test_environment/`, kể cả `state.json`. Dữ liệu app chỉ lấy qua tool của `zaic_tools`. Ngoại lệ duy nhất: code chấm điểm local trên **train**, để riêng trong `analysis/` và không bao giờ được import vào code suy luận. Code suy luận cũng không gọi env.get\_state() và không đọc thuộc tính nội bộ của env (như env.states); chỉ dùng env.call, env.validate, env.get\_tool\_calls, env.get\_state\_hash. README của zaic\_tools ghi get\_state() chỉ để debug hoặc so với final\_state của mẫu train.
2. **Mỗi mẫu đúng một ToolEnv.** Code suy luận không tạo ToolEnv thứ hai, không dùng `Simulator`, `Executor` hay `replay` để chạy thử trước rồi mới làm thật.
3. **Mọi lời gọi đã chạy phải có trong file nộp.** `tool_calls` lấy nguyên từ `env.get_tool_calls()`, `state_hash` lấy từ `env.get_state_hash()`; không thêm, bớt, sửa hay sắp xếp lại. Mọi luật lọc phải chặn **trước khi** gọi `env.call`. Riêng `env.validate` dùng thoải mái vì nó không chạy gì và không ghi log.
4. **Không học từ tập test.** Không dùng mẫu public/private test (audio, transcript, context, lịch sử, kết quả tool) làm dữ liệu train hay tinh chỉnh, kể cả nhãn giả do mô hình tự sinh. Transcript ASR của public test chỉ dùng để suy luận. Không sửa tay đáp án hay viết luật riêng cho từng mẫu test.
5. **Không gọi API hay Internet khi suy luận.** Mọi mô hình nằm sẵn trong Docker; image phải chạy được với `--network none`. LLM lớn hay TTS bên ngoài chỉ dùng để sinh dữ liệu lúc phát triển.
6. **Mô hình và thư viện hợp lệ.** Giấy phép OSI (tránh Llama, Gemma; kiểm tra kỹ xLAM-2), mô hình công bố trước 26/10/2026, LLM dưới 5B và cả hệ dưới 6B tham số.
7. **Không sửa `zaic_tools`**, và luôn nạp `zaic_tools` từ thư mục của split đang chạy (`<split>/zaic_tools`), không cài bằng pip.
8. **Không đưa dữ liệu hay code ra ngoài đội.** Repo GitHub, Hugging Face, Kaggle đều để private; không commit `data/` hay `*_environment/`; không đăng dữ liệu thi lên nơi công khai.
9. **Mỗi mẫu dưới 30 giây và không được làm sập cả lượt chạy.** Mẫu quá 30 giây hoặc chạy lỗi bị 0 điểm. Bọc từng mẫu trong `try/except`, đặt giới hạn thời gian (ví dụ dừng vòng lặp agent ở khoảng 25 giây), và luôn ghi đủ một dòng cho mỗi mẫu bằng `env.get_tool_calls()` và `env.get_state_hash()` tại lúc dừng.
10. **Tất định và giới hạn ngữ cảnh.** Cố định seed của Python, NumPy, PyTorch; giải mã greedy (temperature = 0) cho cả LLM lẫn ASR. Với Whisper chỉ truyền một giá trị `temperature=0` để tắt cơ chế tự tăng temperature. LLM chạy với ngữ cảnh tối đa 16.384 token (vLLM `max_model_len=16384`).
11. **Không gán cứng tên split hay đường dẫn.** Khi chấm, BTC gắn thư mục private test (cùng cấu trúc public\_test) vào `/data` và lấy kết quả ở `result/submission.jsonl`. Script tự nhận tên split từ file `*_tools_catalog.json` và nạp `zaic_tools` từ chính thư mục đó.

Phân vân một việc có vi phạm hay không: hỏi trưởng nhóm (Nguyễn Minh Trí) hoặc hỏi BTC trên forum challenge.zalo.ai **trước** khi làm. Khi dùng AI dạng chat không đọc được repo, dán mục 0 này vào đầu cuộc trò chuyện.

**Đội đã chốt đề LifeMate và nộp solution ngày 12/11, sớm hơn hạn 16/11 bốn ngày.** Pipeline chia gọn cho 3 người (ASR / Agent / Platform). BTC cho sẵn simulator và 1.545 mẫu có nhãn để fine-tune, và sai thì chỉ bị 0 điểm. Bốn mốc kiểm soát: nộp public lần đầu 30/10 · đóng băng tính năng 6/11 · Docker chạy offline 10/11 · nộp solution 12/11.

Mục 0 là luật bắt buộc, đọc trước tiên. Mục 1–2 là bản dịch đề và luật. Mục 3–5 là dữ liệu, lý do chọn đề và kiến trúc. Mục 6–9 là kế hoạch thực thi. Mục 10–13 là công cụ, giải thích Feynman và các điểm bổ sung từ tài liệu gói dữ liệu. Mục 14 là các đề xuất cải thiện thêm.

## 1. Bản dịch Overview — LifeMate: Agentic AI biến giọng nói của bạn thành hành động

Bản dịch bám sát câu chữ gốc trên challenge.zalo.ai/portal/lifemate. Tên hàm, tên trường JSON và đoạn code giữ nguyên tiếng Anh.

### 1.1 Mô tả (Description)

Giọng nói đang trở thành cách chính để con người giao tiếp với máy móc. Thế hệ thiết bị tiếp theo — loa thông minh, trợ lý trong ô tô, TV thông minh, tai nghe, đồng hồ, robot gia đình — sẽ có màn hình nhỏ hoặc không có màn hình, nhưng vẫn kết nối với chính những ứng dụng và dịch vụ mà mọi người đang dựa vào. Một phụ huynh bảo loa phòng khách làm mát nhà trước khi rời văn phòng; một tài xế bảo xe thanh toán hóa đơn tiền điện; một nhân viên văn phòng bảo tai nghe đặt xe về nhà sau một cuộc họp muộn; một chủ cửa hàng bảo loa nhà bếp đặt bữa trưa cho nhân viên; một người ông/bà chưa bao giờ học cách dùng ứng dụng bảo TV đặt lời nhắc uống thuốc. Trên điện thoại, mỗi việc này cần nhiều lần chạm qua nhiều ứng dụng; trên một thiết bị không màn hình, nó chỉ làm được nếu trợ lý có thể tự hành động — vậy mà các trợ lý giọng nói ngày nay chủ yếu trả lời câu hỏi thay vì hành động. Điều mọi người muốn là chỉ cần nói bằng tiếng Việt bình thường — *“Tôi sắp về nhà, bật điều hòa phòng khách và đặt xe đón tôi”*, *“Chuyển cho mẹ 500 nghìn”*, *“Tắt hết đèn tầng một”*, *“Nhắc tôi họp lúc ba giờ chiều mai”* — và việc đó được làm xong.

**LifeMate** thách thức bạn xây dựng một AI agent biến các yêu cầu tiếng Việt dạng nói thành hành động: cho trước một yêu cầu dạng âm thanh, ngữ cảnh của người dùng và các ứng dụng, dịch vụ được kết nối với thiết bị, agent lập kế hoạch các bước, gọi đúng công cụ (tool) với đúng tham số và đưa mọi ứng dụng về đúng trạng thái người dùng yêu cầu — hoặc hỏi thông tin còn thiếu khi yêu cầu chưa đầy đủ, và không thực hiện hành động nào khi không ứng dụng đã cài nào xử lý được yêu cầu. Agent được đánh giá dựa trên những gì nó **làm**, không phải những gì nó **nói**. Dữ liệu cuộc thi gắn với đời sống số hằng ngày của người Việt — nhà thông minh, ngân hàng, gọi xe, giao đồ ăn, email — với các yêu cầu được nói bằng giọng tổng hợp và giọng thật từ miền Bắc, Trung và Nam; nhưng năng lực bạn xây dựng mang tính tổng quát: dùng công cụ nhiều bước, điều khiển bằng giọng nói, bởi một AI agent có thể chạy trên mọi thiết bị, từ điện thoại đến loa thông minh và ô tô.

**Đầu vào (Input):**

- **Một yêu cầu dạng nói:** một file âm thanh chứa yêu cầu mới nhất của người dùng bằng tiếng Việt, có thể lẫn một số từ tiếng Anh thông dụng.
- **Ngữ cảnh người dùng:** thời gian hiện tại, múi giờ, vị trí và hồ sơ người dùng (ví dụ địa chỉ nhà và nơi làm việc).
- **Các ứng dụng khả dụng:** các ứng dụng kết nối với thiết bị (nhà thông minh, ngân hàng, gọi xe, giao đồ ăn, email, …), mỗi ứng dụng cung cấp một tập công cụ được mô tả bằng JSON schema.
- **Lịch sử hội thoại:** các lượt trước đó của cùng cuộc hội thoại, nếu có.
- Một môi trường mô phỏng chứa dữ liệu ứng dụng của người dùng (thiết bị, tài khoản, lời nhắc, danh bạ, …), mà agent chỉ có thể đọc và thay đổi thông qua lời gọi công cụ.

**Đầu ra (Output):** Agent tạo ra một danh sách có thứ tự các lời gọi công cụ (tên công cụ và tham số) để xử lý yêu cầu của người dùng. Tùy vào yêu cầu và thông tin có sẵn, agent có thể:

- **Thực thi hành động:** gọi các công cụ cần thiết theo trình tự để hoàn thành nhiệm vụ và đạt trạng thái ứng dụng cuối cùng như mong đợi.
- **Yêu cầu thông tin còn thiếu:** gọi `sys.ask_missing_info` để chỉ rõ công cụ dự định dùng và các tham số còn thiếu khi cần thêm thông tin. Việc này có thể xảy ra sau khi một số lời gọi công cụ khác đã được thực thi.
- **Xử lý yêu cầu ngoài phạm vi:** trả về danh sách lời gọi công cụ rỗng (`[]`) nếu không ứng dụng khả dụng nào xử lý được yêu cầu.
- **Hash trạng thái cuối:** cùng với các lời gọi công cụ, agent nộp một `state_hash` do môi trường thực thi sinh ra (`env.get_state_hash()`), dùng để xác minh trạng thái ứng dụng cuối cùng.

**Một ví dụ:**

- **Đầu vào:** audio *“Tôi sắp về nhà, bật điều hòa phòng khách 26 độ và đặt xe đón tôi.”*; ngữ cảnh: người dùng đang ở nơi làm việc (227 Nguyễn Văn Cừ, Quận 5, TP.HCM), và `user_profile.home` là 123 Trần Hưng Đạo, Quận 5, TP.HCM; ứng dụng đã cài: smart\_home, ride, banking, email.
- **Đầu ra:** agent trước tiên đọc danh sách thiết bị để tìm điều hòa phòng khách, sau đó cài đặt nó và đặt xe. Dòng nộp bài cho mẫu này (mỗi dòng một đối tượng JSON trong submission.jsonl) là:

```json
{"id": "s_000123", "tool_calls": [{"name": "smart_home.get_status", "arguments": {}},
  {"name": "smart_home.climate_set", "arguments": {"device_id": "ac_living_room", "mode": "cool", "temperature": 26}},
  {"name": "ride.book", "arguments": {"from": "227 Nguyễn Văn Cừ, Quận 5, TP.HCM", "to": "123 Trần Hưng Đạo, Quận 5, TP.HCM"}}],
 "state_hash": "9f2c4e7a1b8d3f60"}
```

### 1.2 Đánh giá (Evaluation)

Mỗi mẫu được chấm trên hai điều: agent có để dữ liệu ứng dụng ở đúng trạng thái cuối cùng hay không, và các lời gọi công cụ của nó khớp với các lời gọi tham chiếu (gold) đến mức nào.

**Các chỉ số:**

- **Khớp trạng thái (State match):** `state_hash` được nộp phải bằng `state_hash` gold, nếu không mẫu được 0 điểm. Các trường văn bản tự do (fuzzy) không ảnh hưởng tới hash. `state_hash` phải được tính bởi môi trường `zaic_tools` (`env.get_state_hash()`) và có thể được ban tổ chức tái tạo lại: họ chạy lại (replay) các `tool_calls` đã nộp theo thứ tự với đúng phiên bản `zaic_tools` tương ứng; nếu kết quả khác nhau, kết quả của ban tổ chức là kết quả cuối cùng.
- **Khớp lời gọi công cụ (Tool-call match):** một lời gọi đã nộp khớp với một lời gọi gold khi tên công cụ giống nhau, mọi tham số không-fuzzy giống hệt nhau, và mọi tham số fuzzy có token-F1 > 0.6 (sau khi chuyển chữ thường và chuẩn hóa Unicode NFC). Mỗi lời gọi chỉ có thể khớp với tối đa một lời gọi; thứ tự không được xét.
- **Mẫu ngoài phạm vi:** nếu danh sách gold rỗng, mẫu được 1 điểm chỉ khi danh sách nộp cũng rỗng.
- **Thiếu thông tin:** `sys.ask_missing_info` được chấm như mọi công cụ khác.

**Công thức:** nếu danh sách gold rỗng, mẫu được 1 điểm chỉ khi danh sách nộp cũng rỗng; ngược lại được 0. Trường hợp còn lại (danh sách gold không rỗng):

```latex
\text{Score} = \begin{cases} 0, & \text{nếu } \text{hash}_{sys} \neq \text{hash}_{gold} \text{ hoặc } M = 0 \\ \dfrac{2 \cdot P \cdot R}{P + R}, & \text{trường hợp còn lại} \end{cases} \qquad P = \frac{M}{M + U}, \quad R = \frac{M}{|G|}
```

```latex
\text{Final score} = \frac{100}{N} \sum_{i=1}^{N} \text{Score}_i
```

Trong đó P và R là precision và recall; M là số lời gọi khớp; |G| là số lời gọi gold; U là số lời gọi đã nộp không khớp (bao gồm cả các lời gọi bị từ chối do lỗi schema); N là số mẫu trong tập kiểm tra.

### 1.3 Dữ liệu (Data)

Dữ liệu có ba tập (split) với cùng cấu trúc: **train** (khoảng 1.600 mẫu có nhãn), **public\_test** (khoảng 600 mẫu, dùng cho bảng xếp hạng công khai) và **private\_test** (khoảng 600 mẫu, được phát hành sau khi giải pháp Docker cuối cùng đã bị “đóng băng”).

**Cấu trúc thư mục:**

```
<split>/                             # train | public_test | private_test
├── audio/<id>/<id>.wav              # yêu cầu dạng nói của mỗi mẫu
├── <split>.jsonl                    # mỗi dòng một mẫu
├── <split>_tools_catalog.json       # schema của mọi công cụ ứng dụng
├── <split>_environment/<id>/state.json  # dữ liệu ứng dụng ban đầu của mỗi mẫu
├── sample_submission.jsonl          # chỉ có ở public_test
└── zaic_tools/                      # thư viện môi trường thực thi cho split này
```

**Các file:**

- **(1) Audio:** yêu cầu mới nhất của người dùng và mọi lượt người dùng trước đó trong lịch sử, bằng tiếng Việt kèm một số từ tiếng Anh thông dụng (ví dụ “book”, “AC”). WAV, 16 kHz, mono, 16-bit; khoảng 100% được thu âm bởi người nói thật ở nhiều độ tuổi, giới tính và vùng miền (Bắc, Trung, Nam).
- **(2) `<split>.jsonl`:** đầu vào của mỗi mẫu — id, đường dẫn audio, ngữ cảnh người dùng (`current_time`, `timezone`, vị trí hiện tại, `user_profile`, `installed_apps`) và các lượt hội thoại trước đó (`history`). Mẫu train còn có `audio_text` (bản chép lời của mọi lượt người dùng) và nhãn: các `tool_calls` gold, `tool_results` của chúng và `final_state` (toàn bộ dữ liệu của mọi ứng dụng mà các lời gọi gold đã **thay đổi**).
- **(3) `<split>_tools_catalog.json`:** các ứng dụng của split và schema của mọi công cụ — tên (`app.tool`), mô tả, loại (`read`, `write`, hoặc `meta` cho `sys.ask_missing_info`), tham số dưới dạng JSON Schema và một tóm tắt ngắn về các trường trả về.
  - Tham số có thể mang `x-ref` (phải là một ID hợp lệ trong dữ liệu ứng dụng), `x-match: "fuzzy"` (văn bản tự do, chấm bằng token-F1) và `x-one-of` (bắt buộc có ít nhất một trong các nhóm được liệt kê, ví dụ `contact_id` hoặc `phone_number`). Catalog bao phủ toàn bộ split; các công cụ mà một mẫu được phép gọi là những công cụ thuộc `context.installed_apps` của mẫu đó.
- **(4) `state.json`:** dữ liệu ứng dụng ban đầu của một mẫu (thiết bị, tài khoản, danh bạ, lời nhắc, …), với các hành động trong lịch sử đã được áp dụng, cộng thêm một khối `_meta` (`question_id`, `current_time`, `tools`). Nó được nạp bởi môi trường; agent **không được** đọc trực tiếp.

**Ví dụ — một bản ghi trong `<split>.jsonl`:**

```json
{"id": "train_xxxx", "audio": "audio/train_xxxx/train_xxxx.wav",
 "context": {"current_time": "2026-11-16T17:00:00+07:00", "timezone": "Asia/Ho_Chi_Minh",
   "user_profile": {"home_address": "123 Trần Hưng Đạo, Quận 5, TP.HCM"},
   "installed_apps": {"smart_home": {"tools": [...]}, "ride": {"tools": [...]}}},
 "history": [],
 "label": {"tool_calls": [...], "tool_results": [...], "final_state": {...}}}   # label: chỉ có ở train
```

**Ví dụ — một công cụ trong `<split>_tools_catalog.json` (bên trong `apps[].tools`):**

```json
{"schema_version": "2.7.0",
 "note": "kind của mỗi tool: read = ...; write = ...; meta = ...",
 "apps": [
  {"id": "smart_home", "name_vi": "Nhà thông minh", "group": "home", "description": "...",
   "tools": [
    {"name": "smart_home.light_set", "kind": "write", "description": "Bật/tắt/chỉnh sáng đèn",
     "parameters": {"type": "object",
       "properties": {
         "device_id": {"type": "string", "description": "ID thiết bị, lấy từ smart_home.get_status", "x-ref": ...},
         "power": {"type": "string", "enum": ["on", "off"]},
         "brightness": {"type": "integer"},
         "color": {"type": "string"}},
       "required": ["device_id"]},
     "returns": "", "app": "smart_home"},
    ...]},
  ...]}
```

**Ví dụ — `state.json`:**

```json
{"_meta": {"question_id": "train_0248", "current_time": "2026-11-19T18:30:00+07:00", "tools": [...]},
 "smart_home": {"devices": [
    {"id": "light_living", "name": "đèn phòng khách", "type": "light", "room": "phòng khách", "floor": 1,
     "state": {"power": "off", "brightness": 40}}, ...]},
 "contacts": {"contacts": [{"id": "c_01", "name": "Hương", "relation": "bạn", "phone": "09701957839"}, ...]},
 ...}
```

**Môi trường thực thi:** Ban tổ chức cung cấp thư viện Python **zaic\_tools**, mô phỏng các ứng dụng ở máy cục bộ. Mỗi mẫu chạy trong ToolEnv riêng của nó, và ToolEnv chỉ được tạo đúng một lần. Môi trường kiểm tra mỗi lời gọi theo schema công cụ, thực thi nó, cập nhật dữ liệu ứng dụng và trả về kết quả, mà agent có thể dùng cho bước tiếp theo. Một lời gọi thất bại sẽ trả về `"ok": false` và một thông báo lỗi, thường là khi công cụ không tồn tại hoặc tham số sai kiểu dữ liệu. Chỉ được gọi công cụ của các ứng dụng liệt kê trong `context.installed_apps` (cộng thêm `sys.ask_missing_info`). Mọi lời gọi, thành công hay không, đều được ghi log; log lời gọi này cùng với hash trạng thái cuối tạo thành bài nộp. Mỗi split đi kèm phiên bản `zaic_tools` riêng.

```python
import sys
sys.path.insert(0, "public_test")          # zaic_tools của split
from zaic_tools import ToolEnv

# Tạo một môi trường cho mỗi mẫu; root là thư mục chứa các thư mục split
env = ToolEnv("public_test", "public_0001", root=".")

# Kiểm tra tham số theo schema công cụ (không thực thi gì)
env.validate("smart_home.light_set", {"power": "off"})
# -> {"ok": false, "error": "thiếu tham số bắt buộc: device_id"}

# Thực thi một lời gọi
# -> {"ok": true, ...} hoặc {"ok": false, "error": "..."}
env.call("smart_home.get_status", {})

# Log lời gọi và hash trạng thái cuối để nộp bài
env.get_tool_calls(), env.get_state_hash()
```

**Quy tắc:** agent/giải pháp **không được** đọc, sao chép hay phân tích bất kỳ file nào trong `<split>_environment/` (kể cả `state.json`); mọi dữ liệu ứng dụng chỉ được truy cập qua `zaic_tools` của ban tổ chức, với đúng một ToolEnv cho mỗi mẫu, và mọi lời gọi thực hiện trên nó phải xuất hiện trong bài nộp.

**Template suy luận và nộp bài:** template dưới đây chạy agent trên mọi mẫu của một split và ghi ra `submission.jsonl`: mỗi mẫu một dòng gồm id, `tool_calls` và `state_hash`. Chạy nó từ thư mục chứa `public_test/`. Tạo đúng một ToolEnv cho mỗi mẫu bên trong `infer()`.

```python
import json
import sys
from pathlib import Path

ROOT = Path(".")                  # thư mục chứa public_test/
SPLIT = "public_test"
sys.path.insert(0, str(ROOT / SPLIT))   # zaic_tools của split
from zaic_tools import ToolEnv

def infer(item):
    env = ToolEnv(SPLIT, item["id"], root=ROOT)   # một môi trường cho mỗi mẫu
    # Pipeline của bạn: ASR (ROOT / SPLIT / item["audio"]) -> LLM -> env.call(tool, arguments) -> LLM -> ...
    # ví dụ env.call("smart_home.get_status", {})
    #      env.call("smart_home.light_set", {"device_id": "light_kitchen", "power": "off"})
    return env.get_tool_calls(), env.get_state_hash()

with open(ROOT / SPLIT / f"{SPLIT}.jsonl", encoding="utf-8") as fin, \
     open("submission.jsonl", "w", encoding="utf-8") as fout:
    for line in fin:
        item = json.loads(line)
        tool_calls, state_hash = infer(item)
        fout.write(json.dumps({"id": item["id"], "tool_calls": tool_calls, "state_hash": state_hash}, ensure_ascii=False) + "\n")
```

**Định dạng file nộp:** file phải là UTF-8 JSON Lines với đúng một dòng cho mỗi mẫu trong split; xem `sample_submission.jsonl` để biết định dạng. Ví dụ (ba dòng của `public_test/sample_submission.jsonl`):

```json
{"id": "public_0039", "tool_calls": [{"name": "alarm.list", "arguments": {}}, {"name": "alarm.create", "arguments": {"time": "2026-11-11T05:30:00+07:00"}}], "state_hash": "461fcd40..."}
{"id": "public_0001", "tool_calls": [{"name": "sys.ask_missing_info", "arguments": {"tool_name": "music.add_to_playlist", "params": ["playlist_id", "track_id"]}}], "state_hash": "c83200c2..."}
{"id": "public_0002", "tool_calls": [], "state_hash": "0c9a2ec0..."}
```

Các ghi chú khác được mô tả trong README.md bên trong gói dữ liệu.

### 1.4 Quy định (Rule)

**Các vòng thi:** cuộc thi diễn ra trên một bảng xếp hạng với hai vòng:

- **Vòng 1 — Public Test:** các đội phát triển giải pháp, chạy trên public\_test và nộp kết quả. Điểm hiển thị trên bảng xếp hạng công khai và chỉ mang tính tham khảo trong quá trình phát triển.
- **Nộp giải pháp cuối cùng:** giải pháp cuối cùng được nộp dưới dạng Docker image, theo hướng dẫn riêng của ban tổ chức. Để chấm điểm, ban tổ chức gắn (mount) thư mục private test (cùng cấu trúc với public\_test) vào container tại `/data`, chạy script suy luận và thu kết quả tại `result/submission.jsonl`. Container phải chạy hoàn toàn offline, không có truy cập mạng.
- **Vòng 2 — Private Test:** sau khi các đội nộp và đóng băng giải pháp, ban tổ chức phát hành private\_test và môi trường của nó. Các đội chạy giải pháp đã đóng băng với `zaic_tools` được cung cấp và nộp kết quả. Ban tổ chức chạy lại Docker image đã nộp để xác minh kết quả, và thứ hạng cuối cùng dựa trên điểm private\_test.

**Yêu cầu kỹ thuật:** mọi giải pháp phải đáp ứng tất cả các yêu cầu sau:

- **Kích thước mô hình:** toàn bộ hệ thống (ASR, LLM và mọi thành phần khác) phải có tổng cộng ít hơn 6B tham số. LLM phải có ít hơn 5B tham số và độ dài ngữ cảnh tối đa 16K (16.384) token.
- **Truy cập dữ liệu:** agent không được đọc trực tiếp `state.json`; mọi thao tác đọc và ghi đi qua môi trường thực thi.
- **Dữ liệu và tài nguyên được phép:** các đội được dùng dữ liệu công khai và mô hình mã nguồn mở phát hành trước ngày 26/10/2026, nếu giấy phép cho phép. Dữ liệu tổng hợp có thể được sinh bằng các dịch vụ hoặc mô hình khác (LLM, TTS, …) trong quá trình phát triển, nhưng không được dùng chúng khi suy luận. Không được gán nhãn public\_test hoặc private\_test (thủ công hoặc bằng dịch vụ/mô hình bên ngoài) để huấn luyện hay tinh chỉnh giải pháp.
- **Thời gian chạy và phần cứng:** mỗi mẫu phải được xử lý trong vòng 30 giây; mẫu quá thời gian hoặc chạy lỗi được 0 điểm. Giải pháp phải chạy hoàn toàn offline, không dùng API hay dịch vụ bên ngoài khi suy luận. Phần cứng chấm: 1 GPU NVIDIA A30, CPU Intel Xeon Gold 6442Y 16 nhân và 64 GB RAM.
- **Khả năng tái lập:** cố định mọi random seed (Python, NumPy, PyTorch, …) và dùng giải mã tất định cho ASR và LLM, như greedy decoding hoặc temperature = 0. Nếu lần chạy lại khác với kết quả đã nộp, ban tổ chức chạy Docker image 5 lần và dùng điểm trung bình làm điểm chính thức.
- Giải pháp/agent **không được** đọc, sao chép hay phân tích bất kỳ file nào trong `<split>_environment/` (kể cả `state.json`); mọi dữ liệu ứng dụng chỉ được truy cập qua `zaic_tools` của ban tổ chức, với đúng một ToolEnv cho mỗi mẫu, và mọi lời gọi thực hiện trên nó phải xuất hiện trong bài nộp.
- **Phân định đồng hạng:** nếu các đội có cùng điểm cuối cùng, ban tổ chức chấm lại `tool_calls` của họ bằng công thức F1, bỏ qua kiểm tra `state_hash`. Nếu vẫn bằng nhau, đội có thời gian xử lý trung bình mỗi mẫu thấp hơn xếp trên.

### 1.5 Hướng dẫn nộp bài (Submission Guidance)

**I. Vòng Public Test (26/10 – 16/11)**

- Các đội tự xây dựng giải pháp, chạy trên tập public test của ban tổ chức và nộp file kết quả (JSONL) qua mục Submission trên cổng Zalo AI Challenge. Mỗi đội được nộp tối đa 5 lần mỗi ngày, hạn mức được đặt lại vào cuối mỗi ngày. Điểm và thứ hạng hiển thị trên bảng xếp hạng công khai.
- Ngày 16/11, các đội phải nộp giải pháp hoàn chỉnh, gồm code huấn luyện, code suy luận và dữ liệu, dưới dạng gói Docker cho ban tổ chức qua biểu mẫu “Solution Submission” trên cổng Zalo AI Challenge. Vì file Docker thường khá lớn, các đội nên cung cấp checksum và một link Google Drive công khai để ban tổ chức tải về.

Mỗi đội được nộp tối đa 2 lần. Ban tổ chức chỉ đánh giá lần nộp cuối cùng. Hạn nộp: 23:59 (GMT+7).

**II. Vòng Private Test (20/11 – 23/11)**

- 9:00 sáng ngày 20/11, ban tổ chức phát hành tập private test. Các đội chạy giải pháp đã nộp trên tập này và nộp file kết quả (JSONL) qua mục Submission trên cổng Zalo AI Challenge, hạn 23:59 (GMT+7) ngày 23/11. Bảng xếp hạng private hiển thị theo thứ tự thời gian (dựa trên thời điểm nộp).

Ban tổ chức sẽ đánh giá các giải pháp đã nộp để xác minh kết quả, xem xét mã nguồn và phát hiện gian lận. Top 2 đội sẽ được công bố vào ngày 2/12.

## 2. Những điểm trong Regulations (PDF) ảnh hưởng trực tiếp tới đội

Bản Regulations chung (15 trang) không đổi luật chấm, nhưng có bốn điểm dễ khiến đội bị loại: giấy phép mã nguồn, mốc thời gian, giới hạn nộp và việc chia sẻ code/dữ liệu.

| Điều | Quy định | Ý nghĩa với đội |
| --- | --- | --- |
| 2.1 | Quốc tịch Việt Nam, có tài khoản Zalo, đủ 18 tuổi; nhân viên/cộng tác viên VNG không được thi | Cả 3 người kiểm tra điều kiện ngay |
| 2.2–2.3 | Mỗi người 1 tài khoản, chỉ thuộc 1 đội; đội tối đa 5 người; từng thành viên phải tự đăng ký trước khi vào đội | Trưởng nhóm tạo đội, 2 người còn lại đăng ký rồi được thêm vào |
| 3 | 26/10 mở đề · **16/11 23:59 nộp solution** (code train, code test, model) · 20/11 9:00 phát hành private test · 23/11 23:59 nộp kết quả cuối · 2/12 công bố top 2 mỗi track · 12/12 kết quả chính thức (GMT+7) | Mốc nộp sớm của đội: 12/11, chừa 13–16/11 làm đệm |
| 4.1 | Dữ liệu chỉ dùng phi thương mại, phải trích dẫn “challenge.zalo.ai”, xóa dữ liệu cá nhân khi kết thúc | Không đưa dữ liệu lên repo công khai |
| 4.2 | Được gán thêm nhãn cho tập train; cấm gán nhãn thủ công hoặc dùng dự đoán của người trên tập validation/test | Không ai tự tay sửa đáp án public test |
| 4.3 | Không chia sẻ dữ liệu cuộc thi ra ngoài đội | Google Drive/Colab chỉ chia sẻ trong 3 người |
| 4.5 | Chỉ dùng thư viện/mã nguồn có **giấy phép OSI**, không hạn chế thương mại | Ưu tiên mô hình Apache-2.0/MIT (Qwen, Whisper, PhoWhisper). Giấy phép Llama và Gemma không phải OSI — nên tránh |
| 5.1 | Tối đa 5 lần nộp mỗi ngày; chọn 1 bài nộp cuối để chấm; nộp trễ không được tính | 21 ngày × 5 = tối đa \~105 lần thử trên public leaderboard |
| 5.2 | Trước private test phải đóng băng model, nộp code train, code test, model, mô tả phương pháp, hướng dẫn chạy | README + hướng dẫn chạy là bắt buộc |
| 6.1 | Public leaderboard: cùng điểm thì bài nộp sớm hơn xếp trên; giải thưởng chỉ dựa vào private test | Đừng tối ưu quá mức cho public test. Xếp hạng cuối khi bằng điểm (theo trang đề): chấm lại bằng F1 bỏ qua hash, rồi đội có thời gian xử lý trung bình thấp hơn xếp trên, nên tốc độ cũng có giá trị |
| 7.1 | Mỗi đề: Giải Nhất 90.412.000 đ, Giải Nhì 64.580.000 đ (trước thuế) | Chỉ có 2 giải mỗi đề |
| 7.2 | Đội thắng phải nộp mã nguồn, tài liệu, cấp license sử dụng trong 2 tuần; phải phản hồi trong 1 tuần | Giữ repo sạch, có tài liệu từ đầu |
| 8.2 | Cấm chia sẻ code riêng tư với đội khác; chỉ được chia sẻ công khai trên forum chính thức | Repo GitHub để chế độ **private** |
| 12.2 | Khiếu nại trong 7 ngày làm việc sau khi công bố kết quả | — |

Mô hình dùng cho LifeMate phải được công bố trước **26/10/2026**.

### Cấu hình an toàn cả đội dùng chung (chốt 28/10)

Trong lúc BTC chưa trả lời các câu hỏi dưới đây, cả đội dùng cột giữa; khi BTC trả lời, Trí sửa bảng này và cập nhật `docs/`. Bộ thư viện này đã chạy trọn public test trên Kaggle T4 ngày 28/10 (số đo ở mục 7).

**BTC trả lời email (20:36 ngày 2/11):**

- Hướng dẫn Docker chi tiết sẽ có trong tuần đầu tháng 11. Base image dự kiến: `nvidia/cuda:13.2.0-devel-ubuntu22.04`, nên máy chấm hỗ trợ CUDA 13.2 (bản cu129 của đội chạy được) và thư viện CUDA của NVIDIA được chấp nhận trong thực tế.
- Dữ liệu chấm nằm ở `/data/private_test/...`, ROOT=`/data` (kiểu `/data` chứa thư mục split, đã thử trong image ngày 1/11).
- 30 giây là thời gian xử lý một mẫu, gồm tiền xử lý và ASR, không tính nạp mô hình và warmup. `predict.py` đã tính giờ từ trước bước ASR và nạp mô hình trước vòng lặp.
- Đánh giá chất lượng thì chạy theo lô được, nhưng trong Docker thời gian đo từng mẫu độc lập.
- Docker image dự kiến dưới 25 GB. Image hiện tại (base python:3.11-slim): khoảng 22,6 GB chưa nén, 14,7 GB nén; nếu bắt buộc dùng base CUDA devel (3,6 GB nén) thì khoảng 18 GB nén nhưng khoảng 30 GB chưa nén. Đã hỏi lại BTC: base image có bắt buộc không, 25 GB tính trước hay sau khi nén.

| Điều chưa rõ | Đội dùng tạm | Vì sao an toàn |
| --- | --- | --- |
| Driver NVIDIA và CUDA của máy chấm | torch 2.13.0, torchvision, torchaudio, torchcodec và vLLM 0.32.0 đều bản CUDA 12.9; image dựng từ `python:3.11-slim` | CUDA 12.x chạy trên mọi driver từ 525.60.13 nhờ tương thích phiên bản phụ; CUDA 13 cần driver từ 580. Repo ZAC 2025 [road-buddy](https://github.com/0Nguyen0Cong0Tuan0/road-buddy) (cũng A30, 30 giây/mẫu) ghi “CUDA 12.1+”. Triton biên dịch kernel cho A30 và T4 bằng ptxas 12.8. Image gốc `nvidia/cuda` bản 12.9 sẽ từ chối khởi động trên driver cũ hơn |
| Kiểu số | float16 cho ASR và LLM trên mọi máy | T4 không có bf16; A30 chạy fp16 nhanh như bf16, nên số đo trên T4 cùng kiểu số với máy chấm. Chỉ đổi sang bf16 nếu thấy fp16 tràn số |
| Cờ `docker run` (`--gpus`, `--shm-size`, `--ipc`) | chỉ dùng GPU 0; chạy thử Docker không thêm `--shm-size` hay `--ipc=host` | chạy được với cấu hình tối thiểu (shm 64 MB) thì vẫn chạy khi BTC thêm cờ |
| 30 giây có tính thời gian nạp mô hình không | nạp và làm nóng mô hình trước vòng lặp; ghi lại thời gian nạp | nếu BTC tính cả khởi động: đưa cache `torch.compile` vào image hoặc bật `enforce_eager` |
| Chạy song song nhiều mẫu | không: tuần tự từng mẫu, mỗi mẫu một ToolEnv | đúng với mọi cách tính giờ |
| Giấy phép thư viện CUDA của NVIDIA (không phải OSI) | chỉ dùng các gói pip NVIDIA mà torch và vLLM kéo theo | không thêm phần mềm đóng nào khác |
| Cách gắn `/data`, hình thức nộp image | `predict.py` tự nhận cả hai kiểu gắn; chuẩn bị `docker save` kèm checksum MD5 (mục 18) | làm lại theo hướng dẫn Docker khi BTC công bố |
| Mô hình | Qwen3-4B-Instruct-2507 (Apache-2.0) và PhoWhisper-medium (BSD-3), khoảng 4,8B tham số; greedy, seed cố định | trong giới hạn LLM dưới 5B, cả hệ dưới 6B |

## 3. Dữ liệu LifeMate sau khi giải nén

Bộ dữ liệu LifeMate (`train+public_test.zip`, gói v3.2.0, build 24/10/2026) đã được giải nén vào `/home/nmt/zalo-ai/data/lifemate/` (1,1 GB). Số liệu dưới đây đếm trực tiếp từ file, không lấy từ trang đề.

| Chỉ số | Train | Public test |
| --- | --- | --- |
| Số mẫu | 1.545 (có nhãn + transcript) | 634 (chỉ input) |
| Số app / số tool trong catalog | 46 / 147 | 36 / 122 |
| App chỉ có ở public test | — | **11 app mới**: ecommerce, event\_tickets, grocery, habit\_tracker, pantry, parking, public\_transit, recipes, stocks, train\_bus\_tickets, translator |
| Mẫu không có lịch sử hội thoại | 527 (34%) | 215 (34%) |
| Lịch sử dài nhất | 24 lượt (12 audio người dùng) | 24 lượt |
| App cài sẵn mỗi mẫu (TB) | 9,2 app, 32,5 tool | tương tự |
| Độ dài schema tool mỗi mẫu | TB 12,8K ký tự, tối đa 24,6K | TB 12,1K, tối đa 23,8K |
| Độ dài audio (300 mẫu đầu) | TB 7,2 giây, tối đa 15,7 giây | — |

Phân bố nhãn train: trung bình 2,29 lời gọi/mẫu (0 call: 111 mẫu; 1: 369; 2: 428; 3: 359; 4: 161; 5: 107; 6: 10). Có 217 mẫu gọi `sys.ask_missing_info`. Tổng 1.599 lời gọi `read`, 1.725 `write`. Tool hay gặp nhất: `contacts.search` (234), `sys.ask_missing_info` (217), `smart_home.light_set` (126), `reminders.create` (115), `bill_payment.list_bills` (112).

Ví dụ thật từ train cho thấy độ khó nằm ở lập luận có điều kiện và tự sửa lời:

- *“Nếu mai mưa thì dời chạy bộ muộn 1 tiếng, nhắn Sếp Dũng giờ mới; không mưa thì thôi.”* → `weather.get_forecast`, `calendar.list_events`, `calendar.update_event`, `contacts.search`, `sms.send`
- *“Nếu giá mua vào vàng SJC hôm nay dưới 123 triệu thì 9 giờ sáng mai nhắc tôi đi mua nhé.”* → chỉ `gold_price.get_price` (điều kiện không thỏa nên không tạo nhắc)
- *“Đặt báo thức 5 giờ nhé, à không, 5 rưỡi sáng mai đó”* → `alarm.create` với 5:30

Điều quan trọng: `zaic_tools` chỉ dùng thư viện chuẩn Python, có sẵn `validate` và CLI `python -m zaic_tools --validate submission.jsonl`. Train có `final_state` gold, nên đội tự dựng được bộ chấm local giống hệt công thức của BTC.

## 4. Vì sao chọn LifeMate

**Khuyến nghị: chọn LifeMate.** Với 3 người và 17 ngày đến mốc nộp của đội, LifeMate dễ đạt điểm cao hơn. Pipeline chia sẵn thành 3 khối độc lập, BTC đã cho sẵn môi trường mô phỏng và 1.545 quỹ đạo gọi tool có nhãn để fine-tune. Trả lời sai cũng chỉ bị 0 điểm, không bị âm.

**Rủi ro chính của LifeMate và cách xử lý:**

- **ASR nghe sai tên riêng và con số** (*“bác Ba”*, *“500 nghìn”*, *“5 rưỡi”*): dùng mô hình ASR đã fine-tune cho tiếng Việt, rồi để agent tìm tên qua `contacts.search` thay vì tin nguyên văn transcript.
- **Ngữ cảnh 16K token:** schema tool dài tới 24,6K ký tự, phải nén schema sang dạng rút gọn trước khi đưa vào prompt.
- **App chưa thấy bao giờ:** không fine-tune “học thuộc” tên tool; train sao cho mô hình đọc schema trong prompt. Nên tự sinh thêm app giả lập để luyện khả năng này.
- **Giới hạn 30 giây/mẫu:** phải ASR cả các lượt audio trong lịch sử (tới 12 file). Chạy batch ASR và dùng vLLM có prefix caching.

## 5. Kiến trúc giải pháp đề xuất (LifeMate)

Giải pháp là một vòng lặp ASR → LLM → ToolEnv chạy trong Docker, tổng khoảng 4,8B tham số, dưới trần 6B.

&#91;embedded content: kiến trúc LifeMate · ASR → LLM → ToolEnv trong Docker\]

LLM chỉ đề xuất từng lệnh một; code của đội validate trước rồi mới call, nên lệnh sai định dạng không bao giờ vào log chấm điểm.

| Thành phần | Lựa chọn chính | Dự phòng | Tham số | Giấy phép |
| --- | --- | --- | --- | --- |
| ASR | `openai/whisper-large-v3-turbo` fine-tune tiếng Việt, hoặc `vinai/PhoWhisper-medium` | `vinai/PhoWhisper-small` | \~0,8B | MIT / kiểm tra model card PhoWhisper |
| LLM | `Qwen/Qwen3-4B-Instruct-2507` + LoRA | `microsoft/Phi-4-mini-instruct` (3,8B) | \~4,0B | Apache-2.0 / MIT |
| Phục vụ | vLLM, temperature 0, prefix caching, `max_model_len=16384` | Transformers thuần | — | Apache-2.0 |

Tên và giấy phép mô hình ghi theo hiểu biết của mình; mở model card trên Hugging Face để xác nhận ngày phát hành (trước 26/10/2026) và giấy phép trước khi chốt.

**Sáu quyết định kỹ thuật then chốt:**

1. **Đánh giá hai tầng:** chạy agent trên transcript gold và trên transcript ASR. Chênh lệch giữa hai điểm cho biết lỗi nằm ở “tai” hay “não”.
2. **Nén schema:** bỏ trường lặp, viết mỗi tool một dòng kiểu `ten_tool(tham_so: kiểu, …) — mô tả`, chỉ đưa tool của `installed_apps`.
3. **Validate trước khi call** (hình trên) và giới hạn tối đa 8 bước mỗi mẫu.
4. **Không gọi thừa:** mỗi lệnh đọc không có trong đáp án làm giảm precision. Dạy mô hình bắt chước đúng thói quen của nhãn train (ví dụ gọi `get_status` trước `light_set` khi lịch sử chưa có kết quả đó, và không gọi lại khi đã có).
5. **Dữ liệu SFT:** 1.545 quỹ đạo train (đã trừ phần validation), cộng dữ liệu tổng hợp với app giả lập để mô hình quen đọc schema lạ. Huấn luyện cả trên transcript có lỗi ASR để mô hình chịu được nhiễu.
6. **Tất định:** greedy decoding cho cả ASR và LLM, cố định seed, khóa phiên bản thư viện trong Docker.

## 6. Phân công 3 thành viên (đề LifeMate)

Mỗi người sở hữu trọn một khối của pipeline và giao nộp qua một “hợp đồng” cố định, nên ba người làm song song từ ngày đầu. Phân công đã chốt ngày 26/10: A — Nguyễn Trần Đan Huy, B — Lâm Hải Phong, C — Nguyễn Minh Trí (trưởng nhóm, người nộp bài). Các chữ (A), (B), (C) trong checklist mục 9 ứng với ba người này.

| Thành viên | Vai trò | Sở hữu | Giao cho người khác | Chỉ số theo dõi |
| --- | --- | --- | --- | --- |
| **A** — Nguyễn Trần Đan Huy | **Speech** — âm thanh & ASR | Chọn và fine-tune mô hình ASR tiếng Việt; chuẩn hóa số, tiền, giờ; tăng tốc (faster-whisper/CTranslate2); ASR cả các lượt audio trong lịch sử | Hàm `transcribe(paths) -> list[str]` + file cache transcript cho train và public test | WER/CER trên train (so với `audio_text`); giây/mẫu |
| **B** — Lâm Hải Phong | **Agent** — LLM gọi tool | Prompt, nén schema tool, vòng lặp ReAct với `ToolEnv`; LoRA fine-tune LLM \~4B trên quỹ đạo train; sinh dữ liệu tổng hợp cho app mới; luật cho `ask_missing_info` và ngoài phạm vi | Hàm `run_agent(transcript, context, history, env)` + checkpoint LoRA đã merge | Điểm local trên tập validation (dùng transcript gold và transcript ASR) |
| **C** — Nguyễn Minh Trí | **Platform** — đánh giá, nộp bài, Docker; kiêm trưởng nhóm | Bộ chấm local giống công thức BTC; chia train/validation (giữ riêng một số app để giả lập app mới); script chạy toàn bộ + nộp public mỗi ngày (≤ 3/5 lượt) và giữ bảng theo dõi; phục vụ LLM bằng vLLM; Docker offline; kiểm tra 30 giây/mẫu và tính tất định; README và hồ sơ nộp | `scripts/evaluate.py`, `scripts/predict.py`, `Dockerfile`, bảng theo dõi lần nộp | Score local, score public, thời gian/mẫu, có chạy lại ra cùng hash không |

Việc chung cả đội:

- **Phân tích lỗi 30 phút mỗi tối:** C xuất 20 mẫu sai, cả đội gán nguyên nhân (ASR / chọn tool / tham số / thiếu bước / thừa bước), rồi chia việc cho ngày hôm sau.
- **Quy tắc nộp public:** mỗi ngày dùng tối đa 3/5 lượt, giữ 2 lượt dự phòng; ghi lại commit, cấu hình và điểm của mỗi lần. Form nộp chỉ nhận file .jsonl tối đa 5 MB và có ô “Describe your solution”: ghi commit, cấu hình và điểm local vào đó để chính trang nộp cũng là sổ theo dõi.
- **Không ai đọc `*_environment/` trong code suy luận.** Chỉ code phân tích trên train mới được đọc, và code đó để riêng trong thư mục `analysis/`.

## 7. Timeline từ 26/10 đến khi nộp (12/11)

Bốn mốc G1–G4 chia 17 ngày thành 5 giai đoạn, mỗi mốc sớm hơn kế hoạch ban đầu 1–2 ngày; mốc G4 ngày 12/11 chừa lại 4 ngày đệm (13–16/11) để xử lý sự cố upload hoặc Docker.

&#91;embedded content: timeline đội · 26/10 – 23/11/2026\]

Nếu trễ mốc nào, cắt bớt phạm vi của giai đoạn cải thiện (mốc G2) chứ không lùi mốc G3 và G4. Một giải pháp trung bình đã đóng gói xong tốt hơn một giải pháp tốt chưa chạy được trong Docker.

**Đẩy nhanh nhưng giữ an toàn (cập nhật 26/10).** Tiến độ được kéo sớm 1–2 ngày mỗi mốc, kèm bảy quy tắc để làm nhanh mà không tăng rủi ro:

1. **Docker khung trước 3/11:** Trí đóng gói ngay bản baseline thành image chạy được với `--network none`. Lỗi đóng gói lộ ra sớm, giai đoạn 3 chỉ còn thay mô hình mới vào.
2. **Mỗi task vẫn qua PR và bộ chấm local**, dù gấp đến đâu. Không ai push thẳng lên `main`.
3. **Ba bước kiểm tra không được bỏ:** chạy offline, hai lần chạy ra cùng hash, thời gian mỗi mẫu dưới 20 giây.
4. **Nộp public tối đa 3/5 lượt mỗi ngày**, dù làm được nhiều task. Chỉ nộp bản đã tăng điểm local.
5. **Nộp Docker lần 2 chỉ khi có lỗi nghiêm trọng ở lần 1**, và chỉ sau khi bản mới đã chạy offline thành công trên GPU thuê. BTC chỉ chấm lần nộp cuối, kể cả khi nó lỗi.
6. **Thời gian dư dành cho app mới** (function masking, dữ liệu tổng hợp, phân tích lỗi), không dành để nhích điểm public. Nếu xong việc trước G2, không dời G2 lên mà bắt đầu đóng gói sớm.
7. **Tốc độ: đúng trước, nhanh sau.** Mẫu vượt 30 giây mất trọn điểm, và khi bằng điểm thì đội có thời gian xử lý trung bình thấp hơn xếp trên, nên càng nhanh càng tốt — nhưng không đổi vài điểm F1 lấy vài giây. Mục tiêu đo trên Kaggle T4: mẫu chậm nhất dưới 20 giây, 0 mẫu vượt 30 giây, thời gian trung bình càng thấp càng tốt (ghi vào `analysis/runs.csv` mỗi lần thử). Cách tăng tốc không mất điểm: nạp sẵn mô hình trước vòng lặp (`predict.py` đã làm; agent viết hàm `warmup()` để nạp LLM), ASR gộp mọi lượt audio thành một lô, vLLM bật prefix caching, nén schema tool, giới hạn số token sinh mỗi bước, ép đầu ra đúng JSON, không gọi thừa lệnh đọc. Xử lý song song nhiều mẫu chờ BTC trả lời cách tính 30 giây.

### Số đo tốc độ trên Kaggle T4 (28/10)

Trên T4, sinh token đủ nhanh nhưng prefill prompt dài rất chậm: 10.000 token chưa có cache mất 42 giây, có prefix cache chỉ 0,3 giây. Đo bằng `scripts/kaggle_t4.py` (vLLM 0.32.0, CUDA 12.9, fp16, `max_model_len=16384`, `gpu_memory_utilization=0.8`), sau khi đã làm nóng.

| Phép đo | Kaggle T4 | Ghi chú |
| --- | --- | --- |
| ASR PhoWhisper-medium, 634 mẫu public | trung bình 1,98 giây/mẫu, chậm nhất 5,22 giây | gồm cả audio trong lịch sử |
| Nạp vLLM Qwen3-4B | 165 giây | gồm torch.compile 40 giây và CUDA graph 27 giây; không tính vào từng mẫu |
| Làm nóng (lượt đầu mỗi kiểu gọi) | 57 giây | lượt đầu phải biên dịch kernel Triton; `warmup()` phải chạy cả prompt dài |
| Sinh token, ngữ cảnh ngắn | 19 token/giây | 128 token mất 6,8 giây |
| Sinh token, ngữ cảnh 10.000 token | 12 token/giây | 128 token mất 10,6 giây |
| Prefill 10.000 token chưa có cache | 42 giây | T4 không có FlashAttention nên vLLM dùng kernel attention Triton |
| Prefill 10.000 token đã có prefix cache | 0,3 giây | chỉ tính phần token mới |
| Bộ nhớ vLLM và ASR cùng lúc | đỉnh 14,9 / 15,6 GB | KV cache chứa 18.768 token, đủ cho 16.384 |

Hệ quả cho agent: đặt phần chung của prompt (luật, schema tool) cố định ở đầu để bước sau và mẫu sau trúng prefix cache, giữ prompt bước đầu ngắn và giới hạn token sinh mỗi bước. Prefill trên T4 chậm hơn A30 nhiều hơn mức 2–3 lần vì A30 dùng được FlashAttention, nên cần đo lại trên một GPU Ampere trước khi chốt giới hạn số token.

**Ảnh chụp bảng public lúc 21:26 ngày 26/10:** 7 đội đã nộp ngay ngày đầu; đội đầu bảng 96,39 điểm, đội thứ hai 67,61, thấp nhất 5,99. Trang bảng xếp hạng nhắc điểm public chỉ để tham khảo. Hai bài học: mặt bằng có thể rất cao nên bộ chấm local phải xong sớm; và nên nộp thử một file đúng định dạng ngay từ giai đoạn 0 thay vì chờ G1.

## 8. Sơ đồ quy trình và phụ thuộc giữa các việc

Ba người làm song song trong làn của mình và chỉ phải chờ nhau ở năm chỗ bàn giao và bốn mốc chung.

&#91;embedded content: quy trình 3 làn · 4 mốc G1–G4\]

Năm chỗ bàn giao: C đưa bộ chấm cho B trước tiên; A đưa transcript ASR của tập train (không phải public test) cho B để train chống nhiễu; C đưa danh sách lỗi cho B mỗi tối; B đưa model cuối cho C đóng gói; C đưa link + checksum cho A kiểm tra độc lập. Không ai bắt đầu giai đoạn sau khi mốc trước chưa đạt.

## 9. Checklist theo giai đoạn

Tích từng ô khi xong. Chữ cái trong ngoặc là người chịu trách nhiệm (A Speech, B Agent, C Platform).

### Giai đoạn 0 — Khởi động (26–27/10)

- [x] Cả 3 người đăng ký tài khoản trên challenge.zalo.ai; trưởng nhóm tạo đội và thêm 2 người còn lại (C)
- [x] Tạo repo GitHub **private**, `.gitignore` loại trừ thư mục `data/` (C)
- [x] Tài khoản Kaggle (xác minh số điện thoại để mở GPU) và Hugging Face cho cả 3 người (cả đội) — 27/10: Huy và Phong đã vào repo GitHub private và org Hugging Face zac2026-lifemate (quyền write), cả hai đã tạo tài khoản Kaggle; cả 3 người đã có Kaggle và đã xác minh số điện thoại. Dữ liệu đội: Kaggle Dataset private mattmoon31/zac2026-lifemate-data (giống hệt gói gốc). Drive đội: thư mục ZAC2026-LifeMate trên Drive 100 GB của Trí (nop-bai/, noi-bo/)
- [ ] Đọc `README.md` của gói dữ liệu và mục 1 của tài liệu này (cả đội)
- [x] Chạy `python -m zaic_tools --split public_test --root .. --apps` để xem danh sách app/tool (C)
- [x] Nộp thử sớm một file “không gọi tool” (mỗi mẫu `tool_calls` rỗng, `state_hash` lấy từ ToolEnv của chính mẫu đó) để kiểm định dạng và quy trình nộp; dùng lượt nộp vốn bị bỏ phí trong ngày (C) — đã nộp 26/10 lúc 22:03, được 5,99 điểm (≈ 38/634 mẫu có đáp án rỗng), đúng dự kiến

### Giai đoạn 1 — Baseline chạy được từ đầu đến cuối (28–30/10)

- [x] Bộ chấm local: chạy lại call gold để lấy hash gold, tính state match + F1 đúng công thức (C) — xong 26/10: analysis/scorer.py, chấm đáp án train ra 100, file không gọi tool ra 7,18
- [x] Tách tập validation \~300 mẫu, trong đó giữ riêng vài app không dùng khi train (C) — xong 26/10: 300 mẫu = 181 seen + 119 unseen (4 app giữ riêng: medication, library, bike\_rental, home\_security); train còn 1.245 mẫu
- [ ] ASR zero-shot trên toàn bộ audio train và public test, lưu cache, đo WER/CER (A)
- [x] Agent zero-shot với LLM \~4B trên transcript gold, ghi điểm local đầu tiên (B) — xong 29/10 ở PR #3: 23,57 trên Kaggle T4 (300 mẫu val)
- [x] Script chạy bọc từng mẫu bằng `try/except` và giới hạn thời gian, luôn ghi đủ một dòng cho mỗi mẫu; kiểm tra bằng `python -m zaic_tools --validate` trước khi nộp (C)
- [x] Nối ASR + agent, chạy toàn bộ public test, `--validate`, **nộp lần đầu** (C) — mốc G1, 30/10. Ngày 28/10 đã chạy thử trọn pipeline trên Kaggle T4 bằng `scripts/kaggle_t4.py` với agent khung: 634 mẫu, 0 lỗi, `--validate` sạch; file giống hệt bài 5,99 nên không nộp lại. Đã nộp G1 lúc 2:17 ngày 30/10 (ASR PhoWhisper-medium + LoRA, agent PR #3): 23,67 điểm public, val local 16,84

### Giai đoạn 2 — Cải thiện (31/10–6/11)

- [x] Fine-tune ASR trên audio train (cả audio lượt cuối lẫn audio lịch sử) (A) — xong 30/10 ở PR #2: PhoWhisper-medium + LoRA 2 epoch trên train\_ids, WER val lượt cuối 12,0% (bản gốc 28,7%)
- [x] Chuẩn hóa số, tiền, giờ trong transcript (*“năm trăm nghìn”*, *“5 rưỡi”*) (A) — xong ở PR #2 (LIFEMATE\_ASR\_NORMALIZE=1) nhưng để tắt: mô hình LoRA đã tự viết chữ số như câu gốc, bật lên làm WER tăng từ 13,2% lên 14,4%
- [ ] Nén schema tool để prompt lớn nhất còn dưới \~12K token (B) — 31/10: làm chung với SFT v1 (đổi phần dựng prompt là phải train lại), giữ nguyên mô tả tool và tham số
- [x] Chuyển 1.545 quỹ đạo train thành dữ liệu SFT nhiều lượt có tool result (B) — xong 30/10 ở PR #6 (training/agent/build\_sft.py): 1.245 mẫu train\_ids, bỏ schema 4 app giữ riêng
- [x] LoRA SFT trên Kaggle/Colab; so điểm validation trước/sau (B) — xong 30/10 ở PR #6, SFT v0 (QLoRA r16, 2 epoch): transcript đúng 24,58 → 54,18 (25 s) / 63,38 (75 s); cả pipeline 20,83 → 50,76 (75 s); nộp lần 2 ngày 31/10 được 47,06 public (G1: 23,67); mô hình ở HF zac2026-lifemate/agent-qwen3-4b-sft-v0
- [ ] Sinh dữ liệu tổng hợp cho app chưa thấy bằng LLM lớn (chỉ dùng lúc phát triển) (B, A hỗ trợ)
- [ ] Phân tích lỗi mỗi tối, cập nhật bảng điểm (cả đội)
- [ ] Đo thời gian/mẫu trên Kaggle T4 (chậm hơn máy chấm A30 khoảng 2–3 lần, nên đạt trên T4 là an toàn; riêng prefill prompt dài trên T4 chậm hơn nhiều hơn thế vì không có FlashAttention); mẫu chậm nhất phải dưới 20 giây (C) — 28/10: đã đo bằng `scripts/kaggle_t4.py`, số đo ở mục 7; 31/10: SFT v0 ở giới hạn 25 s mất 9,2 điểm so với 75 s (54,18 và 63,38) vì gọi tool nhiều lượt hơn, cần đo lại trên GPU Ampere; 5/11: bản cuối (ASR 2 epoch + SFT v1 + luật chặn) ở 25 s trên T4 được 44,18 (75 s: 50,86), TB 14,2 s, chậm nhất 23,8 s, 0 mẫu vượt 30 s
- [x] Thêm bước `env.validate` trước mỗi lời gọi, sửa một lần rồi bỏ nếu vẫn lỗi — mục 14.1 (B) — xong 29/10 ở PR #3
- [x] Thử từng luật chặn lời gọi trước khi gửi vào ToolEnv (dừng ngay sau ask\_missing\_info, không đọc lại điều lịch sử đã có, bỏ lệnh đọc trùng) trên validation — mục 14.2 (B viết, C đo) — xong 4/11 (PR #10): cả pipeline 50,28 → 50,86, gold v1 +1,30; BLOCK\_ASK\_ID\_NO\_READ để tắt
- [x] Sắp xếp mẫu sai theo số điểm bị mất, ưu tiên lỗi lệnh ghi — mục 14.3 (C)
- [x] Thử `hotwords` / `initial_prompt` cho ASR, chỉ giữ nếu WER giảm — mục 14.4 (A) — đã thử 30/10 (PR #4, prompt\_ids từ hồ sơ và lịch sử): tên riêng sai 22% xuống 19%, nhưng điểm cả pipeline giảm từ 20,83 xuống 19,49 nên để tắt
- [x] Thêm cột điểm local cạnh điểm public trong bảng theo dõi lần nộp — mục 14.5 (C)
- [x] Docker khung: đóng gói bản baseline thành image, chạy được với `--network none` — trước 3/11 (C) — xong 27/10: image lifemate:khung (26,9 GB), ra đúng file nộp 5,99, thấy GPU
- [x] **Đóng băng tính năng** — mốc G2, 6/11: sau ngày này chỉ sửa lỗi — đóng băng 6/11 sau khi merge PR #12 (chống tràn ngữ cảnh khi cài nhiều app, 0abd252); image lifemate:g2 build từ 912814b

### Giai đoạn 3 — Đóng gói Docker (7–10/11)

- [x] Đọc và làm đúng hướng dẫn Docker riêng của BTC khi được công bố (C) — xong 13/11: đóng gói lại theo Docker\_Guide\_ZAC2026\_LifeMate.pdf (a188a4a, image lifemate:v3), chi tiết ở mục 18
- [x] Dockerfile: CUDA + vLLM + trọng số mô hình nằm sẵn trong image, đọc `/data`, ghi `result/submission.jsonl` (C) — xong 31/10 (commit 07a6cb4): image `lifemate:sft-v0` có sẵn ASR 2 epoch + SFT v0, bỏ 8,2 GB cache uv; kiểm tra trong container `--network none` đạt (thư viện, GPU, tự nhận split, ASR). LLM 4B chưa chạy được trên GPU 8 GB của máy, để buổi thuê GPU. 5/11 (image lifemate:g2): thử vLLM trên RTX 5070 Laptop (Blackwell sm\_120, cùng kiến trúc RTX 5090 của máy chấm) bằng một Qwen3 2 lớp trọng số ngẫu nhiên cùng cấu hình attention: image cũ không khởi động được vì bộ lấy mẫu FlashInfer đòi nvcc; sửa bằng VLLM\_USE\_FLASHINFER\_SAMPLER=0 (912814b; agent greedy nên đầu ra không đổi) và ghim digest base python:3.11-slim-bookworm
- [x] Script tự nhận tên split từ `/data/*_tools_catalog.json` và chạy được với cả hai kiểu gắn thư mục. `ToolEnv` tìm file theo đường dẫn `<root>/<split>/<split>_environment/<id>/state.json` (đã kiểm trong mã nguồn), nên nếu `/data` chính là thư mục split thì tạo symlink `/tmp/zroot/<split>` → `/data` rồi dùng `root="/tmp/zroot"`. Xác nhận lại với hướng dẫn Docker của BTC (C) — 1/11: thử trong image (--network none, /data chỉ đọc) cả hai kiểu đều tạo được ToolEnv, cùng state\_hash; kiểu /data là thư mục split cần ghi được /tmp. 13/11: hướng dẫn Docker xác nhận dữ liệu ở /data/private\_test/ (kiểu thư mục cha); Test Solution và GPU thuê đều chạy được
- [x] Xác nhận driver NVIDIA và phiên bản CUDA của máy chấm A30 (hỏi BTC hoặc xem hướng dẫn Docker). Ngày 28/10 đã chuyển sang bản CUDA 12.9, chạy được trên driver từ 525.60.13 (xem mục 2); khi thuê GPU, chọn máy có driver cũ (CUDA tối đa 12.2) để thử trường hợp xấu nhất. 13/11: hướng dẫn Docker ghi máy chấm là 1 RTX 5090 32 GB, driver 595.58.03, CUDA 13.2; image CUDA 12.9 của đội đã chạy được trên máy BTC (Test Solution) (C)
- [ ] Giảm kích thước image (khung hiện 26,9 GB chưa kể mô hình) để docker save và upload Drive nhanh hơn (C) — 31/10: bỏ cache uv, thư viện còn 12,4 GB, cộng mô hình 9,6 GB. 1/11: docker save nén gzip ra 14,67 GB (6 phút); thư viện lớn đều cần cho GPU (CUDA 4,4 GB, torch 1,7 GB, vLLM 1,7 GB), các gói bỏ được cộng lại chưa tới 1 GB nên không cắt. Thử tốc độ upload Drive trước 10/11. 5–6/11: upload từ nhà file 14,67 GB mất khoảng 1 giờ 35 phút (23:20 → 0:55), khoảng 2,6 MB/s; Drive báo đúng 14.671.389.673 byte
- [x] Chạy `docker run --network none` trên toàn bộ public test, so với file đã nộp (C) — xong 13/11 trên RTX 5090 thuê: 634 mẫu, 0 lỗi, TB 1,01 s/mẫu, 625/634 mẫu giống hệt file nộp lần 4
- [x] Cố định seed, temperature 0; chạy 2 lần ra cùng hash (B, C) — xong 1/11: chạy lại 100 mẫu val cả pipeline (ASR 2 epoch + SFT v0, 75 s) trên Kaggle T4 khác máy, cách 1 ngày: 100/100 cùng tool\_calls và state\_hash. Mẫu sát hạn giờ vẫn có thể khác giữa hai lần vì agent dừng theo thời gian thật
- [x] Kiểm tra tổng tham số < 6B, LLM < 5B, ngữ cảnh ≤ 16.384 token (B) — xong 31/10 trong image: ASR 0,764B + LLM 4,022B = 4,786B; max\_model\_len=16384 trong lifemate/agent.py
- [x] Kiểm tra giấy phép OSI của mọi mô hình và thư viện (A) — xong 1/11 (scripts/check\_licenses.py, chạy trong image): 201 gói, 178 giấy phép OSI, 23 thư viện CUDA của NVIDIA (giấy phép NVIDIA, cần cho GPU; đã thêm câu hỏi cho BTC); PhoWhisper-medium BSD-3-Clause, Qwen3-4B-Instruct-2507 Apache-2.0
- [ ] README: mô hình đã dùng, cách train, cách chạy; ghi nguồn dữ liệu “challenge.zalo.ai” theo điều 4.1 (cả đội) — 1/11: bản đầy đủ trong README.md (dbfaf84), cập nhật khi chốt mô hình cuối
- [x] Thuê GPU 24 GB trên RunPod hoặc Vast.ai khoảng 3–5 giờ (\~$2–4, tức 50.000–100.000 đ) để chạy thử Docker image và đo thời gian gần giống máy chấm. Chọn loại on-demand (không bị ngắt); ưu tiên A10 24 GB vì chậm hơn A30, đạt trên A10 là chắc chắn đạt (C) — xong 13/11: thuê 1 RTX 5090 (đúng loại máy chấm) trên Vast.ai, máy ảo Ubuntu 22.04, khoảng 4,4 USD; chạy đúng file nộp như BTC: val 50,86 ở hạn 25 s, TB 0,99 s/mẫu, chậm nhất 3,12 s; 4/300 mẫu khác giữa hai lượt (CAP\_NHAT 13/11 chiều)
- [x] Chạy Test Solution của BTC (Portal → LifeMate → tab Test Solution) với đúng file image định nộp, tới khi báo “Test passed”: mỗi ngày 1 lượt, đóng 23:59 ngày 15/11; cần link Drive công khai của file và MD5 (mục 18) (C) — xong 13/11: image lifemate:v3 “Test passed” lúc 9:15 (MD5 e08ba857…), sau khi đóng gói lại theo hướng dẫn Docker của BTC
- [x] **Image chạy được offline** — mốc G3, 10/11 — đạt 13/11 (trễ 3 ngày): image lifemate:v3 qua Test Solution và chạy --network none trên RTX 5090

### Giai đoạn 4 — Nộp giải pháp (11–12/11)

- [ ] `docker save` → nén → tạo checksum MD5 (ô “Checksum MD5” của form BTC và của Test Solution, mục 18) và SHA-256 (đội tự đối chiếu) → upload Google Drive, bật link công khai (C). Trước khi save: gắn git tag cho commit nộp, ghi image ID và tên mô hình vào CAP\_NHAT, đặt tên file theo phiên bản (vd. lifemate\_v1\_1211.tar.gz, không dùng tên chung), không sửa gì sau lần chạy thử cuối trên GPU thuê; người thứ hai so checksum trước khi gửi form (bài học nộp nhầm file ngày 1/11 và mục 16)
- [ ] Một người khác tải lại từ link, kiểm checksum và chạy thử (A)
- [ ] Gửi form “Solution Submission” kèm code train, code suy luận, dữ liệu — mốc G4, 12/11 (C). 10/11: theo giao diện cổng thi, nút “Submit solution” chỉ hiện trong ngày 16/11 (mục 18); nếu BTC không mở sớm hơn thì 12/11 là ngày chốt image và qua Test Solution, form gửi sáng 16/11
- [ ] 13–16/11 là thời gian đệm; chỉ dùng lượt nộp thứ hai khi có lỗi nghiêm trọng

### Sau khi nộp

- [ ] 20/11 lúc 9:00: tải private test, chạy đúng image đã đóng băng, nộp kết quả trước 23:59 ngày 23/11 (C)
- [ ] Tắt link công khai của Docker image trên Google Drive khi BTC đã xác nhận tải xong và có kết quả cuối (C)
- [ ] Nếu vào top 2 (công bố 2/12): phản hồi BTC trong 1 tuần; nộp mã nguồn, tài liệu và cấp license trong 2 tuần (điều 7.2) (C)
- [ ] Khi cuộc thi kết thúc: xóa dữ liệu thi khỏi máy cá nhân, Kaggle, Hugging Face và Drive (điều 4.1) (cả đội)
- [ ] Sau khi có kết quả chính thức (12/12), giữ dự án trên GitHub của Trí làm portfolio dù thắng hay thua. Trước khi đổi repo sang public: rà toàn bộ lịch sử git không có dữ liệu thi, transcript, token hay thông tin cá nhân; nếu vào top 2 thì đọc điều khoản license BTC yêu cầu (điều 7.2); hỏi ý Huy và Phong; thêm README (phương pháp, kết quả, trích dẫn challenge.zalo.ai) và giấy phép OSI (C)

## 10. Công cụ và nguồn dữ liệu đề xuất

Kaggle Notebooks là nơi chính để fine-tune và chạy thử. Kaggle T4 dùng để đo thời gian hằng ngày (T4 chậm hơn máy chấm A30, nên số đo là an toàn); ở giai đoạn 3 mới thuê vài giờ GPU 24 GB để chạy thử Docker image trong điều kiện gần giống máy chấm. Hạn mức và giá dưới đây là con số gần đúng theo hiểu biết của mình, chưa tra cứu lại — hãy kiểm tra trên trang của từng dịch vụ.

### Tính toán

| Công cụ | Dùng để | Ghi chú |
| --- | --- | --- |
| Kaggle Notebooks | Fine-tune LoRA cho LLM \~4B, fine-tune ASR, chạy thử toàn bộ | Miễn phí, khoảng 30 giờ GPU/tuần/người (2×T4 hoặc P100). 3 người ≈ 90 giờ/tuần. Dữ liệu upload dạng Dataset **private** |
| Google Colab | Thử nhanh, debug notebook | Bản miễn phí có T4 nhưng hay bị ngắt; Colab Pro có L4/A100 nếu đội có ngân sách |
| RunPod / Vast.ai | Thuê theo giờ GPU 24 GB (A30, A10, RTX 4090) để đo thời gian và test Docker | Chỉ thuê ở giai đoạn 3 (7–10/11), 3–5 giờ là đủ. RTX 4090 khoảng $0,35–0,74/giờ on-demand; tổng \~$2–4. Kiểm tra giá thật trước khi thuê |
| GPU của trường/lab | Chạy dài, không lo hết hạn mức | Nếu có, ưu tiên dùng cho fine-tune |

### Phối hợp và theo dõi

| Công cụ | Dùng để |
| --- | --- |
| GitHub (repo private) + GitHub Projects | Code, review, bảng công việc |
| Weights & Biases (gói miễn phí cho học thuật) | Theo dõi loss, WER, điểm validation qua từng lần thử |
| Hugging Face Hub (repo private) | Lưu checkpoint LoRA, chuyển mô hình giữa Kaggle và máy thuê |
| Google Drive | Lưu Docker image cuối cùng (link công khai chỉ bật lúc nộp) |
| Docker + NVIDIA Container Toolkit | Đóng gói và chạy offline |

### Nguồn dữ liệu và mô hình

Luật LifeMate cho dùng dữ liệu công khai và mô hình mã nguồn mở công bố trước 26/10/2026 nếu giấy phép cho phép. Dữ liệu tổng hợp sinh bằng LLM/TTS bên ngoài chỉ được dùng lúc phát triển. Giấy phép dữ liệu ghi dưới đây cũng theo hiểu biết của mình, cần đọc lại trên trang gốc.

| Nguồn | Nội dung | Dùng cho |
| --- | --- | --- |
| Hugging Face Hub | Mô hình ASR, LLM, bộ dữ liệu | Mọi thứ |
| Mozilla Common Voice (tiếng Việt) | Giọng đọc có transcript, CC0 | Fine-tune ASR thêm |
| Google FLEURS (vi\_vn) | Giọng đọc đa ngôn ngữ, CC BY 4.0 | Đánh giá ASR |
| VIVOS, VLSP | Ngữ liệu tiếng Việt | Kiểm tra giấy phép trước (VIVOS có điều khoản phi thương mại, VLSP cần đăng ký) |
| Salesforce xLAM function-calling-60k, Glaive function-calling v2, ToolACE | Dữ liệu gọi hàm tiếng Anh | Trộn thêm khi SFT để mô hình quen đọc schema lạ |
| Berkeley Function Calling Leaderboard (BFCL) | Bảng xếp hạng mô hình gọi hàm | Chọn LLM nền |
| Kaggle Datasets / Kaggle Discussions | Notebook mẫu, thảo luận kỹ thuật ASR và function calling | Tham khảo ý tưởng |
| Forum chính thức challenge.zalo.ai | Thông báo, hướng dẫn Docker, hỏi đáp với BTC | Theo dõi hằng ngày |

## 11. Repo GitHub nên cài

Mỗi người cài phần của mình cộng với phần công cụ chung ở cuối mục. Cột “Giúp điểm cao hơn ở đâu” nói rõ thư viện đó cải thiện khâu nào. Thư viện nào nằm trong Docker đều phải có giấy phép OSI; giấy phép dưới đây đã tra sơ bộ ngày 26/10, Huy kiểm tra lại toàn bộ ở giai đoạn 3.

### A · Speech — Nguyễn Trần Đan Huy

| Repo | Dùng để | Giúp điểm cao hơn ở đâu | Giấy phép |
| --- | --- | --- | --- |
| `VinAIResearch/PhoWhisper` | Mô hình ASR gốc đã học tiếng Việt | Ít sai dấu thanh, chính tả hơn Whisper gốc, nên LLM nhận câu đúng hơn | Model card ghi BSD-3-Clause, README ghi Apache-2.0; cả hai đều là OSI |
| `openai/whisper` (bản large-v3-turbo) | Phương án để so sánh | Chọn mô hình theo WER đo thật trên train, không đoán | MIT |
| `huggingface/transformers`, `huggingface/datasets`, `huggingface/peft` | Fine-tune Whisper/PhoWhisper trên audio train (Seq2SeqTrainer, có thể dùng LoRA) | Mô hình quen giọng đọc và từ vựng của đề: tên app, số tiền, giờ | Apache-2.0 |
| `iver56/audiomentations` | Tăng cường dữ liệu: thêm nhiễu, đổi tốc độ, tiếng vọng | Chỉ có khoảng 1.500 mẫu; tăng cường giúp mô hình không học thuộc | MIT (kiểm tra lại) |
| `jitsi/jiwer` | Tính WER/CER | Có số đo thì mới biết bản fine-tune có tốt hơn thật không | Apache-2.0 |
| `SYSTRAN/faster-whisper`, `OpenNMT/CTranslate2` | Chuyển mô hình đã fine-tune sang CTranslate2 để chạy nhanh | ASR nhanh thì còn nhiều thời gian cho LLM trong giới hạn giây/mẫu | MIT |

### B · Agent — Lâm Hải Phong

| Repo | Dùng để | Giúp điểm cao hơn ở đâu | Giấy phép |
| --- | --- | --- | --- |
| `unslothai/unsloth` | LoRA/QLoRA cho Qwen3-4B trên Kaggle T4 | Train nhanh, ít VRAM, nên thử được nhiều cấu hình hơn trong hạn mức GPU mỗi tuần | Apache-2.0 |
| `huggingface/trl`, `huggingface/peft` | SFTTrainer; chỉ tính loss trên phần trả lời của assistant | Mô hình học cách chọn tool và điền tham số, không học thuộc schema | Apache-2.0 |
| `hiyouga/LLaMA-Factory` | Dự phòng khi Unsloth lỗi; có sẵn định dạng dữ liệu gọi tool | Không bị kẹt nếu một công cụ hỏng | Apache-2.0 |
| `vllm-project/vllm` | Chạy đánh giá local bằng đúng engine lúc nộp; structured outputs (xgrammar) ép đầu ra theo JSON schema | Giảm lời gọi sai schema, vốn bị từ chối và tính là lời gọi sai | Apache-2.0 |
|  | Định dạng prompt gọi tool chuẩn của Qwen | Fine-tune đúng định dạng mô hình đã quen thì học nhanh hơn | Apache-2.0 |
| `argilla-io/distilabel` | Pipeline sinh dữ liệu tổng hợp bằng LLM lớn (chỉ lúc phát triển) | Có thêm mẫu cho các app chưa thấy, bằng app giả tự nghĩ ra; không dùng mẫu public test (luật 4, mục 0) | Apache-2.0 |
| `ShishirPatil/gorilla` (BFCL) | Cách chấm và dữ liệu gọi hàm tham khảo | Kiểm tra mô hình trên tool lạ trước khi gặp private test | Apache-2.0 |

Dataset gọi hàm tiếng Anh để trộn thêm khi SFT (xLAM, Glaive, ToolACE) đã liệt kê ở mục 10.

### C · Platform — Nguyễn Minh Trí

| Repo | Dùng để | Giúp điểm cao hơn ở đâu | Giấy phép |
| --- | --- | --- | --- |
| `zaic_tools` (có sẵn trong gói dữ liệu) | ToolEnv và `utils.canon` để dựng bộ chấm local | Bộ chấm giống BTC thì mọi thay đổi của Huy và Phong đều đo được chính xác | Gói của BTC, không sửa |
| `vllm-project/vllm` | Phục vụ mô hình trong Docker, temperature 0 | Chạy nhanh và cho cùng kết quả mỗi lần | Apache-2.0 |
| `wandb/wandb` | Ghi lại mỗi lần train và mỗi lần nộp: cấu hình, điểm local, điểm public | So sánh các lần thử, không lặp lại thử nghiệm đã hỏng | MIT (chỉ dùng lúc phát triển) |
| `pytest-dev/pytest` | Test script chạy và kiểm tra hai lần chạy ra cùng hash | Không mất điểm vì lỗi vặt lúc đóng gói | MIT |

### Bổ sung sau khi research (26/10)

Năm mục đáng thêm nhất, kèm một cái nên tránh. Giấy phép đã tra trên trang chính thức hoặc bài báo, nhưng vẫn cần mở model card kiểm tra lại.

| Người | Repo / tính năng | Vì sao đáng thử | Lưu ý |
| --- | --- | --- | --- |
| Huy (A) | `QwenLM/Qwen3-ASR` (bản 0.6B và 1.7B) | Mô hình ASR mới ra đầu 2026, hỗ trợ tiếng Việt, Apache-2.0. Nên đưa vào vòng so WER cùng PhoWhisper và whisper-large-v3-turbo | Tổng tham số phải dưới 6B: bản 1.7B thực tế có 2,04B tham số (Huy đếm; HF ghi 2,35B), cộng Qwen3-4B (4,02B) là trên 6B nên không dùng được; bản 0.6B hợp lệ. Huy đo 29/10: Qwen3-ASR-0.6B gốc WER 34,5%, kém PhoWhisper-medium gốc (28,7%) và medium + LoRA (13,3%) |
| Phong (B) | Dataset `Team-ACE/ToolACE` | Dữ liệu gọi tool nhiều lượt, hơn 26.000 API khác nhau, Apache-2.0. Giúp mô hình quen đọc schema lạ | Tiếng Anh; trộn tỉ lệ nhỏ với dữ liệu train tiếng Việt |
| Phong (B) | Kỹ thuật “function masking” của Hammer (bài arXiv 2410.04587) | Khi train, đổi tên tool và tham số thành tên ngẫu nhiên để mô hình phải đọc mô tả thay vì nhớ tên. Hợp với 11 app mới ở public test | Chỉ lấy ý tưởng, tự cài vào bước tạo dữ liệu; không cần dùng model Hammer |
| Trí (C) | vLLM batch invariance (`VLLM_BATCH_INVARIANT=1`) | Kết quả không phụ thuộc cách gom batch, nên hai lần chạy ra cùng hash | Tài liệu các bản vLLM ghi yêu cầu GPU khác nhau (compute capability 8.0 hoặc 9.0); A30 là 8.0, T4 không hỗ trợ. Phải thử trên GPU thuê ở giai đoạn 3 |
| Trí (C) | Chế độ offline: `HF_HUB_OFFLINE=1` + trỏ `--model` vào thư mục cục bộ trong image | Image chạy được với `--network none` | Kiểm tra thư mục có đủ file tokenizer và config trước khi đóng gói |

**Nên tránh:** `Salesforce/xLAM-2-3b-fc-r` và dataset `APIGen-MT-5k`. Đây là mô hình nhỏ gọi tool tốt nhất trong một nghiên cứu năm 2025, nhỉnh hơn Qwen3-4B khoảng 4 điểm, nhưng theo hiểu biết của mình dòng xLAM-2 dùng giấy phép phi thương mại, không phải OSI. Hãy kiểm tra model card; nếu đúng là phi thương mại thì không dùng.

**Đã xem nhưng chưa thêm:**

- **ChunkFormer** (ASR tiếng Việt): một nghiên cứu năm 2026 cho thấy ít lỗi hơn PhoWhisper-small, nhưng gói Python ghi giấy phép CC-BY-4.0 (không phải OSI) và chưa rõ giấy phép của mô hình. Chỉ dùng nếu xác minh được giấy phép OSI.
- **Chuẩn hóa số, tiền, giờ cho transcript:** chưa có thư viện mở làm đúng chiều đội cần (“năm trăm nghìn” → 500000). VietNormalizer chỉ làm chiều ngược lại, có thể tham khảo luật. Huy tự viết bộ luật nhỏ, kiểm tra bằng audio train.

**Nguồn tra cứu:** [Qwen3-ASR tech report](https://arxiv.org/abs/2601.21337v2) · [ToolACE dataset](https://huggingface.co/datasets/Team-ACE/ToolACE/tree/main) · [Hammer — function masking](https://arxiv.org/pdf/2410.04587) · [TinyLLM — so sánh xLAM-2 và Qwen3-4B](https://arxiv.org/pdf/2511.22138) · [APIGen-MT](https://proceedings.neurips.cc/paper_files/paper/2025/hash/5e3661f7fe4c8ac5652d62eb3d3c96ea-Abstract-Datasets_and_Benchmarks_Track.html) · [vLLM batch invariance](https://docs.vllm.ai/en/stable/features/batch_invariance/) · [vLLM chạy offline](https://discuss.vllm.ai/t/setting-up-vllm-in-an-airgapped-environment/916) · [Vietnamese ASR: A Revisit](https://aclanthology.org/2026.findings-eacl.345.pdf) · [VietNormalizer](https://arxiv.org/pdf/2603.04145)

### Cài đặt tự động: `pyproject.toml`, `setup.sh` và `CLAUDE.md`

Ba file này đặt ở gốc repo của đội. Mỗi người chỉ chạy **một lệnh** trên máy mình; sau đó chat với Claude Code bình thường, không phải cài hay gọi mô hình lại:

| Người | Lệnh |
| --- | --- |
| Huy (A) | `bash setup.sh asr` |
| Phong (B) | `bash setup.sh agent` |
| Trí (C) | `bash setup.sh infer` |

Script làm bốn việc: cài `uv`; cài đúng thư viện của vai theo phiên bản khóa trong `uv.lock`; tải sẵn mô hình vào cache Hugging Face (Qwen3-4B khoảng 8 GB, nên cần đủ ổ đĩa); thêm Context7 cho Claude Code. File `CLAUDE.md` được Claude Code tự đọc ở đầu mỗi phiên, nên Claude luôn biết dự án dùng thư viện, mô hình và luật thi nào mà bạn không phải nhắc.

**1. `pyproject.toml`** — khai báo thư viện theo vai. Đã chạy thử `uv lock` ngày 26/10: giải được 321 gói (vLLM 0.32.0, Unsloth 2026.10.8, torch 2.13.0). Sau khi tạo repo, chạy `uv lock` một lần và commit `uv.lock` để cả đội và Docker dùng cùng phiên bản. Ngày 28/10, torch, torchvision, torchaudio, torchcodec và vLLM chuyển sang bản CUDA 12.9 (khối `[tool.uv.sources]`); khối dưới đây là bản ban đầu, bản mới nhất nằm trong repo.

```toml
[project]
name = "lifemate"
version = "0.1.0"
description = "Zalo AI Challenge 2026 - LifeMate"
requires-python = ">=3.11,<3.13"
dependencies = [
  "numpy",
  "soundfile",
]

[project.optional-dependencies]
# Chạy trong Docker lúc nộp bài (Trí đóng gói)
infer = [
  "vllm",
  "faster-whisper",
  "ctranslate2",
  "transformers",
]
# Huy: fine-tune và đánh giá ASR
asr = [
  "transformers",
  "datasets",
  "peft",
  "accelerate",
  "librosa",
  "audiomentations",
  "jiwer",
  "faster-whisper",
  # "qwen-asr",  # gói pip của Qwen3-ASR: kiểm tra tên trong README của repo
]
# Phong: LoRA cho Qwen3-4B
agent = [
  "unsloth>=2026.1",
  "transformers",
  "datasets",
  "peft",
  "trl",
  "accelerate",
  "bitsandbytes",
  "qwen-agent",
  "distilabel",
]
# Cả đội: công cụ phát triển, không đưa vào Docker
dev = [
  "pytest",
  "wandb",
  "nvitop",
  "kaggle",
  "huggingface_hub",
  "ipykernel",
]

[tool.uv]
# unsloth và vllm kéo theo phiên bản thư viện khác nhau: không cài chung một môi trường
conflicts = [
  [{ extra = "agent" }, { extra = "infer" }],
]
```

**2. `setup.sh`** — cài tự động theo vai.

```bash
#!/usr/bin/env bash
# Cài môi trường LifeMate theo vai trò. Dùng: bash setup.sh asr|agent|infer
set -euo pipefail
ROLE="${1:?Chọn vai: asr (Huy) | agent (Phong) | infer (Trí)}"
case "$ROLE" in asr|agent|infer) ;; *) echo "Vai không hợp lệ: $ROLE"; exit 1 ;; esac

# 1. Cài uv nếu máy chưa có
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. Thư viện Python theo vai, đúng phiên bản trong uv.lock (uv tự tải Python 3.11 nếu cần)
uv sync --extra "$ROLE" --extra dev

# 3. Tải sẵn mô hình vào cache Hugging Face để lúc làm việc không phải chờ tải
case "$ROLE" in
  asr)   MODELS="vinai/PhoWhisper-medium openai/whisper-large-v3-turbo" ;;
  agent) MODELS="Qwen/Qwen3-4B-Instruct-2507" ;;
  infer) MODELS="Qwen/Qwen3-4B-Instruct-2507 vinai/PhoWhisper-medium" ;;
esac
for m in $MODELS; do uv run hf download "$m"; done

# 4. Context7 cho Claude Code (cần Node.js; đã thêm rồi thì bỏ qua)
if command -v claude >/dev/null; then
  claude mcp add context7 -- npx -y @upstash/context7-mcp || true
fi

echo "Xong. Làm tay một lần: uv run hf auth login | đặt ~/.kaggle/kaggle.json | gh auth login"
```

**3. `CLAUDE.md`** — Claude Code tự đọc mỗi phiên.

```markdown
# LifeMate — Zalo AI Challenge 2026

## Luật thi bắt buộc (vi phạm có thể khiến cả đội bị loại hoặc mất điểm)
Nếu một yêu cầu có thể vi phạm điều nào dưới đây, dừng lại và cảnh báo trước khi viết hay chạy code.
1. Code suy luận không đọc, chép hay phân tích file nào trong `<split>_environment/` (kể cả `state.json`). Dữ liệu app chỉ lấy qua tool của zaic_tools: chỉ dùng `env.call`, `env.validate`, `env.get_tool_calls`, `env.get_state_hash`; không gọi `env.get_state()` và không đọc thuộc tính nội bộ của env. Code chấm điểm trên train nằm riêng trong `analysis/` và không được import vào code suy luận.
2. Mỗi mẫu đúng một ToolEnv. Code suy luận không tạo ToolEnv thứ hai, không dùng Simulator/Executor/replay để chạy thử trước.
3. `tool_calls` trong file nộp = nguyên `env.get_tool_calls()`, `state_hash` = `env.get_state_hash()`. Không thêm, bớt, sửa hay sắp xếp lại (BTC chấm bằng cách replay `tool_calls`). Luật lọc phải chặn trước khi gọi `env.call`. `env.validate` dùng thoải mái (không chạy, không ghi log).
4. Không dùng mẫu public/private test (audio, transcript, context, lịch sử, kết quả tool) để train hay tinh chỉnh, kể cả nhãn giả. Không sửa tay đáp án hay viết luật riêng cho từng mẫu test.
5. Không gọi API hay Internet khi suy luận; Docker phải chạy với `--network none`. LLM/TTS bên ngoài chỉ dùng sinh dữ liệu lúc phát triển.
6. Chỉ dùng thư viện và mô hình giấy phép OSI, công bố trước 26/10/2026; LLM dưới 5B, cả hệ dưới 6B tham số.
7. Không sửa zaic_tools. Luôn nạp zaic_tools từ thư mục của split đang chạy (`<split>/zaic_tools`), không cài bằng pip.
8. Không đăng dữ liệu hay code lên nơi công khai; repo, HF, Kaggle đều private; không commit `data/` hay `*_environment/`.
9. Mỗi mẫu phải xong trong 30 giây; quá giờ hoặc lỗi là 0 điểm. Bọc từng mẫu trong try/except, giới hạn thời gian (dừng vòng lặp agent ở ~25 giây), luôn ghi đủ một dòng cho mỗi mẫu bằng `env.get_tool_calls()` và `env.get_state_hash()` tại lúc dừng.
10. Tất định: cố định seed Python/NumPy/PyTorch, greedy (temperature 0) cho cả LLM và ASR; Whisper chỉ truyền `temperature=0` (không dùng dãy fallback). vLLM `max_model_len=16384` (luật: ngữ cảnh LLM tối đa 16.384 token).
11. Không gán cứng tên split hay đường dẫn: BTC gắn thư mục private test vào `/data`, lấy kết quả ở `result/submission.jsonl`. Tự nhận split từ `*_tools_catalog.json`; `ToolEnv` cần `<root>/<split>/<split>_environment/<id>/state.json`.

## Môi trường
- Môi trường quản lý bằng uv. Chạy Python bằng `uv run ...`; thêm thư viện bằng `uv add` rồi commit `uv.lock`.
- Extras: `asr` (Huy, Speech), `agent` (Phong, Agent), `infer` (Docker, Trí), `dev` (cả đội). `agent` và `infer` không cài chung.
- Mô hình đã tải sẵn trong cache Hugging Face: Qwen/Qwen3-4B-Instruct-2507 (LLM), vinai/PhoWhisper-medium và openai/whisper-large-v3-turbo (ASR). Không tải lại.
- Tra tài liệu vLLM, Unsloth, Transformers bằng Context7 trước khi viết code dùng chúng.
```

**Thành viên dùng công cụ AI khác?** Codex, Cursor và nhiều công cụ khác tự đọc file `AGENTS.md` thay vì `CLAUDE.md`. Chép cùng nội dung thành `AGENTS.md` ở gốc repo để công cụ nào cũng thấy luật thi. AI dạng chat không đọc được repo thì dán mục 0 vào đầu cuộc trò chuyện.

**Lưu ý về `zaic_tools`:** bản trong `public_test/` khác bản trong `train/` — có thêm file cho 11 app mới và `utils.py` cũng khác. Private test chắc chắn cũng kèm bản riêng. Vì vậy code phải nạp `zaic_tools` từ thư mục của split đang chạy (thêm thư mục split vào `sys.path`), không cài cố định một bản vào Docker.

**Trên Kaggle:** notebook không dùng uv được thuận tiện, nên chạy `pip install -e ".[agent]"` (Phong) hoặc `pip install -e ".[asr]"` (Huy) trong ô đầu tiên sau khi clone repo.

### Công cụ chung cho cả đội (cài trên máy cá nhân)

| Công cụ | Giúp được gì | Cài đặt |
| --- | --- | --- |
| Context7 MCP (`upstash/context7`) | Tra tài liệu mới nhất của vLLM, Unsloth, Transformers khi viết code | `claude mcp add context7 -- npx -y @upstash/context7-mcp` |
| Hugging Face MCP server | Tìm mô hình/dataset, đọc model card, kiểm tra giấy phép | Thêm theo hướng dẫn tại huggingface.co/mcp |
| Kaggle CLI (`Kaggle/kaggle-api`) | Đẩy notebook/dataset lên Kaggle, lấy kết quả về từ terminal | `pip install kaggle` + file `~/.kaggle/kaggle.json` |
| Hugging Face CLI (`huggingface_hub`) | Tải/đẩy mô hình, checkpoint | `pip install -U huggingface_hub` rồi `hf auth login` |
| GitHub CLI (`cli/cli`) | Tạo repo private, PR, issue | `gh auth login` |
| `uv` (`astral-sh/uv`) | Tạo môi trường Python nhanh, khóa phiên bản cho Docker | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| `nvitop` (`XuehaiPan/nvitop`) | Theo dõi GPU khi đo thời gian | `pip install nvitop` |

Máy hiện tại (WSL2) có GPU RTX 5070 Laptop 8 GB, Docker Desktop và 32 nhân CPU, nhưng WSL chỉ được cấp 7 GB RAM. 8 GB VRAM đủ để chạy ASR và LLM 4B bản lượng tử hóa 4-bit khi debug, nhưng không đủ để đo thời gian giống máy A30 24 GB. Nên tăng RAM cho WSL trong `.wslconfig` (`máy có 15,3 GB RAM nên đặt memory=11GB, swap=8GB`).

## 12. Bức tranh toàn cảnh theo phương pháp Feynman

Phương pháp Feynman có bốn bước: giải thích bằng lời đơn giản nhất, dùng hình ảnh đời thường, tìm chỗ mình còn hiểu sai, rồi tóm lại thật gọn. Phần này chia bốn bước đó thành bảy mục nhỏ. Nếu đọc xong mà bạn không giảng lại được cho người khác, hãy quay lại đúng đoạn bị vấp.

### Bước 1 — Nói như với một học sinh lớp 6

Zalo muốn có một “trợ lý biết làm việc” chứ không chỉ biết trò chuyện. Trong đề **LifeMate** mà đội chọn, bạn *nói* một câu và trợ lý phải tự bấm đúng các nút trong điện thoại để việc đó xảy ra.

Ban tổ chức không chấm trợ lý *nói hay* hay không. Họ chỉ xem nó *làm đúng* hay không.

### Bước 2 — Hình ảnh đời thường

**LifeMate giống một quản gia mới đến làm việc.** Chủ nhà nói: *“Tôi sắp về, bật điều hòa phòng khách 26 độ và gọi xe đón tôi.”* Quản gia giỏi sẽ làm bốn việc:

1. **Nghe rõ** câu nói (đây là ASR — đổi giọng nói thành chữ).
2. **Nhìn quanh nhà** để biết cái điều hòa phòng khách tên là gì (gọi tool *đọc*: `smart_home.get_status`).
3. **Ra tay** đúng chỗ: chỉnh điều hòa, đặt xe (gọi tool *ghi*: `climate_set`, `ride.book`).
4. Biết **hỏi lại** khi thiếu thông tin (*“Đặt xe đi đâu ạ?”* = `sys.ask_missing_info`) và biết **từ chối** khi trong nhà không có thiết bị làm được việc đó (trả về danh sách rỗng).

“Ngôi nhà” ở đây là mô phỏng: thư viện `zaic_tools` giả lập hàng chục app (đèn, ngân hàng, danh bạ, lịch…). Mỗi câu hỏi là một ngôi nhà riêng, và quản gia chỉ được vào nhà **một lần** — không được làm hỏng rồi quay lại từ đầu.

### Bước 3 — Cuộc thi chạy ra sao

Hãy hình dung một kỳ thi nấu ăn:

1. **Luyện tập (26/10 → 16/11):** BTC đưa sách công thức có đáp án (train) và đề thi thử không đáp án (public test). Mỗi ngày được nộp 5 đĩa thử để xem điểm trên bảng công khai.
2. **Nộp “cả cái bếp” (16/11):** không nộp món ăn mà nộp nguyên căn bếp đóng hộp — Docker image chứa code và mô hình. Từ giờ này không được sửa bếp nữa.
3. **Thi thật (20/11 → 23/11):** BTC mới đưa đề thật (private test). Đội dùng đúng căn bếp đã nộp để nấu và nộp kết quả.
4. **Giám khảo nấu lại:** BTC tự chạy căn bếp của đội, không có Internet, trên máy của họ. Nếu món khác với món đội nộp, điểm của giám khảo là điểm cuối. Vì vậy mọi thứ phải tất định: cùng đầu vào thì luôn ra cùng kết quả.

### Bước 4 — Điểm LifeMate tính bằng một ví dụ có số

Với câu *“bật điều hòa 26 độ và gọi xe”*, đáp án có 3 lời gọi: `get_status`, `climate_set`, `ride.book` (|G| = 3).

- **Trường hợp 1 — làm đúng, gọi thừa một lần đọc:** agent gọi `get_status` hai lần rồi hai lệnh còn lại. Trạng thái cuối đúng nên hash khớp. M = 3 khớp, U = 1 thừa. P = 3/4 = 0,75, R = 3/3 = 1. Score = 2 × 0,75 × 1 / 1,75 ≈ **0,86**.
- **Trường hợp 2 — quên đặt xe:** app đặt xe không đổi, nên trạng thái cuối sai và hash không khớp. Score = **0**, dù hai lệnh đầu đúng.
- **Trường hợp 3 — làm đúng nhưng một lệnh sai định dạng bị từ chối rồi gọi lại đúng:** hash khớp, nhưng lệnh bị từ chối vẫn nằm trong log, tính là U = 1. Score ≈ **0,86**.

Bài học: (1) trạng thái cuối đúng là điều kiện sống còn; (2) mỗi lời gọi thừa hoặc bị từ chối đều làm tụt điểm. Vì vậy luôn gọi `env.validate()` trước `env.call()` — `validate` không bị ghi vào log (đã kiểm tra trong `zaic_tools/executor.py`).

### Bước 5 — Bên trong giải pháp: Tai → Não → Tay

| Bộ phận | Công nghệ | Ai phụ trách | Hay sai ở đâu |
| --- | --- | --- | --- |
| **Tai** | Mô hình ASR (họ Whisper tiếng Việt), \~0,8B tham số | A | Tên người, con số, giọng vùng miền |
| **Não** | LLM \~4B tham số, đọc schema tool trong prompt và quyết định gọi gì | B | Chọn sai tool, thiếu bước, sai định dạng ngày giờ |
| **Tay** | Vòng lặp: LLM đề xuất → `validate` → `call` → đưa kết quả lại cho LLM | B, C | Gọi thừa, lặp vô hạn, quá 30 giây |
| **Căn bếp** | Docker + vLLM, chạy offline trên 1 GPU A30 | C | Thiếu trọng số trong image, kết quả không tất định |

### Bước 6 — Những chỗ dễ hiểu sai

- **“State hash là gì?”** Là “vân tay” của toàn bộ dữ liệu app sau khi agent làm xong. Hai ngôi nhà giống hệt nhau thì vân tay giống nhau. Chỉ cần một bóng đèn khác là vân tay khác.
- **“Trường tự do (fuzzy) là gì?”** Là ô chữ như nội dung tin nhắn. Nó không ảnh hưởng hash và chỉ cần giống đáp án trên 60% số từ. Các tham số khác (ID, số tiền, giờ) phải đúng tuyệt đối.
- **“Có được đọc `state.json` để biết ID không?”** Không. Agent chỉ được nhìn qua tool. Đọc file là gian lận và bị loại.
- **“Public test có app mà train không có thì sao?”** Đúng vậy: 11 app mới. Agent phải học *cách đọc hướng dẫn sử dụng* (schema), không học thuộc từng app. Private test gần như chắc chắn cũng có app mới.
- **“Mô hình càng to càng tốt?”** Không được: LLM phải dưới 5B và cả hệ dưới 6B tham số. Chất lượng đến từ dữ liệu fine-tune và vòng lặp kiểm tra, không từ kích thước.
- **“Public leaderboard cao là thắng?”** Không. Giải thưởng chỉ tính theo private test. Tối ưu quá tay cho public dễ bị tụt điểm khi gặp đề thật.

### Bước 7 — Tóm lại trong ba câu

1. LifeMate = nghe câu nói tiếng Việt rồi bấm đúng nút trong một ngôi nhà giả lập, chỉ được làm một lần.
2. Điểm = ngôi nhà cuối cùng phải giống hệt đáp án, sau đó càng ít lệnh thừa càng cao điểm.
3. Đội thắng là đội có “tai” nghe chuẩn, “não” đọc được app lạ, và “căn bếp” chạy offline, đúng giờ, lần nào cũng ra cùng một kết quả.

## 13. Điểm bổ sung từ tài liệu trong gói dữ liệu

Các điểm dưới đây không có trên trang đề. Chúng lấy từ `README.md` của gói, `zaic_tools/README.md`, mã nguồn `zaic_tools/utils.py` và `executor.py`, catalog tool và nhãn train. Điểm quan trọng nhất: một ID sai vẫn qua được `validate`, chạy “thành công” mà không đổi gì và vẫn bị tính là lời gọi thừa.

### 13.1 State hash được tính thế nào (`utils.canon`)

| Quy tắc | Hệ quả cho agent |
| --- | --- |
| Bỏ `_meta` và các app thông tin `weather`, `gold_price`, `fuel_price` | Mẫu chỉ đọc thông tin thì hash gần như luôn khớp; điểm phụ thuộc vào việc gọi đúng tool đọc |
| Bỏ các trường văn bản tự do: `address`, `body`, `content`, `dropoff`, `label`, `location`, `name`, `note`, `pickup`, `subject`, `text`, `title` | Nội dung tin nhắn, địa chỉ đón/trả, tiêu đề không làm hỏng hash; chúng chỉ cần token-F1 > 0,6 so với đáp án |
| Chuỗi được chuyển chữ thường, gộp khoảng trắng; `700 cm` = `700cm` | Không cần lo hoa/thường, nhưng ID, số, giờ phải đúng tuyệt đối |
| Danh sách các giá trị đơn được so như tập hợp (không xét thứ tự); danh sách đối tượng giữ thứ tự | Thứ tự các lệnh ghi tạo bản ghi mới có thể ảnh hưởng hash — làm đúng thứ tự người dùng nói |
| Hash = SHA-256 của JSON đã chuẩn hóa | Bộ chấm local chỉ cần gọi lại `state_hash` của gói, không tự viết lại |

### 13.2 Khi nào một lời gọi bị từ chối

Lời gọi chỉ bị từ chối (`{"ok": false}`, state không đổi) khi **sai schema**: tool không có trong catalog hoặc không thuộc app đã cài, thiếu tham số `required`, sai `type` / `enum` / `minimum` / `maximum` / `format` / `items`, hoặc thiếu cả nhóm `x-one-of`.

Các trường hợp sau **không** phải lỗi: ID không tồn tại, số dư không đủ, tìm không thấy. Tool vẫn chạy, trả `{"ok": true, "done": false, "message": ...}` hoặc danh sách rỗng, không đổi state, nhưng **vẫn nằm trong log**. Vì vậy:

- `validate` chỉ bắt lỗi định dạng, không bắt lỗi ID. ID phải lấy từ kết quả của tool đọc (`get_status`, `search`, `list_*`) hoặc từ lịch sử, không được đoán.
- Khi agent thấy `"done": false`, nó cần tự điều chỉnh (hoặc hỏi lại), vì lệnh đó đã bị tính là U.

### 13.3 `sys.ask_missing_info`

- Luôn có sẵn dù không nằm trong `installed_apps`; không đổi state, chỉ trả `{"ok": true, "waiting_for_user": true}`.
- Tham số bắt buộc: `tool_name` dạng `app.tool` và `params` là danh sách tên tham số bắt buộc còn thiếu, đúng tên trong schema. Vì đây là tham số không-fuzzy, `tool_name` và `params` phải khớp tuyệt đối với đáp án.
- Trong 217 lần xuất hiện ở train, chỉ 60 lần là lời gọi đầu tiên; phần lớn đứng **sau** 1–5 lời gọi khác và luôn là lời gọi cuối cùng. Ví dụ *“Ờ à, gọi cho Lan nhé.”* → `contacts.search("Lan")` → `sys.ask_missing_info(tool_name="phone.call", params=["contact_id"])` (danh bạ có nhiều người tên Lan nên chưa biết gọi ai).
- Một yêu cầu ghép có thể làm xong phần đủ thông tin rồi mới hỏi phần thiếu: *“Đặt báo thức 6 rưỡi sáng mai với gọi cho Minh”* → `alarm.create` → `contacts.search` → `sys.ask_missing_info`.

### 13.4 Ba kiểu mẫu có đáp án rỗng (111 mẫu train)

| Kiểu | Ví dụ trong train |
| --- | --- |
| Không có app nào làm được | *“Giúp tôi đặt phòng khách sạn ở Đà Lạt”* khi chỉ cài smart\_home, alarm, weather |
| Người dùng tự hủy giữa câu | *“Tắt đèn phòng làm việc đi à thôi khỏi, không cần.”* |
| Câu phủ định, giữ nguyên | *“Em ơi, đừng tắt đèn bếp nhé, cứ để đó.”* |

Với cả ba kiểu, chỉ cần gọi một tool đọc thừa là mẫu mất trọn 1 điểm.

### 13.5 Dùng lại lịch sử hội thoại

- File audio: `audio/<id>/<id>.wav` là yêu cầu cuối (được chấm); `<id>_u1.wav`, `<id>_u2.wav`… là các lượt người dùng trong `history`.
- Lượt `assistant` trong `history` có sẵn `text`, `tool_calls`, `tool_results`, và các thao tác này đã được áp vào `state.json`. Chỉ hành vi ở yêu cầu cuối được chấm.
- Đáp án train tận dụng ID đã có trong lịch sử, không đọc lại. Ví dụ: lượt trước đã `alarm.list` ra `alm_01` (06:15), lượt sau *“Xóa cái sớm nhất giúp tôi nhé”* → gọi thẳng `alarm.delete(alarm_id="alm_01")`. Prompt của agent phải chứa `tool_results` của lịch sử (nén gọn nếu dài).

### 13.6 Các chi tiết kỹ thuật khác

- `context` còn có `location` (`lat`, `lng`) và `user_profile` gồm `name`, `home_address`, `work_address`, `city`.
- Trong `<split>.jsonl`, `installed_apps` chỉ ghi **tên** tool (ví dụ `{"weather": {"tools": ["weather.get_current", "weather.get_forecast"]}}`); schema đầy đủ phải tra trong `<split>_tools_catalog.json`.
- Ngày giờ trong tham số dùng ISO 8601 có múi giờ, ví dụ `"2026-11-11T05:30:00+07:00"`; ngày đơn dạng `"2026-11-28"`. “Mai”, “tối nay” tính từ `context.current_time`.
- Mỗi split có bản `zaic_tools` riêng: bản public test có thêm module hỗ trợ `_geo.py`, `_shop_match.py` và 11 app mới. Private test sẽ đi kèm bản khác nữa, nên code không được phụ thuộc vào danh sách app cố định.
- Không sửa gói `zaic_tools` hay `*_environment/`: server luôn dùng bản gốc. Thư viện cần Python 3.10+, không cần thư viện ngoài.
- Lệnh hữu ích (chạy từ thư mục gói dữ liệu với `PYTHONPATH=public_test`): `python -m zaic_tools --split public_test --root . --apps` (liệt kê app/tool); `--id public_0001 --tool smart_home.get_status --args '{}'` (gọi thử một tool; chỉ làm trên mẫu train, không thăm dò dữ liệu mẫu public test bằng tay); `--validate submission.jsonl` (kiểm schema cả file nộp).
- README của `zaic_tools` ghi: BTC chấm bằng cách **replay** `tool_calls` trong file nộp trên `state.json` ban đầu bằng đúng gói này, rồi so state với đáp án và tính F1 trên call. Vì vậy danh sách `tool_calls` nộp lên phải tái tạo đúng state; `state_hash` đội tự tính chỉ để đối chiếu. `env.get_state()` có trong gói nhưng chỉ dùng để debug và chấm trên train, không dùng trong code suy luận (luật 1, mục 0).
- `sample_submission.jsonl` thật có 3 dòng `public_0039`, `public_0003`, `public_0002`. Trang đề ghi `public_0001` cho dòng `ask_missing_info`, nhưng file thật là `public_0003`.
- README nhắc lại: bộ dữ liệu chỉ dành cho đội đã đăng ký, không được chia sẻ hay phát tán.

## 14. Đề xuất cải thiện thêm (26/10)

Năm đề xuất dưới đây chưa có ở các mục trước, xếp theo thứ tự lợi nhiều mà tốn ít công trước. Đề xuất nào cũng chỉ được giữ khi điểm validation tăng thật. Checklist tương ứng đã thêm vào giai đoạn 2 ở mục 9.

| # | Đề xuất | Người làm | Công sức |
| --- | --- | --- | --- |
| 1 | Kiểm tra lời gọi trước khi chạy bằng `env.validate` | Phong | Thấp |
| 2 | Luật chặn lời gọi rút từ dữ liệu train | Phong viết, Trí đo | Thấp |
| 3 | Sửa lỗi theo số điểm bị mất | Trí | Thấp |
| 4 | Gợi ý từ vựng cho ASR | Huy | Trung bình |
| 5 | Bảng đối chiếu điểm local và điểm public | Trí | Thấp |

### 14.1 Kiểm tra lời gọi trước khi chạy bằng `env.validate`

Mã nguồn `zaic_tools/validate.py` ghi rõ đội thi được kiểm tra trước khi chạy, bằng đúng hàm mà executor và bộ chấm dùng, và lệnh kiểm tra không bị ghi log:

```python
env.validate("sms.send", {"content": "hi"})  # -> {"ok": False, "error": "..."}
```

- **Cách làm:** trước mỗi lời gọi, chạy `env.validate(tên_tool, tham_số)`. Báo lỗi thì đưa thông báo lỗi cho LLM sửa một lần; vẫn lỗi thì bỏ lời gọi đó.
- **Vì sao:** lời gọi bị từ chối vẫn tính vào U và kéo điểm xuống. Gọi tool của app không được cài trong mẫu cũng là lỗi schema.
- **Giới hạn:** hàm này chỉ bắt lỗi schema (thiếu tham số bắt buộc, sai kiểu, ngoài enum, sai định dạng ngày giờ, vượt min/max). ID không tồn tại không phải lỗi schema nên không bị bắt; vẫn phải đọc trước (list/search) đúng lúc.

### 14.2 Luật chặn lời gọi rút từ dữ liệu train

Các quy luật dưới đây đã đếm lại trên nhãn của 1.545 mẫu train:

- **Dừng vòng lặp agent ngay sau `sys.ask_missing_info`:** cả 217/217 lần nó xuất hiện đều là lời gọi cuối cùng.
- **Không gọi lại lệnh đọc khi lịch sử hội thoại đã có kết quả của nó:** với `smart_home.get_status` trước `light_set`, khi lịch sử đã có kết quả thì 0/11 mẫu gọi lại.
- **Chặn lệnh đọc trùng y hệt** (cùng tên, cùng tham số): trong train không có mẫu nào lặp lệnh đọc. **Không áp cho lệnh ghi:** 2 mẫu (train\_0922, train\_1447) có `loyalty.redeem` lặp y hệt vì người dùng đổi quà hai lần.

Bật từng luật một, chỉ giữ luật nào làm điểm validation tăng, và ghi kết quả vào bảng theo dõi.

**Quan trọng — chặn trước khi gọi, không xóa sau khi gọi.** Luật thi bắt mọi lời gọi đã chạy trên ToolEnv phải có mặt trong file nộp, và `env.get_tool_calls()` trả về đúng danh sách đó (kể cả lời gọi bị từ chối). Vì vậy ba luật trên phải nằm trong vòng lặp agent, quyết định **có gửi lời gọi vào ToolEnv hay không**. Tuyệt đối không gọi rồi mới xóa khỏi file nộp: làm vậy là vi phạm luật, và state hash cũng không còn khớp với danh sách lời gọi. `env.validate` thì dùng thoải mái vì nó không chạy gì và không ghi log.

### 14.3 Sửa lỗi theo số điểm bị mất

State hash sai thì **cả mẫu bị 0 điểm**; còn thiếu một lệnh đọc chỉ mất một phần F1 của mẫu đó. Khi xuất 20 mẫu sai mỗi tối, sắp xếp theo số điểm bị mất và ưu tiên lỗi ở **lệnh ghi** (pay, transfer, create…) trước, vì đó là thứ làm sai state.

### 14.4 Gợi ý từ vựng cho ASR

faster-whisper nhận thêm `hotwords` và `initial_prompt`. Đưa vào đó các từ có sẵn **trong input của mẫu**: tên app đã cài, tên người và địa điểm xuất hiện trong lịch sử hội thoại, các giá trị enum trong schema. ASR sẽ ít chép sai tên riêng hơn. Rủi ro: Whisper đôi khi lặp lại chính đoạn prompt vào transcript, nên chỉ giữ nếu WER trên train giảm thật.

### 14.5 Bảng đối chiếu điểm local và điểm public

Mỗi lần nộp public, ghi cả điểm local lẫn điểm public vào bảng theo dõi. Hai điểm tăng giảm cùng chiều thì bộ chấm local đáng tin và đội quyết định được mà không tốn lượt nộp. Lệch nhau thì sửa cách chia validation trước khi làm tiếp.

**Nếu dư thời gian trước G2:** Huy dùng TTS sinh audio cho các câu lệnh của app giả để ASR quen từ vựng mới. Luật thi cho dùng TTS để sinh dữ liệu lúc phát triển, miễn là không dùng khi suy luận.

## 15. Bài học từ Zalo AI Summit 2025 (20/12/2025)

ZAC 2025 cũng xét thời gian khi bằng điểm, và đội vô địch RoadBuddy chỉ hơn đội nhì 0,008 điểm, nên từng điểm và từng giây đều có giá trị. Zalo làm các sản phẩm AI, trong đó có trợ lý giọng nói Kiki, bằng mô hình nhỏ fine-tune trên dữ liệu do LLM lớn sinh rồi kiểm tra lại, đúng hướng đội đang đi. Tóm tắt từ video 3 giờ 30 phút của kênh Tinh tế: chép lời bằng PhoWhisper-medium và đọc slide từ khung hình, nên tên riêng chỉ nghe qua lời nói có thể sai chính tả.

### 15.1 Kết quả ZAC 2025

Năm 2025 có 1.060 đội đăng ký và chỉ 2 đề (trước đó là 3), cả hai đều là bài toán thực tế; có một đội học sinh THPT vào top 5.

| Đề | Bài toán và cách chấm | Đội thắng | Ghi chú |
| --- | --- | --- | --- |
| RoadBuddy | Video camera hành trình 5–15 giây (ngày/đêm, nắng/mưa) kèm câu hỏi trắc nghiệm theo luật giao thông Việt Nam; train/public/private khoảng 1.500/500/500 mẫu; chấm độ chính xác, bằng điểm thì xét thời gian | CtelAI 0,713 (2 kỹ sư CMC Telecom, làm khoảng 20 ngày; giải nhất 3.500 USD); BitterSweet 0,705 (nhì, 2.500 USD); top 5 còn baka-uit, AntcoAI, OpenHay | Baseline của BTC (Qwen3-VL-8B) được 48%; đội nhất và nhì cách nhau 0,008 |
| AeroEyes | Vòng loại 27/10–30/11: tìm vật thể trong video quay từ drone theo 3 ảnh mẫu, chấm IoU trung bình trên các khung hình, mô hình bị giới hạn số tham số và phải chạy trên Jetson của drone. Chung kết 08–12/12: bay thật, chấm thời gian tìm thấy (zoom giữ vật thể 1 giây) | AIO\_C3A; đồng giải nhì IUH\_Alers\_K16 và AEB | Đội dẫn vòng loại (Chuyên Lê Quý Đôn Gia Lai, IoU 0,722, gần gấp đôi đội thứ hai) không thắng: theo BTC, mô hình quá nhạy nên bay thật vài chục giây (hơn 1.000 khung hình) là nhận nhầm cỏ thành vật thể. Đội thắng chỉ đứng thứ 5 ở vòng loại (0,326) |

### 15.2 Giải pháp của top 5 RoadBuddy

Các đội top 5 đều dùng cùng một khung và hơn nhau ở phần cải tiến, theo slide của TS Nguyễn Trường Sơn:

- **Khung:** VLM nhận câu hỏi cùng các khung hình trích từ video rồi chọn đáp án.
- **Cải tiến:** phát hiện biển báo, đèn bằng YOLO rồi vẽ khung và ghi mô tả lên ảnh trước khi đưa vào VLM; chọn khung hình theo độ giống với câu hỏi (CLIP); nhận diện biển báo bằng embedding tra trong cơ sở dữ liệu, có đội dùng cả bộ biển báo của các năm trước.
- **Mô hình:** Qwen3-VL-4B fine-tune, Qwen3-VL-8B, YOLO, CLIP, mô hình embedding.
- **Tốc độ:** lượng tử hóa và chỉ dùng 3–10 khung hình; nhiều đội dò số khung hình tối ưu.
- **BTC nhận xét:** các đội dùng thành thạo mô hình mới ra được vài tuần; và “làm AI không chỉ là thu dữ liệu, train rồi tính độ chính xác là xong”, mà phải xem kết quả có dùng được ngoài thực tế không (TS Châu Thành Đức).

### 15.3 Zalo làm sản phẩm AI thế nào

LifeMate gần với sản phẩm có thật của Zalo: trợ lý giọng nói Kiki cho ô tô, Kiki Công dân số và tính năng chuyển giọng nói thành văn bản được giới thiệu là nhận được giọng các vùng miền. Hai bài của TS Châu Thành Đức và TS Nguyễn Trường Sơn (Zalo AI) nêu cách họ làm:

- **Mô hình nhỏ fine-tune:** phân loại ý định và trích xuất thông tin dùng mô hình khoảng 3B/7B, cho kết quả ngang mô hình 70B; mọi mô hình NLP trong Kiki Auto chỉ khoảng 0,1B tham số; mô hình nhỏ vẫn giữ khoảng 90–95% chất lượng mô hình lớn. Điều kiện là chọn đúng tác vụ vừa sức mô hình.
- **Dữ liệu bằng chưng cất:** LLM lớn sinh dữ liệu, LLM tự kiểm, người kiểm lại rồi mới đưa vào train; ngắn hạn dùng PEFT (LoRA) cho từng tác vụ.
- **Luật đi kèm mô hình:** “AI is not perfect”, nên luôn có một lớp luật để sửa nhanh các ca lỗi (hot-fix) và một bước kiểm tra trước khi trả kết quả.
- **Kiểm lại sau mọi thay đổi:** đổi một chữ trong prompt hay đổi phiên bản mô hình là kết quả có thể đổi, câu trước đúng có thể thành sai; bài test phải giống cách người dùng thật dùng.
- **Ít token đầu vào:** chọn đúng ngữ cảnh thay vì nhồi nhiều (context engineering), dùng ít ví dụ mẫu có chọn lọc, chỉ bật thinking hay vòng lặp agent khi thật sự cần.
- **Tối ưu suy luận (số của Zalo):** lượng tử hóa 8-bit giảm 2–4 lần bộ nhớ, gần như không mất chất lượng; speculative decoding giảm 1,5–2,5 lần độ trễ; FlashAttention nhanh 2–4 lần; prefix caching giảm 10–50 lần thời gian ra token đầu tiên.

### 15.4 Áp dụng cho LifeMate

Phần lớn bài học khớp với kế hoạch hiện tại; điểm mới là rà mô hình mới, tách WER theo giọng và thử speculative decoding.

| Bài học | Việc của đội | Ai |
| --- | --- | --- |
| Nhất và nhì RoadBuddy cách nhau 0,008; bằng điểm thì xét thời gian | Mỗi thay đổi đều chấm lại đủ 300 mẫu val và ghi vào `analysis/runs.csv`; chỉ tăng tốc sau khi đã chốt chất lượng (quy tắc 7, mục 7) | C |
| Đội dẫn vòng loại AeroEyes thua ngoài thực địa vì nhận nhầm | Với LifeMate, một lệnh ghi thừa hay sai làm lệch state hash và mẫu đó mất trọn điểm; private test có app mới, nên chọn thay đổi theo điểm phần unseen của val chứ không theo điểm public | B, C |
| Mô hình 3B/7B fine-tune ngang 70B ở phân loại ý định và trích xuất thông tin | Giữ Qwen3-4B, LoRA trên dữ liệu chưng cất: LLM lớn sinh hội thoại cho app giả, kiểm tự động bằng `env.validate` và chạy thử trên zaic\_tools, người xem ngẫu nhiên vài chục mẫu trước khi train | B |
| Chọn đúng ngữ cảnh thay vì nhồi nhiều | Chỉ đưa schema tool của app đã cài, nén mô tả; phần chung cố định ở đầu prompt để trúng prefix cache | B |
| Luôn có lớp luật hot-fix và bước kiểm tra | Đã có `env.validate` trước khi gọi (14.1) và luật chặn (14.2); thêm luật khi phân tích lỗi thấy một kiểu sai lặp lại | B |
| Zalo nhấn mạnh nhận được giọng vùng miền | Tách WER theo giọng thật và giọng tổng hợp, theo vùng miền nếu dữ liệu có nhãn; sinh audio bằng TTS thì dùng giọng cả 3 miền | A |
| Các đội top dùng ngay mô hình mới ra | Rà các mô hình ASR và LLM dưới 5B, giấy phép OSI, công bố trước 26/10/2026, xem có bản nào tốt hơn PhoWhisper-medium và Qwen3-4B-Instruct-2507 không | A, B |
| Speculative decoding giảm 1,5–2,5 lần độ trễ | Thử speculative decoding kiểu n-gram của vLLM (không cần thêm mô hình), chỉ giữ khi điểm val không đổi và nhanh hơn trên T4 | C |
| Đội RoadBuddy dùng thêm bộ biển báo các năm trước | Luật năm nay cho dùng dữ liệu công khai: xem các bộ tool-calling ở mục 11 (ToolACE, APIGen-MT) để trộn vào dữ liệu SFT | B |

Nguồn: [video Zalo AI Summit 2025 – Việt Nam trong kỷ nguyên AI hóa](https://www.youtube.com/watch?v=eiTLvqpStv4) (kênh Tinh tế) · [VietNamNet 22/12/2025: CtelAI của CMC Telecom vô địch RoadBuddy](https://vietnamnet.vn/zalo-ai-challenge-2025-ky-su-tre-cmc-telecom-gianh-quan-quan-roadbuddy-2474907.html)

## 16. Bài học từ các đội thắng Zalo AI Challenge 2018–2022

Sáu bài chia sẻ của các đội top (Trí gửi ngày 1/11) cùng một ý: chia dữ liệu đúng, dữ liệu sạch và nắm ràng buộc lúc chấm quan trọng hơn mô hình to. Một số mẹo của họ (pseudo-label, dò bảng điểm) trái luật năm nay nên không dùng.

| Bài học (đội, năm) | Việc của đội | Ai |
| --- | --- | --- |
| Chia train/val theo thực thể để không lộ (top 6 Liveness 2022: cùng diễn viên ở train, public và private; top 2 chia theo video; top 1 Hum to Song 2021 chia theo bài hát) | Đã giữ riêng 4 app và bỏ 38 mẫu bị lọt. Mới (1/11): train chỉ có 18 hồ sơ người dùng và cả 300 mẫu val dùng lại các hồ sơ đó, nên val chưa đo trường hợp người dùng mới | C |
| Che thứ mô hình dễ học thuộc (top 6 Liveness che mặt diễn viên khi train) | SFT v2: đổi ngẫu nhiên tên, địa chỉ trong `user_profile` cho một phần mẫu, như function masking đã làm với tên tool | B |
| Dữ liệu sạch quan trọng hơn mô hình to; nhãn nhiễu làm mô hình kém đi (top 1 Hum to Song 2021, top 5 Lyrics 2022) | Kiểm tra nhãn hỏi lại / làm luôn trong train có theo một quy tắc nhất quán không; có quy tắc thì viết thành luật trong agent (14.2) | B |
| Khai thác ví dụ khó (hard negative mining, top 1 Legal 2021) | SFT v2: lặp nhiều hơn các mẫu thuộc nhóm lỗi (hỏi hay làm, chọn ID theo điều kiện, tính giờ ở app mới) | B |
| Biết ràng buộc thời gian quá muộn; private test lớn hơn dự kiến (top 6 Liveness 2022, top 1 Hum to Song 2021) | Agent đã tự quản thời gian từng mẫu; buổi thuê GPU chạy thử mẫu dài nhất và chạy liền nhiều mẫu để xem có chậm dần không | C |
| Upload Docker lên Drive rất chậm (top 5 Lyrics 2022) | Đo kích thước image sau nén, bỏ gói thừa, thử upload Drive trước 10/11 | C |
| Nộp nhầm bản có mẹo thay vì bản trong Docker (top 5 Lyrics 2022) | Checklist nộp: tag commit, mã băm image và file, người thứ hai kiểm tra; không thêm mẹo phút chót | C |
| Bảng public không đáng tin; mẹo hậu xử lý làm tụt điểm (top 5 Lyrics 2022) | Chọn mô hình theo val, nhất là nhóm app chưa thấy, không theo public | Cả đội |
| fp16 cho nhanh (top 2 và top 6 Liveness 2022) | Đã dùng fp16 | — |
| Ensemble nhiều mô hình (top 2 và top 6 Liveness 2022, top 1 Legal 2021, top 1 Voice 2018) | Hai LLM vượt 6B. Hai ASR thì vừa (5,55B) nhưng ngày 1/11 thấy WER giảm không làm điểm cả pipeline tăng, nên ưu tiên thấp | A |

Không dùng vì trái luật 4: pseudo-label trên public test (top 6 Liveness), dò bảng điểm để suy ra đáp án public (top 2 Liveness), pretrain trên câu hỏi của public test (top 1 Legal), chỉnh augmentation theo audio của public test.

- [ ] Đổi ngẫu nhiên hồ sơ người dùng trong một phần dữ liệu SFT v2 (B)
- [ ] Kiểm tra độ nhất quán của nhãn hỏi lại / làm luôn trong train, viết luật nếu có quy tắc (B)
- [ ] Lặp nhiều hơn các mẫu khó trong SFT v2 (B)
- [ ] Đo kích thước image sau nén, bỏ gói thừa, thử upload Drive trước 10/11 (C)
- [ ] Checklist nộp bản cuối: tag commit, mã băm image và file, người thứ hai kiểm tra (C)

Nguồn: bài chia sẻ của các đội (Trí gửi) và repo [tiepvupsu/zalo\_voice](https://github.com/tiepvupsu/zalo_voice) · [vovanphuc/hum2song](https://github.com/vovanphuc/hum2song) · [CuongNN218/zalo\_ltr\_2021](https://github.com/CuongNN218/zalo_ltr_2021) · [VTCC-uTVM/Zalo-AI-Challenge-2022-Liveness-Detection](https://github.com/VTCC-uTVM/Zalo-AI-Challenge-2022-Liveness-Detection) · [littlebeanhp/ZAC2022-LightningConformer](https://github.com/littlebeanhp/ZAC2022-LightningConformer)

## 17. Buổi hỏi đáp với BTC (Zoom 15:00–16:30 ngày 3/11)

BTC xác nhận hạn nộp Docker là 23:59 ngày 16/11 và yêu cầu image chứa cả code train lẫn dữ liệu tự sinh; câu trả lời được lấy từ slide và bản nhận dạng giọng nói của video ghi lại (PhoWhisper, có thể sai vài từ).

| Chủ đề | BTC nói | Ảnh hưởng tới đội |
| --- | --- | --- |
| Mốc thời gian | Nộp Docker (link Drive công khai + checksum) tới 23:59 ngày 16/11, tối đa 2 lần, chấm bản cuối; khóa danh sách thành viên từ 0:00 ngày 16/11; private test (khoảng 700 mẫu) công bố 9:00 ngày 20/11, nộp kết quả tới 23:59 ngày 23/11; top 2 ngày 2/12, kết quả cuối 12/12 | Khớp kế hoạch (nộp 12/11, đệm tới 16/11) |
| Máy chấm | 1 A30 hoặc 1 RTX 5090, Xeon Gold 6442Y 16 nhân, RAM 64 GB; hoàn toàn offline | RTX 5090 nhanh hơn A30 nhiều; agent đo tốc độ trong warmup nên tự thích nghi |
| Nội dung image | Image phải chứa toàn bộ mã nguồn và tài liệu để tái tạo cả train lẫn suy luận, kèm checkpoint đã fine-tune và mọi dữ liệu đội tự sinh hay xử lý để train; không bắt buộc công khai checkpoint trên HF/GitHub | Phải thêm `training/`, `analysis/splits`, tài liệu và dữ liệu tự sinh (transcript chia đôi, danh sách mẫu lặp, câu TTS nếu dùng) vào image |
| Dữ liệu public test | Không dùng dưới bất kỳ hình thức nào để train, kể cả dùng schema trong `public_test_tools_catalog.json` hay `public_test/zaic_tools` để sinh dữ liệu tổng hợp | Đúng cách đội đang làm (luật 4) |
| Dữ liệu train | Được dùng trạng thái app của tập train (kể cả đọc `train_environment`) làm điểm xuất phát để sinh mẫu mới; được dùng mô hình lớn hoặc API bên ngoài để sinh dữ liệu hay chưng cất, miễn nộp dữ liệu và cách tạo | Mở ra hướng sinh mẫu cho app giả lập từ trạng thái train (chỉ lúc train; code suy luận vẫn không đọc `_environment`) |
| Giới hạn 30 giây | Tính từ lúc nhận input, gồm ASR cả audio lịch sử, tới lúc có kết quả; nạp mô hình và warmup một lần trước, không tính | Đúng cách `predict.py` tính giờ |
| Cách chấm | Lời gọi đọc và lời gọi thất bại đều tính vào F1; tham số tùy chọn đúng thì vẫn được điểm tối đa, sai giá trị thì sai; `sys.ask_missing_info` chấm theo tên tool và danh sách tham số, hỏi thừa hay thiếu đều bị trừ; gọi tiếp sau khi hỏi sẽ sinh thêm lời gọi | Lệnh đọc thừa và lệnh bị từ chối đều trừ điểm: giữ các luật chặn đọc trùng và dừng sau khi hỏi |
| Tham số | Tính mọi thành phần kể cả LoRA (nhiều LoRA thì cộng lại), MoE tính toàn bộ, lượng tử hóa vẫn tính theo số gốc | LoRA đã gộp nên cả hệ vẫn 4,786B |
| Tất định | LifeMate: seed cố định, greedy; chạy lại mà khác thì điểm là trung bình 5 lần | Đã kiểm 100/100 mẫu trùng hash |
| Giấy phép | Yêu cầu giấy phép OSI cho cả trọng số mô hình lẫn mã nguồn; tài nguyên khác phải xin phép bằng văn bản trước 16/11 | Hai mô hình gốc đạt (BSD-3, Apache-2.0) |
| Private test | `zaic_tools` của private test sẽ không còn `get_state` và các hàm tương tự, chỉ truy cập qua hàm của môi trường | Đội không dùng các hàm này |
| Thử Docker trước hạn | BTC đang dựng môi trường để các đội tự kiểm tra Docker trước hạn; hướng dẫn đóng gói công bố trong tuần | Đã mở ngày 10/11: tab Test Solution trên Portal, mỗi ngày 1 lượt, đóng 23:59 ngày 15/11 (mục 18) |

## 18. Thông báo của BTC ngày 10/11: Test Solution và trang FAQ

BTC mở tính năng Test Solution để đội chạy thử Docker image trong môi trường của BTC trước hạn nộp: mỗi ngày 1 lượt, đóng 23:59 ngày 15/11, checksum phải là MD5. Bảng đầu lấy từ email BTC gửi 11:11 ngày 10/11. Bảng thứ hai đọc từ mã giao diện công khai của challenge.zalo.ai ngày 10/11: chưa phải thông báo chính thức, BTC có thể đổi.

| Nội dung | BTC thông báo (email 10/11) | Ảnh hưởng tới đội |
| --- | --- | --- |
| Trang FAQ | BTC gom các câu hỏi thường gặp vào trang “Các câu hỏi thường gặp Zalo AI Challenge 2026” (link trong email) và cập nhật thường xuyên: thao tác trên website và giải đáp chuyên môn về đề | Trí đọc, chép các câu về Docker, máy chấm và giấy phép vào mục này; đọc lại trước khi gửi form |
| Test Solution | Portal → chọn đề LifeMate → tab “Test Solution”: nhập Google URL và Checksum MD5 của Docker image rồi bấm Submit Test. Mục đích: phát hiện lỗi sớm như thiếu thư viện, sai định dạng output | Đây là môi trường thử BTC hứa ở buổi Zoom 3/11 (mục 17), và là cách duy nhất để chạy image trong môi trường của BTC trước khi chấm |
| Kết quả | Lỗi thì bấm “View full log” để xem log xử lý; thành công thì không hiện log | Lượt thành công không cho biết điểm hay thời gian từng mẫu |
| Giá trị | Chỉ để kiểm tra thử: không tính vào 2 lượt nộp chính thức, không dùng để chấm | Thử không ảnh hưởng xếp hạng |
| Hạn mức | Mỗi đội 1 lượt chạy thử mỗi ngày; được làm lại tối đa 5 lần khi lỗi kỹ thuật về link, checksum hoặc tải file | Còn 5 lượt cho 11–15/11 |
| Hạn đóng | 23:59 (GMT+7) ngày 15/11 | Lượt thử cuối là ngày 15/11, một ngày trước hạn nộp |

| Điểm | Giao diện cổng thi cho thấy (đọc 10/11) | Ảnh hưởng tới đội |
| --- | --- | --- |
| Checksum | Ô “Checksum MD5” có ở cả tab Test Solution lẫn form Solution Submission; phải đủ 32 ký tự hex | Dán MD5 vào form, không dán SHA-256 |
| Link | Mẫu trong ô nhập: `https://drive.google.com/file/d/<id>/view` | Link tới chính file image, không phải thư mục; file bật “Bất kỳ ai có đường liên kết” |
| Các bước của một lượt thử | Bảy bước có thể báo lỗi, theo thứ tự trong mã: nhận link → tải file → so checksum → kiểm tra image → nạp image → chạy suy luận → kiểm tra file output | Năm bước đầu kiểm link và cách đóng gói; hai bước cuối kiểm `predict.py` và `submission.jsonl` |
| Thời gian chờ | “Có thể mất vài giờ, tới 24 giờ”; được đóng trang trong lúc chờ | Gửi sớm trong ngày; kết quả có thể sang hôm sau mới có |
| Khi qua | “Test passed. Your solution runs correctly”, kèm tổng thời gian thử; ghi rõ bản này chưa được nộp | Thử xong vẫn phải gửi form chính thức |
| Khi lỗi | “Test failed. Your solution did not run”, kèm lý do và tối đa 2.000 dòng log cuối | Chép log về trước khi gửi lượt mới |
| Trả lượt | Lỗi trước khi chạy giải pháp thì được trả lại lượt của ngày | Khớp “5 lần làm lại” trong email |
| File đã thử | Gửi lại file đã thử thì hiện kết quả cũ, không chạy lại | Không dùng lượt mới để chạy lại cùng một file |
| Ngày tính lượt | Theo ngày GMT+7; 0:00 có lượt mới | Lượt không dùng trong ngày thì mất |
| Form nộp chính thức | Nút “Submit solution” chỉ hiện từ 0:00 tới 23:59:59 ngày 16/11. Form gồm Google url, Checksum MD5 và mô tả giải pháp tối đa 1.000 ký tự | Nếu BTC không mở sớm hơn, form không gửi được ngày 12/11. Khi đó 12/11 là ngày chốt image và qua Test Solution, còn form gửi sáng 16/11. Trí hỏi BTC |
| Private test | Mốc mở trong mã và trên timeline trang chủ là 11:00 ngày 20/11; tài liệu đội ghi 9:00 theo trang đề | Kiểm lại trên trang Timeline |

**Cách đội dùng Test Solution**

1. Thử đúng file sẽ nộp. Sau lượt “Test passed” cuối cùng không build, không nén lại: file gửi form phải cùng MD5 với file đã qua.
2. Sau khi nén, tính cả hai: `md5sum <file>` (dán vào ô Checksum MD5) và `sha256sum <file>` (đội đối chiếu khi tải lại).
3. Bật “Bất kỳ ai có đường liên kết” cho file trước khi bấm Submit Test, tắt khi lượt thử có kết quả. Link chỉ gửi cho BTC.
4. “Test passed” chưa chứng minh mô hình chạy đúng. `scripts/predict.py` bắt mọi lỗi và vẫn ghi đủ dòng (luật 9); nếu LLM nạp hỏng, `get_llm()` báo lỗi ở mọi mẫu, file kết quả toàn dòng rỗng nhưng đúng định dạng, container vẫn thoát bình thường. Khi đó BTC có thể báo “passed” và đội không xem được log. Buổi chạy image trên GPU thuê vì vậy vẫn cần. Chờ Trí quyết: có cho `predict.py` thoát với mã lỗi khi mô hình không nạp được hay không.
5. Lượt lỗi: chép log vào `noi-bo/` trên Drive đội, sửa, rồi mới gửi lượt mới.

**Hướng dẫn Docker của BTC và kết quả Test Solution (13/11)**

Image `lifemate:v3` đã qua Test Solution lúc 9:15 ngày 13/11 (Test time 9 phút). File ứng viên để nộp ngày 16/11: `lifemate_v3_1311.tar.gz` trong `nop-bai/`, 14.716.039.906 byte, MD5 `e08ba857257dd63d8500cfb34f11b2dc`, SHA-256 `36f1e41f8b2974c275a160ca30ea11630a218a76d8d8ed70e6a8b7bbdf251a75`, build từ commit `a188a4a` (tag `image-v3`). Đổi gì trong image cũng phải qua một lượt Test Solution mới.

Lượt đầu (1:11 ngày 13/11, image `v2`) lỗi ở bước kiểm tra image: `/code/predict.sh not found`. Nguyên nhân: đội chưa đọc tài liệu `Docker_Guide_ZAC2026_LifeMate.pdf` (Portal → LifeMate → Overview → Submission Guidance → Docker Guide). Lượt lỗi trước khi chạy giải pháp được trả lại.

| Yêu cầu trong hướng dẫn Docker | Đội làm thế nào (image `v3`) |
| --- | --- |
| Code ở `/code`; BTC chạy `docker run --gpus '"device=0"' -v <dữ liệu>:/data:ro -v <kết quả>:/result <image> /bin/bash /code/predict.sh`, không có mạng | `WORKDIR /code`; `predict.sh` gọi `scripts/predict.py` |
| Dữ liệu ở `/data/private_test/`; kết quả ở `/result/submission.jsonl`, code tự tạo `/result`; in thời gian nạp mô hình và dự đoán ra stdout | `predict.py` mặc định đọc `/data`, ghi `/result/submission.jsonl`, tự nhận split |
| Mỗi dòng có thêm `time`: số mili giây của mẫu, tính từ trước khi tạo ToolEnv và đọc audio | `predict_one` trả dòng có `time` |
| `/code/start_jupyter.sh` (JupyterLab cổng 9777, mật khẩu `zac2026`) và `/code/predict_notebook.ipynb`: BTC chạy mọi ô để đo thời gian, notebook ghi `/result/jupyter_submission.jsonl`; điểm của file này phải bằng `submission.jsonl` thì BTC mới dùng trường `time` | `jupyterlab` 4.6.4 trong nhóm `infer`; notebook dùng lại đúng `setup` / `warm` / `predict_one` của `predict.py` |
| `/code/training_code/` chứa mã nguồn và dữ liệu train kèm README; mô hình gốc không nằm trong image | `training_code/` có README và liên kết tới `training/`, `analysis/`, `training_data/`; image chỉ có hai mô hình đã fine-tune |
| README mô tả ý tưởng; seed cố định cho train và suy luận | `/code/README.md`; seed 2026 |
| Máy chấm: 1 RTX 5090 32 GB, CPU 16 nhân, RAM 64 GB, driver 595.58.03, CUDA 13.2; base image có CUDA không cao hơn 13.2 (ví dụ `nvidia/cuda:13.2.0-devel-ubuntu22.04`) | Base `python:3.11-slim` với thư viện CUDA 12.9 cài bằng pip: đã chạy được trên máy BTC ở lượt thử này |
| Nộp: `docker save` nén gzip, MD5, link Drive “Anyone with the link” quyền Viewer | Đã làm; thư mục `nop-bai/` ở quyền Người xem |

“Test passed” lần này có nghĩa mô hình 4B đã nạp được trên máy BTC: từ `5f0d354`, `predict.py` thoát mã 1 khi LLM không nạp được hoặc mọi mẫu đều lỗi (điểm 4 ở danh sách trên đã quyết). BTC không cho điểm, số mẫu hay thời gian từng mẫu; điểm và thời gian thật ở hạn 25 giây vẫn cần một buổi chạy trên GPU thuê.

**Cần hỏi BTC**

- Form Solution Submission có mở trước ngày 16/11 không.
- Test Solution chạy trên dữ liệu nào, bao nhiêu mẫu, trên GPU nào.
- Giờ mở private test ngày 20/11: 9:00 hay 11:00.
