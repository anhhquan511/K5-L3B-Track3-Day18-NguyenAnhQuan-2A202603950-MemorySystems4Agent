# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Nguyễn Anh Quân
- **MSSV:** 2A202603950
- **Link repo và commit code đã chạy:** `https://github.com/anhhquan511/K5-L3B-Track3-Day18-NguyenAnhQuan-2A202603950-MemorySystems4Agent` (triển khai trên commit nền `fab9df1`; ghi chú: cập nhật hash commit mới nhất sau khi commit/push bài nộp)
- **Môi trường thực tế:** Windows 11 (PowerShell 5.1), Python 3.12.10, môi trường ảo `.venv` chỉ cài bộ phụ thuộc offline trong `lab/config/requirements.txt` (`python-dotenv==1.0.1`, `tabulate==0.9.0`, `pytest==8.4.2`).
- **Lệnh cài đặt và tái hiện từ root repo:**

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r lab/config/requirements.txt
.venv\Scripts\python.exe lab/tools/check_frozen.py
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/autograder -q
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/student -q
.venv\Scripts\python.exe lab/src/benchmark.py
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc ba lớp bộ nhớ
Hệ thống tách rõ ba vai trò nhớ độc lập thay vì gộp chung trong một dict trên RAM:
1. **Within-session memory (ngắn hạn theo thread):**
   - Trong `BaselineAgent` (`lab/src/agent_baseline.py`), mỗi `thread_id` có một `SessionState` chứa toàn bộ lịch sử `messages` cùng hai bộ đếm `token_usage` và `prompt_tokens_processed`. Baseline chỉ đọc lịch sử của đúng thread hiện tại và không bao giờ ghi/đọc `User.md` (`memory_file_size` và `compaction_count` luôn bằng `0`).
   - Trong `AdvancedAgent` (`lab/src/agent_advanced.py`), phần tin nhắn gần nhất của mỗi thread được quản lý bởi `CompactMemoryManager`.
2. **Persistent memory (`User.md` trên đĩa):**
   - `UserProfileStore` (`lab/src/memory_store.py`) ánh xạ mỗi `user_id` tới một tệp `User.md` riêng dưới `<state_dir>/profiles/<safe_user_dir>/User.md`.
   - Định dạng `User.md` là Markdown có cấu trúc gọn (`# User Profile` và các dòng `- <Nhãn>: <Giá trị>` tương ứng với `PROFILE_FIELDS`). Tệp được ghi với `encoding="utf-8", newline="\n"` để đảm bảo dung lượng byte (`file_size`) nhất quán giữa Windows và Linux.
   - Hỗ trợ đầy đủ CRUD: `read_text()` (trả chuỗi rỗng nếu chưa có tệp), `write_text()`, `edit_text()` (thay đúng 1 lần xuất hiện đầu tiên và trả `True`/`False`), `file_size()`, cùng các helper `read_facts()` và `upsert_facts()` (chỉ ghi/cập nhật khi có fact mới hợp lệ; với 1 field cập nhật sẵn có trong file chuẩn sẽ dùng trực tiếp `edit_text`).
3. **Compact memory (tóm tắt lịch sử dài trong thread):**
   - `CompactMemoryManager` (`lab/src/memory_store.py`) lưu `messages`, `summary` và `compactions` riêng cho từng thread.
   - Khi `append()` làm tổng token (`estimate_tokens(summary) + sum(estimate_tokens(m["content"]))`) vượt `threshold_tokens` và số tin nhắn lớn hơn `keep_messages`, phần lịch sử cũ `messages[:-keep_messages]` được gộp cùng `summary` trước đó qua `summarize_messages()`, chỉ giữ lại đúng `keep_messages` tin nhắn gần nhất và tăng `compactions` lên 1.
   - `summarize_messages()` tách hai phần: `Facts:` (ghim các fact ổn định kế thừa từ summary trước và các lượt vừa nén, đảm bảo nén nhiều lần không đánh rơi thông tin sớm như tên/nơi ở) và danh sách bullet rút gọn giới hạn tối đa `max_items` dòng (mỗi dòng tối đa 72 ký tự, khử trùng lặp tiền tố) để kích thước summary luôn có trần và giảm thật tải prompt trên hội thoại dài.

### 2. Estimator dùng chung, bảo vệ đường dẫn và cô lập user/thread
- **Token estimator (`estimate_tokens` trong `lab/src/memory_store.py`):** chuẩn hóa Unicode NFC và gộp khoảng trắng bằng `vi_text.normalize_text`, trả `0` cho chuỗi rỗng/khoảng trắng và `max(1, (len(cleaned) + 3) // 4)` (xấp xỉ 4 ký tự/token) cho văn bản có nội dung. Cùng một hàm này được dùng xuyên suốt ở `CompactMemoryManager`, `BaselineAgent`, `AdvancedAgent` và `benchmark.py`.
- **Bảo vệ đường dẫn (`_sanitize_user_dir` và `UserProfileStore.path_for`):** từ chối ngay bằng `ValueError` các `user_id` rỗng, chứa `..`, `/`, `\`, `:`, ký tự null hoặc tên thiết bị dành riêng trên Windows (`CON`, `NUL`, `COM1`...). Với ID hợp lệ thuần `[a-z0-9_-]+` giữ nguyên tên thư mục; với ID có chữ hoa/Unicode/ký tự khác thì chuyển slug kèm 8 ký tự SHA-256 của chuỗi gốc để tránh va chạm không phân biệt hoa thường trên Windows (ví dụ `user_a` và `User_A` không dùng chung tệp). Đường dẫn cuối luôn được kiểm tra `candidate.resolve().is_relative_to(root)`.
- **Cô lập user và thread:** `AdvancedAgent._scoped_thread_id(user_id, thread_id)` gắn namespace `f"{user_id}::{thread_id}"` trước khi đưa vào `CompactMemoryManager`, nên ngay cả khi hai user dùng chung một `thread_id`, lịch sử ngắn hạn và summary của họ vẫn tách biệt hoàn toàn.

### 3. Trích xuất fact, đính chính (correction) và lọc nhiễu
- `extract_profile_updates_with_confidence()` và `extract_profile_updates()` (`lab/src/memory_store.py`) sử dụng `vi_text.split_sentences()` và `vi_text.find_known_locations()`:
  - **Loại câu hỏi và yêu cầu recall:** bỏ qua câu kết thúc bằng `?` hoặc chứa mẫu nghi vấn/nhắc lại (`là gì`, `ở đâu`, `có sống ở ... không`, `nhắc lại giúp`, `tóm tắt ngắn về mình`...).
  - **Xử lý correction theo mệnh đề:** tách câu theo dấu câu và liên từ đối lập (`chứ`, `nhưng`, `tuy nhiên`, `dù`, `còn`). Với mệnh đề chứa mẫu chuyển đổi (`từ X sang Y`, `cập nhật từ X sang Y`), chỉ lấy giá trị mới `Y`; mệnh đề phủ định (`không còn ở/làm`, `chứ không phải`, `thông tin cũ`, `lúc đầu mình nói`, `trước đó có nhắc`) bị bỏ qua.
  - **Lọc nhiễu:** bỏ địa điểm đi họp/công tác (`chỉ là nơi đi họp`, `bay ra họp`, `đi công tác`, `không sống ở đó`) và nghề nói đùa (`chỉ là câu đùa`, `đùa với`, `hay là chuyển sang`).
  - **Cập nhật sạch:** với trường đơn trị (`name`, `location`, `profession`, `favorite_drink`, `favorite_food`, `pet`), giá trị mới thay thế hoàn toàn giá trị cũ trong `User.md`; với trường đa trị (`response_style`, `interests`), các thuộc tính mới được gộp khử trùng lặp.
- **Thứ tự xử lý trong `AdvancedAgent._reply_offline`:** (1) `extract_profile_updates` theo `config.confidence_threshold` → (2) `profile_store.upsert_facts` → (3) `compact_memory.append(..., "user", message)` → (4) `_estimate_prompt_context_tokens` cộng `User.md` + `summary` + `recent_messages` (chứa tin nhắn hiện tại đúng 1 lần) → (5) `_offline_response` đọc hồ sơ từ đĩa để trả lời đúng các trường được hỏi → (6) `compact_memory.append(..., "assistant", answer)` → (7) cộng `thread_tokens` và `thread_prompt_tokens`.

---

## Hai bảng benchmark CP4

Kết quả chạy trực tiếp từ `lab/src/benchmark.py` và lưu nguyên bản tại [benchmark.txt](../../lab/results/benchmark.txt):

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2820 | 12691 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 3083 | 23804 | 1.00 | 5.00 | 545 | 0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2613 | 21619 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2835 | 8849 | 1.00 | 5.00 | 378 | 12 |

### Định nghĩa phép đo, giao thức và kiểm chứng tính lặp lại
- **Chuẩn hóa `recall_points(answer, expected)`:** chuẩn hóa Unicode NFC và `casefold()` trước khi kiểm tra từng chuỗi trong `expected`. Đủ tất cả = `1.0`, khớp một phần = `0.5`, không khớp hoặc `expected` rỗng = `0.0`. `expected_contains` chỉ đi vào hàm chấm điểm, không bao giờ truyền vào agent.
- **Công thức `heuristic_quality(answer, expected)` (thang 0–5):**
  1. **Độ phủ fact (0.0–3.5):** $3.5 \times (\text{số chuỗi khớp} / |\text{expected}|)$ (nếu `expected` rỗng và câu trả lời không rỗng thì `1.5`).
  2. **Độ ngắn gọn và hàm súc (0.0–1.0):** theo `estimate_tokens(answer)`: `2–80` token được `1.0`; `81–160` được `0.7`; `>160` được `0.4`; `<2` được `0.2`.
  3. **Cấu trúc và tính trực tiếp (0.0–0.5):** câu trả lời có cấu trúc bullet/nhãn (`- `, `:`) hoặc câu hoàn chỉnh nhận `+0.5` (ngắn đơn từ `+0.25`). Nếu không khớp fact nào và chứa mẫu trả lời không biết/né tránh (`chưa có thông tin`, `không biết`, `không nhớ`) thì áp trần tổng điểm tối đa `1.0`. Chuỗi rỗng nhận `0.0`.
  - *Giới hạn:* Đây chỉ là heuristic hình thức/từ vựng cho mô phỏng offline, không đánh giá độ tự nhiên hay suy luận ngữ nghĩa như LLM thật hoặc chuyên gia chấm.
- **Phạm vi cộng chỉ số và state sạch:** mỗi suite chạy trong một `tempfile.TemporaryDirectory` mới kết hợp `dataclasses.replace(config, state_dir=...)` để không dùng lại hồ sơ cũ. Với từng conversation, toàn bộ `turns` được nạp vào một training thread riêng; ngay sau đó từng câu trong `recall_questions` được hỏi trên một fresh recall thread độc lập. `Agent tokens only`, `Prompt tokens processed` và `Compactions` cộng gộp toàn bộ training threads và recall threads. `Memory growth (bytes)` là hiệu kích thước `User.md` sau trừ trước trên tất cả user của suite.
- **Đối chiếu 2 lần chạy:** chạy `python lab/src/benchmark.py` hai lần liên tiếp với state sạch cho ra output giống hệt nhau từng ký tự (xác nhận tính tất định 100%).

---

## Phân tích và test CP5

### 1. Phân tích kết quả và trade-off
- **Recall qua phiên và qua lần khởi tạo lại instance:** Ở cả hai suite, Baseline đạt `0.00` recall vì câu hỏi recall chạy trên thread mới không có lịch sử cũ, trong khi Advanced đạt `1.00` nhờ đọc lại `User.md` từ đĩa (kể cả sau khi tạo instance `AdvancedAgent` mới). Các ca đính chính (`Đà Nẵng → Huế`, `backend engineer → MLOps engineer` ở Standard; `Huế → Đà Nẵng` và lọc nhiễu `Hà Nội`/`product manager` ở Stress) đều chỉ trả về giá trị hiện hành.
- **Vì sao Advanced tốn token hơn Baseline ở hội thoại ngắn (Standard):** Trong Standard, mỗi cuộc hội thoại chỉ có 10–11 lượt ngắn, tổng token mỗi thread luôn nhỏ hơn ngưỡng `compact_threshold_tokens = 600` nên `Compactions = 0`. Vì vậy Advanced chưa hưởng lợi từ compact, trong khi mỗi lượt (gồm cả 101 lượt hội thoại và 14 lượt recall) đều phải chèn thêm hồ sơ `User.md` (tăng dần tới 545 bytes ≈ 137 token) vào prompt. Kết quả là `Prompt tokens processed` của Advanced là `23,804` so với `12,691` của Baseline (+87.6%) — đây là cái giá trực tiếp để đổi lấy Cross-session recall tăng từ `0.00` lên `1.00`. `Agent tokens only` của Advanced cũng nhỉnh hơn nhẹ (`3,083` vs `2,820`) do câu trả lời recall đầy đủ thông tin dài hơn câu báo "chưa có thông tin" của Baseline.
- **Tác động của compact ở hội thoại dài (Long-Context Stress):** Với 16 lượt dài trong cùng một thread, Baseline phải gửi lại toàn bộ lịch sử tích lũy ở mỗi lượt nên tải prompt tăng theo $O(N^2)$, đạt `21,619` token. Ngược lại, Advanced kích hoạt compact `12` lần, nén phần cũ thành summary gọn có trần kích thước và chỉ giữ 4 message gần nhất, đưa `Prompt tokens processed` xuống còn `8,849` (**giảm 59.1%**) dù vẫn nạp `User.md` (378 bytes) ở mọi lượt và giữ recall `1.00`.
- **Memory growth, rủi ro fact sai và giới hạn offline:**
  - `User.md` phình dần theo số thuộc tính tích lũy (`545` bytes ở Standard, `378` bytes ở Stress). Nếu chạy nhiều tháng không giới hạn hoặc không có cơ chế lọc/decay, chi phí đọc lại `User.md` trên mọi lượt sẽ tăng đều.
  - Nếu bộ trích xuất bắt nhầm nhiễu thành fact (false positive), sai lệch đó sẽ bám dai dẳng qua mọi phiên sau. Ngược lại, khi compact lặp lại nhiều lần, phần chi tiết phụ (như các con số cụ thể trong bài báo Artemis III/X-59/WMO) bị lược bỏ trong summary để đổi lấy giới hạn token.
  - Phép chấm `expected_contains` bằng so khớp chuỗi có giới hạn rõ rệt: một câu trả lời liệt kê cả giá trị cũ sai lẫn giá trị mới đúng (ví dụ "Đà Nẵng và Huế") vẫn có thể được `1.0` nếu không có negative check loại trừ giá trị cũ. Vì vậy các test correction bắt buộc phải kiểm tra đồng thời sự có mặt của fact mới và sự vắng mặt của fact cũ/nhiễu.

### 2. Test cá nhân, log và lỗi thật đã phát hiện & sửa
- **Bốn test cốt lõi và 3 ca ngoài dataset** trong `lab/tests/student/test_agents.py`:
  1. `test_user_markdown_read_write_edit`: kiểm tra user mới rỗng, ghi/đọc 2 user độc lập, `edit_text` thay đúng 1 lần, trả `False` khi không khớp, đối chiếu `file_size` theo UTF-8 bytes và kiểm tra chặn path traversal (`../../escape`, `..\escape`, `C:/escape`).
  2. `test_compact_trigger`: kiểm tra kích hoạt compact >= 2 lần, giữ đúng `keep_messages` cuối, bảo toàn fact sớm (`Hải Đăng`, `Quy Nhơn`) trong summary và cô lập thread khác.
  3. `test_cross_session_recall`: kiểm tra Baseline nhớ cùng thread, quên ở thread mới, không tạo `User.md`, còn `AdvancedAgent` khởi tạo lại instance mới vẫn nhớ đầy đủ từ đĩa.
  4. `test_compact_reduces_prompt_load_on_long_thread`: so sánh 24 lượt dài, khẳng định `advanced.compaction_count > 0` và `0 < advanced.prompt_token_usage < baseline.prompt_token_usage`.
  5. *Ca ngoài dataset:* `test_non_dataset_correction_noise_and_unknown_location` (địa danh ngoài danh sách `Bình Dương → Quy Nhơn`, nghề `data scientist → AI researcher`, công tác `Singapore`, câu đùa và câu hỏi ngược), `test_same_thread_id_isolation_between_different_users` (hai user dùng chung `thread_id`), và `test_benchmark_reproducibility_with_clean_state` (2 lần benchmark cho `BenchmarkRow` giống hệt nhau).
- **Bằng chứng log chạy thật:**
  - Autograder core: [pytest-core.txt](../../lab/results/pytest-core.txt) — `27 passed in 0.68s`.
  - Student & bonus tests: [pytest-student.txt](../../lab/results/pytest-student.txt) — `11 passed in 1.04s`.
  - Toàn bộ suite (`test_lab.py -q`): `58 passed` và `check_frozen.py`: `FROZEN OK: 39/39 protected files match.`
- **Các lỗi thật phát hiện trong quá trình kiểm thử và cách sửa:**
  1. *Lỗi trích xuất nhầm cụm chuyển đổi nghề/nơi ở:* khi kiểm thử trực tiếp trên 117 lượt dữ liệu và ca phỏng đoán ngoài dataset, mẫu `chuyển sang ...` từng nhận nhầm `"chuyển sang MLOps engineer"` thành `location="MLOps"` và `"chuyển sang sống ở Tokyo"` thành `profession="sống"`, đồng thời bỏ sót `"và đang làm backend engineer"`. Đã sửa bằng cách yêu cầu ngữ cảnh địa điểm tường minh cho địa danh ngoài `KNOWN_LOCATIONS`, thêm động từ `sống`/`ở` vào `_NON_PROFESSION_PREFIXES` và mở rộng mẫu chủ ngữ nối tiếp `và đang làm`.
  2. *Lỗi chênh lệch byte CRLF trên Windows:* `test_user_markdown_read_write_edit` ban đầu fail với `AssertionError: assert 75 == 71` vì `Path.write_text` trên Windows tự đổi `\n` sang `\r\n` (+4 bytes). Đã sửa `UserProfileStore.write_text` và `edit_text` dùng `newline="\n"`, sau đó kiểm tra lại cả 58 test đều pass và `file_size` khớp chính xác UTF-8 bytes.
  3. *Thiếu mẫu nhận diện câu hỏi nơi ở:* test autograder `test_advanced_recalls_after_instance_restart` ban đầu fail trên câu `"Tên mình và nơi mình đang sống là gì?"` do `_RECALL_FIELD_CUES` thiếu cụm `"đang sống"`. Sau khi bổ sung cue tổng quát (`đang sống`, `sinh sống`, `chỗ ở`), toàn bộ 27/27 autograder pass.

---

## Bonus và tự đánh giá

### Bonus B1 — Confidence threshold có tác dụng (+3)
- **Triển khai:** `extract_profile_updates_with_confidence()` gán điểm tin cậy `0.85–0.95` cho lời khẳng định rõ ràng/đính chính và `0.45` cho lời phỏng đoán/do dự (`có lẽ`, `chắc là`, `đang cân nhắc`, `dự định`...). `AdvancedAgent` truyền `self.config.confidence_threshold` (mặc định `0.7`) vào `extract_profile_updates()`.
- **Đối chứng trước/sau** trên cùng 3 lượt (`"Mình tên là Minh Khôi. Mình đang sống ở Quy Nhơn."`, `"Có lẽ tháng sau mình sẽ chuyển sang sống ở Tokyo."`, `"Chắc là đồ uống yêu thích là trà đào."`):

| Cấu hình | Kích thước `User.md` | Recall `Quy Nhơn` | Bị nhiễu bởi `Tokyo` / `trà đào`? | Câu trả lời ở thread mới |
|---|---:|---:|---|---|
| Không lọc (`threshold = 0.0`) | 105 bytes | 0.00 | Có (bị ghi đè) | `- Nơi ở hiện tại: Tokyo` / `- Đồ uống yêu thích: trà đào` |
| Có lọc (`threshold = 0.7`) | 70 bytes (-33.3%) | 1.00 | Không | `- Nơi ở hiện tại: Quy Nhơn` |

- **Lợi ích & rủi ro:** chặn hiệu quả fact phỏng đoán làm hỏng hồ sơ và giảm 33.3% dung lượng tệp; tuy nhiên nếu đặt ngưỡng quá cao (ví dụ > 0.95), hệ thống có thể bỏ sót các fact thật khi người dùng diễn đạt khiêm tốn/dè dặt.

### Bonus B2 — Memory decay có kiểm soát (+3)
- **Triển khai:** `ControlledMemoryDecay` và `compute_decay_score()` trong `lab/src/memory_store.py` tính điểm suy giảm mũ xác định theo bước thời gian $t$ và số lần củng cố $r$:
  $$s(t) = (s_0 + 0.25 \cdot r) \cdot 0.5^{(t - t_{\text{last}}) / H}$$
  Fact có $s(t) < \text{min\_score}$ sẽ bị loại khỏi `User.md` khi gọi `prune()`, trừ các khóa được ghim trong `pinned_keys`.
- **Đối chứng xác định** (`H = 10.0`, `min_score = 0.35`, ghi 4 fact ở bước 0, củng cố `location` ở bước 6 và 12, đánh giá tại bước 18):

| Chế độ | `User.md` trước → sau | Điểm tại bước 18 | Recall `name` (`Lan Anh`) | Recall `location` (`Huế`) |
|---|---|---|---|---|
| `unpinned` | 134 → 47 bytes (-64.9%) | `location`: 0.9896; `name`, `drink`, `food`: 0.2872 | **0.00 (bị quên)** | 1.00 |
| `pinned_keys={"name"}` | 134 → 63 bytes (-53.0%) | `name`: 1.0000; `location`: 0.9896; `drink`, `food`: 0.2872 | **1.00 (được bảo vệ)** | 1.00 |

- **Phân tích tác động & rủi ro:** Decay giúp kiểm soát `memory growth` khi người dùng không còn nhắc tới các sở thích cũ, nhưng **rủi ro lớn nhất** là quên mất fact cốt lõi vẫn còn đúng (như tên người dùng chỉ giới thiệu một lần ở phiên đầu). Giải pháp thực tế là phân tầng: ghim các trường danh tính cốt lõi (`pinned_keys`) và chỉ áp dụng decay cho sở thích/bối cảnh tạm thời.
- **Bằng chứng kiểm thử B1 & B2:** [bonus-b1-b2.txt](../../lab/results/bonus-b1-b2.txt) (`4 passed in 0.21s`, không chứa secret).

### Bonus B3 — Live mode
- **Không thực hiện chấm điểm B3:** Mã nguồn giữ sẵn hook lazy `_maybe_build_langchain_agent` tương thích `model_provider.py` và chạy hoàn toàn offline mặc định, nhưng không gọi API trả phí và không nộp log live nên tự đánh giá `0/4` ở B3.

### Bảng tự đánh giá

| Nhóm | Tiêu chí | Tự đánh giá | Ghi chú |
|---|---|---:|---|
| Core | C1–C3 (CP1: estimator, CRUD, compact) | 30 / 30 | 11/11 test CP1 pass, bảo toàn fact sớm qua nhiều lần compact |
| Core | C4 (CP2: Baseline & counters) | 10 / 10 | Nhớ trong thread, quên thread mới, không tạo `User.md` |
| Core | C5–C6 (CP3: persistent recall, correction, isolation) | 25 / 25 | Recall qua restart, lọc nhiễu/câu hỏi, tách user & thread |
| Core | C7–C8 (CP4: metrics & benchmark protocol) | 20 / 20 | Đủ 2 bảng, 6 cột, state sạch, lặp lại 100%, SpyAgent pass |
| Core | C9–C10 (CP5: student tests, log, báo cáo) | 15 / 15 | 4 test cốt lõi + 3 ca ngoài dataset, log thật, báo cáo đủ mục |
| **Tổng bắt buộc** | **C1–C10** | **100 / 100** | **FROZEN OK 39/39, 58/58 test pass** |
| Bonus | B1 (Confidence threshold) | 3 / 3 | Có đối chứng trước/sau và test tự động |
| Bonus | B2 (Controlled memory decay) | 3 / 3 | Có kiểm thử xác định, đối chứng unpinned vs pinned |
| Bonus | B3 (Live mode) | 0 / 4 | Không thực hiện gọi LLM live |
| **Tổng bonus** | **B1–B3** | **6 / 10** | Tách riêng khỏi điểm bắt buộc |

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI và phần hỗ trợ:** Sử dụng trợ lý AI (Antigravity / Gemini) để phân tích yêu cầu hợp đồng, gợi ý cấu trúc tách mệnh đề tiếng Việt cho correction/nhiễu, thiết kế summary kế thừa hai phần, viết test biên ngoài dataset và rà soát trình bày báo cáo.
- **Tài liệu tham khảo:** `README.md`, `docs/RULES.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/RUBRIC.md`, `docs/student_guide.md`, `docs/SUBMISSION.md`, cùng các module cho sẵn `lab/src/config.py`, `lab/src/vi_text.py`, `lab/src/model_provider.py`.
- **Cách tự kiểm chứng:** Không dùng số liệu ước đoán; mọi kết quả đều chạy trực tiếp từ code trong `.venv` bằng `check_frozen.py`, `test_lab.py`, `benchmark.py` (chạy 2 lần so khớp byte-identical), và đọc trực tiếp nội dung `User.md` lẫn toàn bộ 17 câu trả lời recall để xác nhận không có giá trị cũ hay nhiễu lọt vào output.
- **Khó khăn và quyết định thiết kế chính:**
  - *Cân bằng giữa giảm token và giữ fact sớm khi compact:* nếu summary chỉ lưu `max_items` dòng mới nhất sẽ làm mất tên/nơi ở xuất hiện ở lượt 1; nếu nối dài mãi sẽ không giảm prompt load. Quyết định tách phần `Facts:` cố định gọn + tối đa `max_items` highlight cắt ngắn giải quyết đồng thời cả hai yêu cầu.
  - *Đảm bảo tổng quát hóa thay vì bám câu chữ dataset:* ưu tiên quy tắc phân tách mệnh đề phủ định/nhiễu/phỏng đoán và fallback địa danh/nghề tổng quát, kiểm chứng bằng bộ test ngoài dataset (`Thu Hà`, `Bình Dương → Quy Nhơn`, `data scientist → AI researcher`, `Singapore`).
