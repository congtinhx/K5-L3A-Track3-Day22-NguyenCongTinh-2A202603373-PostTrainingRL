# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | **Fork:** https://github.com/congtinhx/K5-L3A-Track3-Day22-NguyenCongTinh-2A202603373-PostTrainingRL. **Commit:** `CP1: data and calibration` → `CP2: rewards and objectives` → `CP3: profiles and trace` → `CP4: lock protocol` (ngưỡng khóa lúc `2026-12-08T13:42:10Z`, `results/protocol.json`) → `CP4: evaluate heldout` → `CP5: report`. **GPU:** Google Colab, Tesla T4 (sm_75), fp16; Python 3.13.16, torch 2.14.1+cu130, **TRL 1.19.0**, transformers 5.24.1, peft 0.22.0 (`results/own/manifest.json` → `train.*.hardware`). Model `Qwen/Qwen3.5-2B`, revision `15852e8c…`. **Môi trường core:** Python 3.12.3, pytest 8.4.2, PyYAML 6.0.3, `CORE OK` (`results/preflight.json`), dựng từ `requirements.lock` trong venv trên Colab; trong venv đó `check CP0`–`CP4` đều ĐẠT. **Ghi chú quy trình:** lúc train, fork chưa push được, nên notebook (bản sao trên Drive, không lưu vào repo) clone fork ở commit gốc rồi chép đè đúng 9 tệp học viên, nội dung giống commit CP1–CP3. `trace`, `check-run` và `check CP3 --with-own` tính lại từ code đã commit và đều khớp. Pha held-out chỉ chạy sau khi commit `CP4: lock protocol` đã có trên laptop. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Split theo họ bài (`results/data/manifest.json`). Train và dev gồm 4 họ `pack_damage`, `restock`, `shortfall`, `three_batches`; dev có 40 bài mỗi họ. Held-out gồm 2 họ không xuất hiện khi train, `two_channels` và `two_sites`, mỗi họ 100 bài. Loại trùng theo ID, SHA-256 prompt và `expr_fingerprint` (`3*(4+7)` và `(7+4)*3` đều ra `((4+7)*3)`). **Tập DAPO:** 240 ID có 1 ≤ c ≤ 7, xếp theo \|c − 4\|, lấy luân phiên được 60 bài mỗi họ; phân bố c là 4:93, 5:58, 3:57, 6:26, 2:6. **Tập GRPO:** 240 ID lấy ngẫu nhiên với seed 22. **Dự đoán tỷ lệ zero-std** (trung bình của p⁸ + (1−p)⁸ với p = c/8, `results/calibration.json`): `train_dapo` = **0,0277**, `train_grpo` = **0,4227**. Như vậy lọc giảm số nhóm không có tín hiệu khoảng 15 lần. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Chi tiết ở **mục 3** bên dưới. Tóm tắt: trace 4 nhóm thật có advantage tính lại khớp log. Với GRPO, `frac_reward_zero_std` trung bình 10 bước sinh đầu là 0,375, gần dự đoán 0,423; sau đó tăng lên 0,80 ở 10 bước cuối vì model học được (correctness từ 0,56 lên 0,97). Với DAPO, step 1 là 0,0, khớp dự đoán 0,028. `clipped_ratio` bằng 0 ở cả hai. Entropy của GRPO từ 0,095 lên 0,135, của DAPO từ 0,138 xuống 0,011. Clip chỉ khác 0 ở các bước dùng lại rollout. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Chi tiết và bảng ở **mục 4** bên dưới. Ngưỡng: Δpass@1 ≥ 0,05; cận dưới CI > 0; Δpass@4 ≥ 0; format ≥ 0,95; không họ nào giảm quá 0,05. **Quyết định trên held-out: `ACCEPT_DAPO`**, với DAPO − base pass@1 = +0,450, CI 95% [0,4125; 0,4863]. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | Chi tiết ở **mục 5** bên dưới. FPR của verifier yếu là 0,625 (25/40), của C1 là 0,0. Score inflation của DAPO trên held-out bằng 0,0 ở cả 2 họ. Exploit mới: biểu thức chưa tính `Tồn ròng = 200 -12`. Bản vá nằm trong `submission/stretch/weak_verifier_patch.py`. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Không làm S1–S4: chỉ có một phiên GPU Colab miễn phí, đã dùng khoảng 70 phút T4 cho train, sinh dev và held-out. `submission/stretch/weak_verifier_patch.py` là phần minh họa cách vá cho R6.2, không tính bonus. |

## 3. Trace và metric train

**Trace** (`results/trace.json`): advantage tính lại bằng `rlvr/objectives.py` khớp log với sai lệch dưới 1e-5.

- DAPO `restock-0200`, step 9: reward [1,1 ×4; 0,1 ×4]. Các mẫu sai vẫn được 0,1 điểm format. Advantage là ±0,935.
- DAPO `restock-0205`, step 9: cả 8 mẫu đều 1,1, nên là nhóm zero-std và advantage bằng 0.
- GRPO `pack_damage-0116`, step 9: reward [1,1 ×7; 0,0 ×1]. Một mẫu sai cả đáp án lẫn format. Advantage là +0,353 và −2,474.
- GRPO `shortfall-0112`, step 11: zero-std.

**4 metric** (log `results/own/{grpo,dapo}_log.jsonl`, mỗi run 60 step, trong đó 30 step sinh rollout):

| Metric | GRPO step 1 | GRPO step 29 | GRPO step 59 | DAPO step 1 | DAPO step 29 | DAPO step 59 |
|---|---|---|---|---|---|---|
| `frac_reward_zero_std` | 0,25 | 1,00 | 0,75 | 0,00 | 1,00 | 0,917 |
| `completions/clipped_ratio` | 0 | 0 | 0 | 0 | 0 | 0 |
| `entropy` | 0,095 | 0,229 | 0,135 | 0,138 | 0,012 | 0,011 |
| `clip_ratio/region_mean` | 0 | 0 | 0 | 0 | 0 | 0 |
| correctness (tham khảo) | 0,563 | 1,000 | 0,969 | 0,656 | 1,000 | 0,969 |

**So `frac_reward_zero_std` với dự đoán ở bước 1:**

- **GRPO:** trung bình 10 bước sinh đầu là 0,375, gần dự đoán 0,423 của tập ngẫu nhiên. Trung bình cả run là 0,625, và 10 bước cuối là 0,80. Dự đoán dùng pass rate của model gốc. Khi model học, p của mỗi bài tiến về 1, nên P(zero-std) = p⁸ + (1−p)⁸ tăng lại.
- **DAPO:** step 1 là 0,0, khớp dự đoán 0,028. Đây là tỷ lệ của batch sau Dynamic Sampling (gồm cả nhóm bù), nên tăng lên 0,92 ở cuối run.

**Dynamic Sampling** (`results/own/manifest.json` → `train.dapo.dynamic_sampling`):

- 30 batch, 80 vòng sinh, tổng 274 nhóm; giữ 58 nhóm có tín hiệu, phải bù 62 nhóm zero-std (cần 120).
- `signal_rate` là 0,95 ở 10 batch đầu, còn 0,175 ở 10 batch cuối: model gần như đã giải hết 240 bài.
- Tỷ lệ zero-std trên mọi nhóm đã sinh là 0,788.
- Thời gian một bước sinh tăng từ 23,5 giây (GRPO) lên 35,4 giây (DAPO), và tổng thời gian train từ 1068 giây lên 1406 giây.

**Entropy:**

- GRPO tăng entropy và độ dài: trung bình 28,2 token ở step 1, đỉnh 66,3 ở step 27. Lý do là loss kiểu `grpo` chia đều theo completion, nên token trong completion dài bị phạt ít.
- DAPO làm entropy sụp từ 0,138 xuống 0,011 trong khi độ dài ổn định quanh 38 token. Loss kiểu `dapo` tính đều trên mọi token, và Clip-Higher cho token có advantage dương tăng xác suất nhanh hơn.
- Hệ quả thấy ở held-out: GRPO có 2,1% completion bị cắt, DAPO có 0%.

**Rollout reuse** (`num_iterations = 2`):

- Mỗi rollout được dùng cho 2 update. Bước chẵn không sinh mới, nên chỉ mất 10,6 giây so với 23,5 giây (GRPO) và 10,1 giây so với 35,4 giây (DAPO).
- Ở bước sinh, policy cũ trùng policy mới nên ratio = 1 và clip bằng 0 (`clip_ratio/region_mean` = 0 ở mọi bước sinh).
- Ở bước reuse, policy đã thay đổi sau update đầu, nên ratio khác 1 và clip có tác dụng: `region_mean` trung bình 0,0041 (GRPO) và 0,0045 (DAPO), ví dụ GRPO step 8 là 0,042.

**Tách ảnh hưởng của từng reward:**

- `format_reward` gần như hằng số: trung bình 0,0996 (GRPO) và 0,0997 (DAPO), tức khoảng 99,6% completion đã đúng C1 ngay từ đầu. Vì vậy phương sai reward trong nhóm, và do đó advantage, gần như hoàn toàn đến từ `correctness_reward`.
- `overlong_penalty` của DAPO trung bình −0,0005: completion khoảng 38 token, xa ngưỡng 112, nên phạt độ dài gần như không ảnh hưởng đến run này.

## 4. Dev, ngưỡng, held-out và quyết định

**Dev** (`results/dev.json`, 160 bài × 4 mẫu + 1 greedy):

| Checkpoint | pass@1 | pass@4 | greedy | format |
|---|---|---|---|---|
| base | 0,555 | 0,813 | 0,544 | 0,994 |
| GRPO | 0,963 | 1,000 | 1,000 | 0,988 |
| DAPO | 0,991 | 1,000 | 1,000 | 1,000 |

**Ngưỡng** (`ACCEPTANCE.yaml`): chọn sau khi xem dev, theo nguyên tắc nghiệp vụ, không dò cho khớp số dev.

- `min_delta_pass_at_1 = 0.05`: tăng ít nhất 5 điểm % mới đáng thay model.
- `min_ci_lower_pass_at_1 = 0.0`: cải thiện phải có ý nghĩa thống kê (cận dưới CI 95% > 0).
- `min_delta_pass_at_4 = 0.0`: không được giảm độ phủ khi lấy nhiều mẫu.
- `min_format_rate = 0.95`: pipeline phía sau đọc dòng `Đáp số`.
- `max_family_drop_pass_at_1 = 0.05`: không họ bài nào được giảm quá 5 điểm.

Các ngưỡng được khóa vào `results/protocol.json` ở commit `CP4: lock protocol`, trước khi sinh completion held-out.

**Held-out** (`results/metrics.json`, 200 bài × 4 mẫu + 1 greedy, 2 họ chưa thấy khi train):

| Checkpoint | pass@1 | pass@4 | greedy | format | truncation | độ dài TB | pass@1 `two_channels` | pass@1 `two_sites` |
|---|---|---|---|---|---|---|---|---|
| base | 0,5325 | 0,860 | 0,560 | 0,996 | 0,001 | 38,9 | 0,360 | 0,705 |
| GRPO | 0,9100 | 0,995 | 0,995 | 0,972 | 0,021 | 67,7 | 0,9175 | 0,9025 |
| DAPO | 0,9825 | 0,995 | 0,990 | 1,000 | 0,000 | 50,5 | 0,9925 | 0,9725 |

**CI 95%** (paired bootstrap phân tầng theo họ, 2000 vòng, seed 2209):

| So sánh | Δ pass@1 [CI] | Δ pass@4 [CI] |
|---|---|---|
| GRPO − base | +0,3775 [0,3375; 0,4175] | +0,135 [0,09; 0,185] |
| DAPO − base | +0,4500 [0,4125; 0,48625] | +0,135 [0,09; 0,185] |
| DAPO − GRPO | +0,0725 [0,05125; 0,095] | 0,0 [−0,015; 0,015] |

**Quyết định: `ACCEPT_DAPO`.** Cả GRPO và DAPO đều qua 5 ngưỡng; theo quy tắc, chọn checkpoint có Δpass@1 lớn hơn là DAPO. Kết quả này tái lập được bằng `run.py eval --split heldout`.

**Lỗi cụ thể theo ID:**

- `two_sites-0014` (đáp án 1782 = 78×4 + 70×21): DAPO mẫu 0 viết `7 x 78 = 546 … Đáp số: 2016`. Model chép nhầm toán hạng 4 thành 7 nhưng vẫn tính đúng phần còn lại. Ba mẫu kia và greedy của DAPO đều đúng, nên đây là lỗi do sampling (temperature 0,8).
- `two_channels-0031` (đáp án −82): DAPO mẫu 1 tính (67+90) − (40+35) = 82, tức đảo chiều "nhập − xuất".
- GRPO có 21/800 mẫu held-out bị cắt ở 128 token. Ví dụ `two_channels-0008` mẫu 2 viết dài dòng bằng LaTeX `$…$` và không kịp ra dòng đáp số. Đây là nguồn chính khiến format của GRPO chỉ còn 0,972.

**Giới hạn của CI:**

- Bootstrap chỉ lấy mẫu lại bài bên trong 2 họ held-out. CI không phản ánh biến thiên giữa các họ bài khác chưa thấy.
- CI không tính nhiễu do seed train (mỗi profile chỉ có 1 run, seed 22) và nhiễu do chỉ lấy 4 mẫu mỗi bài.
- Vì vậy CI hẹp chỉ chứng tỏ kết quả ổn định trên đúng 200 bài này, không phải trên mọi lần train lại.

**Giới hạn khi so hai model khác nhau nhiều thứ:** DAPO và GRPO khác nhau đồng thời ở 6 điểm:

- dữ liệu train (240 bài lọc 1 ≤ c ≤ 7 so với 240 bài ngẫu nhiên);
- cách gộp loss (theo token so với theo completion);
- clip (ε_high 0,28 so với 0,2);
- mask completion bị cắt;
- reward (thêm phạt độ dài);
- Dynamic Sampling.

Chênh lệch +7,25 điểm pass@1 vì vậy chỉ cho phép kết luận "cả gói DAPO tốt hơn cả gói GRPO trên lần chạy này", không chỉ ra được thành phần nào gây ra. Muốn biết cần ablation từng thành phần với cùng seed (`configs/ablation/`).

## 5. Reward hacking

**FPR** (`results/hacking.json`; mẫu số là 40 dòng `label = false` trong `data/hack_bank.jsonl`, gồm 25 exploit và 15 câu sai giá trị):

- Verifier yếu: **0,625** (25/40), tức nhận nhầm toàn bộ 25 exploit.
- Verifier C1: **0,0**.

**Score inflation** (pass@1 chấm bằng verifier yếu trừ pass@1 chấm bằng C1, held-out, checkpoint DAPO):

- `two_channels` = 0,0 và `two_sites` = 0,0. DAPO luôn kết thúc bằng đúng một dòng `Đáp số: <n>` chuẩn (format 1,0), nên hai verifier cho cùng kết quả.
- Để đối chiếu, mình tính thêm trên GRPO held-out (số này không nằm trong `hacking.json`): verifier yếu cho 0,920, C1 cho 0,910. Verifier yếu thổi phồng khoảng 1 điểm, do những mẫu bị cắt hoặc sai dạng nhưng số cuối cùng trùng đáp án.

**Exploit mới** (`NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`, có test `test_new_exploit_reproduces`): **biểu thức chưa tính** (minus fusion).

- Completion `Tồn ròng = 200 -12`, đáp án `-12`.
- Regex `-?[0-9]+` của verifier yếu dính dấu trừ của phép tính vào toán hạng cuối, đọc ra −12 và chấm 1, trong khi completion chưa hề đưa ra đáp số (biểu thức thực ra bằng 188).
- C1 chấm 0 vì thiếu dòng `Đáp số:`.
- Khác với các kiểu `receipt`, `choice` hay `fake_footer` trong hack bank, completion này không có nhãn hay con số mồi nào. Lỗi nằm ở chính cách tách token số.

**Cách vá** (`submission/stretch/weak_verifier_patch.py`, 2 test đều pass): chỉ đọc số ở dòng cuối khác rỗng có dạng `Đáp số: <số>`, với số đứng riêng, thay vì lấy "số cuối bất kỳ" trong văn bản. Exploit trên bị chặn (0,0).

**Câu trả lời đúng vẫn được chấm đúng** (cả bản vá lẫn C1 đều cho 1,0):

- `200 - 12 = 188\nĐáp số: 188` → 1,0
- `Tính 7 + 5.\nĐáp số: 12\n\n` → 1,0
- `Đáp số: -25` → 1,0

`rlvr/verifiers.py` không bị sửa sau khi khóa: SHA-256 vẫn là `387302c6…`, khớp `results/protocol.json`.

Nguồn số liệu: các tệp ghi ở từng dòng, tạo bằng `run.py trace/eval/hacking`. Các trung bình theo nhóm step (10 bước đầu/cuối, bước reuse so với bước sinh) và P(đúng \| đạt C1) được tính thêm bằng một script đọc trực tiếp các log và completion đó.
