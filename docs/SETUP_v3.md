# Đặc tả v3: unlearn chỉ trên các mẫu được phân loại "cần quên"

Bản này **bổ sung** cho v1 (`setup_neighbor_proxy_kaggle.md`) và v2 (`setup_v2_natural_data.md`). Phần nào không nói khác thì giữ nguyên: cấu trúc repo, cách chạy Kaggle, recipe train, công thức KL, bootstrap, quy tắc commit, output riêng cho từng thí nghiệm. Chỗ nào không chạy được thì **dừng và báo**, không tự đổi thiết kế, không điền số chưa chạy.

## 0. Câu hỏi
v2 cho thấy R_s (train trên 20% retain, chi phí khoảng 0.23 một retrain) phân loại mẫu forget thành "cần quên" (O khác R nhiều) và "không cần quên" ở mức balanced accuracy khoảng 0.75–0.88. v3 hỏi: **nếu chỉ unlearn trên các mẫu được phân loại là "cần quên", model sau unlearn có gần retrain hơn, ở cùng mức hao hụt utility, so với unlearn cả F, hoặc unlearn một tập ngẫu nhiên cùng cỡ, hoặc chọn theo confidence của O?** Thử với ba phương pháp: NegGrad, SCRUB, SalUn.

- **H4:** tập được phân loại cho KL(R ‖ U) thấp hơn tập ngẫu nhiên cùng cỡ, ở cùng mức giảm test acc.
- **H5:** không tệ hơn unlearn cả F (trong biên chốt trước) và gần ORACLE.
- **H6:** hơn chọn theo confidence thấp của O (kiểu PeriUn).
- Kết quả có thể khác nhau theo phương pháp; báo cáo từng phương pháp riêng, không gộp.

Điều này **không** chứng minh xóa dữ liệu theo yêu cầu quyền riêng tư (mục 9).

## 1. Pipeline một luồng (không cần output notebook trước)
v3 **tự train lại mọi thứ nó cần** trong cùng một lần chạy. Lý do: dùng lại O, R, R2, R_s của v2 buộc phải đính kèm output cũ vào Kaggle và có rủi ro lệch (θ và s_hybrid phụ thuộc đúng O đó; khác commit, split hay seed là sai âm thầm). Tự train tốn thêm khoảng 42 phút GPU mỗi dataset nhưng nhất quán.

Một lệnh duy nhất:
`python run.py --exp v3 --datasets A,B --out /kaggle/working/v3 [--time-budget-hours 11]`

Luồng cho mỗi dataset (A: CIFAR-100 F ngẫu nhiên; B: CIFAR-100N), mỗi bước ghi `DONE_<bước>` và **tự bỏ qua nếu đã có**:
1. split (|F| = 500, `split_seed` = 0, lưu `retain_eval.npy`: 10,000 mẫu cố định từ D \ F) và kiểm tra tính toàn vẹn dữ liệu;
2. train O, R, R2 (50 epoch, recipe v2);
3. train R_s (`rand`, f = 0.2, seed 0, 1, 2);
4. tính scores (s_main, s_rs, s_hybrid, s_conf_O), θ trên F_cal, chọn tập U cho từng chiến lược (mục 2);
4b. **(chỉ A, một lần)** Optuna cho từng phương pháp (mục 3c), ghi `hparams.json`, đóng băng; B dùng lại bộ đã chọn;
5. unlearn 15 run mỗi phương pháp (mục 3, 7);
6. đánh giá (mục 4–6) và ghi `report.md`, `summary.md`.

Quy tắc không chặn:
- lỗi toàn vẹn dữ liệu (|F| sai, split không khớp) → ghi `STOPPED_<dataset>.txt`, **chạy tiếp dataset còn lại**;
- vấn đề chất lượng (test acc O hoặc R thấp bất thường, R và R2 lệch nhau nhiều) → chỉ **gắn cờ trong `summary.md`**, không dừng;
- timing: chạy R, R_s và các run unlearn **không song song với job khác trên cùng GPU** (để thời gian so sánh được); ghi `gpu_name`;
- `--reuse <dir>` là tùy chọn: chỉ dùng khi hash commit, split và seed khớp hoàn toàn, nếu không thì train lại;
- `--time-budget-hours`: khi gần hết giờ, hoàn tất bước đang chạy, ghi `RESUME.md` rồi thoát sạch. `/kaggle/working` **không giữ lại giữa các phiên**; muốn chạy tiếp phải lưu output phiên trước thành dataset Kaggle và truyền vào `--reuse`.

Utility: test acc trên CIFAR-100 test (10,000, nhãn sạch) và retain acc trên `retain_eval.npy`.

Notebook chỉ một cell: clone repo, checkout `REF`, chạy lệnh trên.

## 2. Chọn tập "cần quên" bằng bộ phân loại
Điểm cao nghĩa là "cần quên". Nhãn đáp án để hiệu chuẩn: s_main ≥ 0.5 (như phân tích ở v2).

**Bộ phân loại cho điểm S và seed k của R_s:** U(S, k) = { z ∈ F : S_k(z) ≥ θ }, với θ chọn trên **F_cal** để cực đại balanced accuracy khi dự đoán nhãn đáp án, rồi **giữ nguyên**. Mọi điểm S tính từ logits đã lưu, không dùng R hay R2 (trừ ORACLE). Unlearn chạy trên U lấy từ **cả F**; **đánh giá chính chỉ trên F_test (250 mẫu)** để θ không rò rỉ vào số báo cáo.

| Chiến lược | Tập unlearn | Số lần mỗi (dataset, phương pháp) |
|---|---|---|
| ALL | cả F (500) | 1 |
| s_rs | U(s_rs, k), k = 0, 1, 2 | 3 |
| s_hybrid | U(s_hybrid, k), k = 0, 1, 2 | 3 |
| RAND(S, k) | tập ngẫu nhiên **cùng cỡ** với U(S, k), rng theo k, cho S ∈ {s_rs, s_hybrid} | 6 |
| conf_O | { z : 1 − p_O(y_train) ≥ θ } (θ hiệu chuẩn cùng cách; kiểu PeriUn) | 1 |
| ORACLE | { z : s_main ≥ 0.5 } (cần R, R2; chỉ làm cận trên) | 1 |

Mẫu F không thuộc tập unlearn **không tham gia** quá trình (không là forget, không là retain). Biến thể đưa chúng vào retain chỉ là phụ.

**Chi phí chọn lọc cần ghi trung thực:** mỗi lần chọn dùng **một** seed R_s (khoảng 0.23 một retrain). Hiệu chuẩn θ cần nhãn đáp án từ R và R2, thứ không có ngoài thực tế; ghi rõ điều này (mục 9). Phụ: chọn theo hạng cố định top-m (m = 100, 200) thay cho θ, để không phụ thuộc R.

## 3. Phương pháp unlearn
Tất cả bắt đầu từ trọng số O, forget set = tập unlearn U (hoặc F với ALL), retain = D \ F. **Dùng lại cài đặt từ bản benchmark trước của bạn (repo REGUN) cho NegGrad, SCRUB và SalUn** nếu có, cùng quy ước siêu tham số.

| Phương pháp | Mô tả và việc cần kiểm tra |
|---|---|
| NegGrad | gradient ascent trên U; chạy đủ số bước của mục 5 (không dừng theo retain acc). (NegGrad+, thêm CE trên retain, là phụ.) |
| SCRUB | teacher là O; student luân phiên bước tối đa hóa KL với teacher trên U và bước tối thiểu hóa KL cộng CE trên retain. **Lấy siêu tham số theo bài gốc hoặc repo tham chiếu, kiểm tra lại** |
| SalUn | tính mặt nạ saliency từ độ lớn gradient của loss quên trên U, giữ top phần trăm trọng số (bài gốc dùng mặc định cho phân loại; **kiểm tra lại**), rồi random label trên U chỉ cập nhật trọng số trong mặt nạ |

**Siêu tham số:** lấy từ Optuna ở mục 3c (không dùng mặc định từ repo hay bài gốc nữa, vì mặc định cũ làm NegGrad/SCRUB NaN và SalUn mất 5–10 điểm), ghi vào `hparams.json`, dùng chung mọi chiến lược và cả hai dataset. **Không** dùng KL tới R để chỉnh. Lịch checkpoint theo mục 3b (dày từ bước 0, tối đa 60). Hạn chế ghi ở mục 9.

## 3b. Sửa lỗi bắt buộc từ lần chạy trước (làm trước khi chạy Optuna)
Lần chạy đầu: NegGrad và SCRUB bị **NaN** gần như mọi run (NegGrad A 10/14 NaN, các run còn lại sập TA −71 đến −74 điểm; NegGrad B 14/14 NaN; SCRUB 27/28 NaN), nên chưa có số nào dùng được. SalUn (lr 1e-2) mất 5–10 điểm TA ngay checkpoint đầu. Yêu cầu:
1. **Bảo vệ NaN:** kiểm tra `isfinite(loss)` mỗi bước; khi NaN thì dừng, **giữ checkpoint hữu hạn gần nhất** và ghi `stop_reason = nan`. Kiểm tra có đang dùng AMP fp16 không (tắt cho các bước tối đa hóa loss) và có `log(0)` trong SCRUB không (dùng `log_softmax`).
2. **Gradient clipping** (norm) cho NegGrad và SCRUB, là siêu tham số được tìm bằng Optuna.
3. **Checkpoint dày:** mỗi 1 bước trong 10 bước đầu, mỗi 5 bước tới bước 100, sau đó mỗi 25 bước, tối đa 60 checkpoint. Không có điều kiện dừng theo `retain_drop` hay TA (mục 5); chỉ đo và ghi. Lịch checkpoint phải chứa các mốc `{0.25, 0.5, 0.75, 1.0, 1.5} × T*` của phương pháp.
4. **Báo trạng thái trung thực:** nếu một phương pháp có bất kỳ run NaN hoặc 0 checkpoint nào thì `summary.md` ghi `INVALID (n/N run NaN)` cho phương pháp đó ở dataset đó; không in "xong" và không tính vào ước lượng thời gian. Pipeline kết thúc với `lỗi: có` nếu có phương pháp INVALID.

## 3c. Tìm siêu tham số bằng Optuna (bản sửa sau lần Optuna đầu)
**Vì sao sửa:** lần Optuna đầu (mục tiêu "quên nhiều nhất trong ngân sách mất 2 điểm retain") chỉ quên được 3.6–6 điểm cho cả ba phương pháp, SalUn có 0 trial hoàn tất (lr chạm cận dưới 1e-4, retain tụt hơn 10 điểm sau 15–20 bước), SCRUB có `alpha` và `clip_norm` sát biên, NegGrad và SCRUB chạm timeout. Mục tiêu đó cũng không phải cách thông thường của các benchmark unlearning (tuning để **gần R**, đo bằng Avg Gap).

**Nguyên tắc mới (cần ghi trong báo cáo):** tuning **có dùng R** (như các benchmark), chạy trên chiến lược **ALL** ở A, seed 0, rồi đóng băng. Tuning trên ALL cho ALL một baseline mạnh nhất có thể, nên nếu chọn lọc vẫn hơn ALL thì kết luận chắc hơn. Đây là kết quả benchmark, không phải quy trình triển khai (triển khai không có R). Hạn chế: có thể thiên về cấu hình hợp với ALL (mục 9).

**Dữ liệu cho tuning (cố định, `split_seed` = 0):** `tune_retain_idx.npy` (5,000 mẫu từ D \ F, không giao `retain_eval.npy`) và `tune_test_idx.npy` (2,000 mẫu của test CIFAR-100, **bị loại khỏi TA báo cáo**; TA cuối báo trên 8,000 mẫu còn lại). Mốc của R (UA, RA, TA, MIA) tính một lần trên F_cal, `tune_retain_idx`, `tune_test_idx`.

**Hàm mục tiêu (tối thiểu hóa):** với mỗi checkpoint của trial, tính **Avg Gap** = trung bình của |ΔUA| (trên F_cal), |ΔRA| (trên `tune_retain_idx`), |ΔTA| (trên `tune_test_idx`), |ΔMIA| so với R. Giá trị trial = **min Avg Gap qua các checkpoint**, chỉ xét checkpoint có TA giảm ≤ 5 điểm so với O (ràng buộc cứng). Trial NaN hoặc không có checkpoint hợp lệ: trả Avg Gap của O. Ghi thêm KL(R ‖ U) trên F_cal làm chỉ số phụ (`user_attr`). Báo Avg Gap của O làm mốc "không làm gì".

**Cấu hình:** `TPESampler(seed=0, multivariate=True, n_startup_trials=20)`; `study.enqueue_trial()` đưa cấu hình mặc định của REGUN làm trial đầu tiên (dùng làm baseline); storage sqlite để chạy tiếp. **Pruner chỉ cắt khi NaN hoặc TA giảm > 15 điểm** (bỏ median pruner vì lần đầu cắt 59/83 trial SCRUB có thể là trial lr nhỏ cần nhiều bước). Không chạy song song trên cùng GPU. Số trial: NegGrad 300 (timeout 60 phút), SCRUB 200 (timeout 90 phút), SalUn 300 (timeout 90 phút).

**Không gian tìm kiếm (đã nới biên theo kết quả lần đầu):**
| Phương pháp | Tham số |
|---|---|
| chung | `bn_mode` ∈ {train, eval} (kiểm tra giả thuyết BatchNorm ở chế độ train làm lệch thống kê; `eval` khóa BN trong lúc unlearn) |
| NegGrad | `lr` log 1e-6..1e-3; `momentum` {0, 0.9}; `clip_norm` log 0.05..5; `forget_bs` {32, 64, 128}; `max_steps` {100, 300, 1000} |
| SCRUB | `lr` log 1e-5..1e-3; `alpha` {0.01, 0.03, 0.1, 0.5}; `gamma` {0.5, 0.99}; `T` {2, 4}; `clip_norm` log 0.5..50; `max_iters` {100, 300, 600} |
| SalUn | `lr` log 1e-6..1e-3; `ratio` {0.3, 0.5, 0.7}; `clip_norm` log 0.1..10 (mới); `max_steps` {100, 300, 600} |

**Chẩn đoán trước Optuna (5 phút, in vào `diag.md`):** (1) NegGrad trên ALL với lr mặc định cũ: in loss, norm gradient và retain acc mỗi bước (xem NaN bắt đầu ở đâu); (2) lr = 0 nhưng forward ở chế độ train 50 bước, đo retain acc (nếu tụt thì BN là nguyên nhân).

**Đầu ra:** `hparams.json`, `optuna_trials_{method}.csv`, đường Avg Gap theo checkpoint của bộ tốt nhất, `diag.md`. Sau khi chọn: lấy top-5, chạy lại 3 seed trên ALL (A), chọn bộ có Avg Gap trung bình thấp nhất không có seed NaN; ghi độ lệch giữa seed.

**Dừng và báo (không tự chạy tiếp) nếu:** tỉ lệ trial NaN > 50%; bộ tốt nhất không có Avg Gap thấp hơn của O ít nhất 20%; bộ tốt nhất sát biên không gian tìm kiếm (một lần mở biên, ghi rõ); trial mặc định REGUN tốt hơn mọi trial khác (ghi lại).

**Chi phí:** Optuna là chi phí thí nghiệm, ghi riêng trong `timing.csv` (`step = optuna`), không tính vào T_total/T_retrain.

## 4. Metric (mỗi checkpoint)
Reference là R (R2 để ước lượng sàn nhiễu). Tính trên F_test, tách nhóm `need` (s_main ≥ 0.5) và `noneed`, và theo `selected`/`unselected`.
1. **KL(R ‖ U)** trung bình (100 lớp, từ logits, float64).
2. **Leak_KL** = mean trên `need` của 1[p_U(y) > p_R(y)] · kl(p_R(y) ‖ p_U(y)); **OverForget_KL** = mean trên `noneed` của 1[p_U(y) < p_R(y)] · kl(p_R(y) ‖ p_U(y)); kl là KL nhị phân trên nhãn y_train như ở v1.
3. **Chỉ số unlearning chuẩn** (để so được với các bài benchmark; tính cho mọi checkpoint và mọi chiến lược, và **luôn tính trên toàn bộ F_test**, không chỉ trên mẫu được chọn, vì "không chọn" cũng là một lựa chọn cần bị đánh giá):
   - **UA (forget acc):** accuracy trên F_test theo `y_train` (nhãn đã dùng khi train O). Báo thêm UA = 1 − forget acc như quy ước của SalUn/Fan et al. Với B báo thêm forget acc theo nhãn sạch `y_clean`. Báo riêng cho `selected`, `unselected`, `need`, `noneed`.
   - **RA (retain acc)** trên `retain_eval.npy`; **TA (test acc)** trên test 10,000.
   - **MIA-efficacy:** bộ phân loại membership (logistic regression trên entropy hoặc loss, kiểu SalUn/Jia et al.) huấn luyện phân biệt retain và test, rồi báo tỉ lệ mẫu F_test bị phân loại là "không thuộc train". Lấy 500 mẫu test cố định (`mia_test_idx.npy`, không giao với test dùng cho TA) và 500 mẫu retain cố định để huấn luyện bộ phân loại; seed cố định.
   - **Gap tới retrain:** |UA_U − UA_R|, |RA_U − RA_R|, |TA_U − TA_R|, |MIA_U − MIA_R|, và **Avg Gap** = trung bình bốn số đó. Đây là chỉ số tổng hợp chuẩn của benchmark; mốc là R, R2 cho sàn nhiễu.
   - **Khoảng cách đầu ra trên F_test tới R:** JS divergence trung bình và activation distance (L2 giữa softmax của U và R). KL(R ‖ U) ở mục 1 là phiên bản KL của cùng ý tưởng.
   - **Giá trị của O** (U = O) và của R, R2 trong cùng bảng để thấy điểm xuất phát và đích.
4. **Utility:** độ giảm TA, RA so với O (dùng cho mục 5).
5. **Sàn nhiễu:** mọi số ở trên khi coi R2 là "U". **Điểm xuất phát:** khi U = O.
6. (An toàn) AUROC membership dựa trên loss giữa mẫu F không được chọn và mẫu test, so U với R (mục 9).

Lưu mỗi checkpoint: logits F (500 × 100), logits 500 mẫu MIA-test và 500 mẫu MIA-retain, và các số UA/RA/TA. Không lưu logits toàn bộ test hay retain; TA, RA tính tại chỗ rồi chỉ lưu số.

**Bảng báo cáo chính** (mỗi dataset × phương pháp × chiến lược, ở mốc 1.0 T*, kèm 4 mốc phụ ở mục 5): UA, RA, TA, MIA, Avg Gap, KL(R ‖ U), Leak_KL, OverForget_KL, T_total / T_retrain. Không bỏ cột nào chỉ vì kết quả xấu.

## 5. Cách so sánh: ngân sách bước cố định (thay cho cổng "đạt δ")
**Bỏ cổng dừng theo độ giảm TA.** Cổng cũ (dừng ở checkpoint đầu tiên TA giảm ≥ δ) bị bỏ vì: (i) trộn tốc độ với chất lượng, các chiến lược dừng ở số bước rất khác nhau; (ii) dùng TA làm tín hiệu dừng, nếu đo trên test báo cáo thì dùng held-out để quyết định unlearn; (iii) nhiễu, một checkpoint đầu tiên vượt ngưỡng làm điểm dừng nhảy.

**Quy tắc:** trong cùng một (dataset, phương pháp), mọi chiến lược (ALL, ORACLE, RAND, s_rs, s_hybrid, conf_O, ...) dùng **cùng hparams, cùng batch size, cùng seed unlearn, và chạy đúng cùng số bước** `T_max = 1.5 × T*`. Không có điều kiện dừng nào theo TA hay retain. Chỉ dừng sớm khi loss NaN (giữ checkpoint hữu hạn gần nhất, ghi `stop_reason = nan`).

**Mốc đánh giá (5 mốc, theo từng phương pháp):** `{0.25, 0.5, 0.75, 1.0, 1.5} × T*`, làm tròn lên bội của 5 bước, bắt buộc nằm trong lịch checkpoint (mục 3b).
- `T*` của phương pháp m = `best_step` của bộ hparams đã đóng băng ở mục 3c, lấy trung vị trên 3 seed chạy lại ALL (A). Ước lượng sơ bộ từ tune curve: NegGrad ≈ 75 (đường cong dừng ở 75, kiểm tra lại từ trial), SalUn ≈ 95, SCRUB ≈ 350 (vẫn còn đang giảm ở 350, kiểm tra `max_iters` đủ để chạy tới 1.5 T*). Coder lấy số thật từ `optuna_trials_*.csv`, **không** dùng các số ước lượng này.
- `T*` được **chốt và ghi vào `hparams.json` trước khi chạy bất kỳ chiến lược chọn nào** (s_rs, s_hybrid, conf_O, RAND, ORACLE). Mốc **1.0 T*** là **mốc chính**; các mốc còn lại là phụ để xem tính bền.
- Thiên lệch cần ghi: `T*` rút ra từ ALL (mục 9), nên mốc chính có thể có lợi cho ALL. Hai mốc 0.75 và 1.5 T* kiểm tra điều đó.

**Số seed:** mọi chiến lược chạy 3 seed unlearn (ALL, ORACLE, conf_O cũng vậy, không còn 1 run). Với chiến lược chọn bằng R_s, seed unlearn i ghép với seed R_s i (cùng khởi tạo, cùng thứ tự batch với ALL seed i). So sánh theo **hiệu số ghép cặp** theo seed (s_hybrid − ALL, s_hybrid − conf_O, s_hybrid − RAND), bootstrap 2000 lần theo mẫu F_test và theo seed. Báo cáo trung bình ± std theo seed cho **mọi** hàng, kể cả ALL.

**Biến thể phụ (cùng utility, nội suy):** với δ ∈ {1, 2, 3, 5} điểm, nội suy trên đường cong giá trị chỉ số tại TA drop = δ, trong đó TA drop đo trên `tune_test_idx` (2,000 mẫu, không phải test báo cáo). Chỉ là phân tích phụ. Có thể thêm "tốt nhất trong các checkpoint có TA drop ≤ δ" làm cận trên, ghi rõ nó dùng R để chọn checkpoint và áp dụng giống nhau cho mọi chiến lược.

**Biến thể phụ (cùng số epoch):** ALL (500 mẫu) thấy mỗi mẫu ít lần hơn tập đã chọn (khoảng 250 mẫu) khi cùng số bước và cùng batch size; đây là hiệu ứng thật của việc chọn nên giữ ở so sánh chính. Chạy thêm một biến thể cùng số epoch trên forget set để tách hiệu ứng này, chỉ báo cáo ở mốc 1.0 T*.

**Đường cong:** với mỗi phương pháp, vẽ KL(R ‖ U), Avg Gap, forget acc và OverForget_KL theo số bước và theo TA drop, mỗi chiến lược một đường, kèm vùng min–max giữa 3 seed.

**Bảng cấu hình mỗi run (bắt buộc):** `report_table` và `runs.csv` có đủ cột: dataset, phương pháp, chiến lược, seed R_s, seed unlearn, lr, momentum, wd, clip, bn_mode, ratio hoặc alpha, T*, số bước, TA drop (tune_test), stop_reason. Không có cột này thì không so sánh được cùng hparams.

## 6. Tiêu chí thành công (chốt trước khi chạy)
**Mục tiêu đã chốt (bạn xác nhận):** chọn lọc phải **tốt hơn ALL** ở cùng utility; **không** đòi U gần R, vì khoảng cách tới R với phương pháp xấp xỉ vốn rất lớn. R chỉ là mốc để đo, không phải đích.

Mọi so sánh ở **mốc chính 1.0 T*** (mục 5; các mốc khác là phụ). Một "ô" là (dataset ∈ {A, B}) × (phương pháp ∈ {NegGrad, SCRUB, SalUn}), tổng 6 ô, mỗi ô tính trên từng forget set rồi tổng hợp. Chỉ số chính: **KL(R ‖ U)** và **Avg Gap** (mục 4). Cả hai phải cùng chiều.
- **P1 (chính): hơn ALL.** KL(R ‖ U) và Avg Gap của s_rs hoặc s_hybrid thấp hơn ALL, hiệu số có khoảng tin cậy không chứa 0, ở cùng số bước (mốc 1.0 T*), tính theo hiệu số ghép cặp 3 seed.
- **P2: hơn RAND cùng cỡ** (chứng tỏ lợi ích đến từ chọn đúng mẫu, không chỉ từ chọn ít mẫu hơn), cùng điều kiện khoảng tin cậy.
- **P3 (chi phí):** T_total / T_retrain ≤ 0.30 (mục 7b). ALL chỉ tốn ≈ 0.006 retrain, nên phải ghi rõ s_rs đắt hơn ALL khoảng 40 lần và chất lượng hơn bao nhiêu.
- **P4 (báo cáo, không phải điều kiện đạt):** so với conf_O (khoảng tin cậy ghép cặp). Nếu s_rs không hơn conf_O có ý nghĩa thì kết luận ghi là "chọn lọc giúp, còn R_s chưa chứng minh được hơn cách chọn theo confidence của O".
- **Phụ:** (KL_RAND − KL_S) / (KL_RAND − KL_ORACLE) ≥ 0.5, tức là gần ORACLE.

Đạt tổng thể nếu P1, P2, P3 cùng đúng ở **ít nhất 5 trong 6 ô**. Báo cáo từng ô; không loại ô nào ra sau khi thấy kết quả.

Kết cục cần báo cáo trung thực: (a) đạt; (b) chọn lọc không hơn ALL ở cùng utility; (c) ORACLE cũng không hơn RAND (chọn mẫu không quan trọng); (d) hơn ALL nhưng không hơn conf_O (P4).

Lưu ý: khi F gần như toàn mẫu cần quên (B: khoảng 80% need), ALL gần giống tập chọn, nên lợi ích dự kiến nhỏ hơn ở B so với A. Điều này không phải lỗi thiết kế, cần ghi nhận khi diễn giải.

## 7. Run và chi phí
Mỗi ô: ALL (3 seed unlearn) + s_rs (3) + s_hybrid (3) + RAND (6) + conf_O (3) + ORACLE (3) = 21 run, mỗi run chạy đủ 1.5 T* bước, đánh giá ở 5 mốc cộng lịch dày. Sáu ô là 126 run (SalUn ≈ 100 s mỗi run ở T*≈95 → khoảng 150 s tới 1.5 T*; SCRUB với T*≈350 nặng hơn, đo run đầu tiên). Mình chưa có số đo thời gian một run (SCRUB và SalUn thường nặng hơn NegGrad); **đo run đầu tiên mỗi phương pháp, in ước lượng tổng và so với quota Kaggle trước khi chạy tiếp.** Nếu quota không đủ, giảm theo thứ tự: chạy 1 seed R_s thay cho 3 (ghi rõ), rồi chỉ chạy dataset A trước. Không tự bỏ ô sau khi thấy kết quả.

## 7b. Đo thời gian và chi phí so với retrain
Mục tiêu: tổng chi phí của cách chọn + unlearn so với **một lần retrain đầy đủ (R)**, đo cùng GPU, cùng phiên Kaggle.

**Cách đo (bắt buộc):**
- Dùng `time.perf_counter()` với `torch.cuda.synchronize()` trước và sau mỗi đoạn. **Chỉ tính thời gian train/inference của chính bước đó**; loại thời gian eval, lưu checkpoint, ghi file. Ghi vào `timing.csv` (cột: dataset, method, strategy, seed, step, seconds, gpu_name, commit).
- T_retrain = thời gian train R (50 epoch) của chính dataset đó trong lần chạy này. R2 chỉ dùng để xem độ lệch giữa hai lần đo.
- T_select cho chiến lược s_rs / s_hybrid = T_train(R_s, f = 0.2, **một seed**) + T_infer(R_s trên F) + T_infer(O trên F, nếu dùng KL). Ghi cả hai: một seed (cách dùng thực tế) và ba seed (cách ta chạy trong thí nghiệm). conf_O chỉ tốn T_infer(O trên F). RAND tốn 0. ALL tốn 0.
- T_unlearn = thời gian train cộng dồn tới mốc 1.0 T* (không phải tới 1.5 T*); ghi thêm thời gian tới các mốc phụ. Không ngoại suy.
- T_total = T_select + T_unlearn. Báo **T_total / T_retrain** cho từng ô (dataset × phương pháp × chiến lược × mốc), kèm trung vị và khoảng min–max qua seed. Không gộp giữa các phương pháp.

**Hai thứ phải nói rõ trong báo cáo:**
1. θ được hiệu chuẩn bằng R và R2 (mục 2), tức cần retrain đầy đủ. Chi phí này **không** nằm trong T_total vì nó là chi phí của thí nghiệm, không phải của quy trình thực tế; nhưng vì vậy T_total/T_retrain là chi phí của một quy trình cần một quy tắc chọn θ không cần R (ví dụ hạng cố định, chưa kiểm chứng). Ghi cả hai cách đọc, không chọn cách đẹp hơn.
2. ORACLE cần R và s_main nên **không có chi phí hợp lệ**, chỉ dùng làm mốc chất lượng.

**Tiêu chí chi phí (chốt trước):** chiến lược chọn được coi là có lợi về chi phí nếu T_total / T_retrain ≤ 0.30 (trần ban đầu) ở mốc 1.0 T* **và** đạt P1–P3 ở mục 6. Nếu chỉ đạt chất lượng mà T_total / T_retrain > 0.30 thì báo là không đạt chi phí. Cũng báo T_total của chiến lược chọn so với T_unlearn của ALL: chọn mẫu chỉ đáng khi T_select + T_unlearn(U) < T_unlearn(F) hoặc khi chất lượng hơn rõ ràng ở cùng utility.

Lưu ý: nhiều phương pháp unlearn chạy ít bước hơn retrain nhiều lần, nên T_select (một R_s ≈ 0.23 retrain) có thể lớn hơn bản thân T_unlearn. Nếu vậy, T_total/T_retrain sẽ bị T_select chi phối; tách riêng hai cột để thấy rõ.

## 8. Thứ tự, thời gian và cách dùng hết quota phiên
Lần chạy đầu (1 forget set, A và B) mất khoảng 3 giờ trên T4 trong phiên 11 giờ, nên còn dư khoảng 8 giờ. Dùng phần dư theo thứ tự ưu tiên dưới đây (Optuna nay chiếm khoảng 3 giờ, nên **forget set 2 là mục đầu tiên bị bỏ nếu thiếu giờ**, rồi tới forget set 1), **mỗi mục là một bước độc lập có `DONE`, dừng sạch khi `--time-budget-hours` còn dưới 30 phút**:

1. **Sửa lỗi và Optuna (mục 3b, 3c):** tối đa khoảng 3 giờ cho Optuna (theo `timeout`), cộng top-5 × 3 seed chạy lại.
2. **Chạy lại 90 run unlearn của forget set 0** với siêu tham số mới. Dùng lại O, R, R2, R_s đã train **chỉ khi** hash commit, split và seed khớp (`--reuse`); nếu không khớp thì train lại.
3. **ALL và conf_O chạy 3 seed unlearn** (trước đó chỉ 1 seed), để có khoảng giữa các seed cho cả hai baseline mạnh nhất. Tốn thêm vài phút.
4. **Forget set 1 và 2** (`split_seed` = 1, 2) cho cả A và B: mỗi cặp (forget set, dataset) cần train lại O, R, R2, R_s (khoảng 42 phút) cộng khoảng 25 phút SalUn và vài phút cho NegGrad, SCRUB. Ước tính thô khoảng 2.4 giờ cho mỗi forget set ở cả hai dataset, khoảng 5 giờ cho cả hai forget set thêm. **Dùng lại hparams của forget set 0**, không chạy lại Optuna.
5. Nếu vẫn dư: forget set 3, rồi mới nghĩ tới dataset khác.

Báo cáo cuối tổng hợp qua các forget set: trung bình, độ lệch và số ô đạt P1–P3 theo từng forget set; không đổi tiêu chí mục 6 sau khi thấy số.

Các ước tính thời gian trên là thô (dựa trên 42 phút train mỗi dataset và 100 giây mỗi run SalUn lần trước); lịch checkpoint dày hơn và số bước mới của Optuna có thể làm thay đổi, nên in thời gian thực sau mỗi bước.

Kiểm tra tự động: smoke 1 bước đầu pipeline (`smoke = False` ở bản thật); ORACLE không được kém RAND ở ô đầu tiên (nếu kém thì gắn cờ trong `summary.md`, vẫn chạy tiếp).

## 9. Giới hạn cần ghi
- **Không phải xóa theo yêu cầu quyền riêng tư.** Mẫu không được chọn vẫn nằm trong dữ liệu đã train; "không cần quên" chỉ nghĩa là đầu ra của O gần R trên mẫu đó. Kiểm tra membership ở mục 4 là bước an toàn tối thiểu, không phải chứng nhận.
- "Cần quên" định nghĩa bằng KL với ngưỡng 0.5 từ R và R2; θ hiệu chuẩn bằng chúng. Ngoài thực tế cần một quy tắc khác (ví dụ chọn theo hạng cố định ở phụ lục mục 2); chưa kiểm chứng.
- Siêu tham số tìm trên A, chiến lược ALL, một seed, theo Avg Gap tới R (có dùng R, như các benchmark), dùng lại cho B; có thể thiên về cấu hình hợp với ALL và không tối ưu cho B. Quy trình triển khai không có R nên không áp dụng cách tuning này.
- Ba forget set mỗi dataset nếu chạy hết mục 8 (không phải ba model O độc lập hoàn toàn: cùng recipe, khác tập F và seed); một model O, siêu tham số chọn trên ALL nên có thể bất lợi cho chiến lược khác.
- Điểm chọn (s_rs, s_hybrid) được phát hiện sau khi xem kết quả v2; v3 là lần kiểm chứng đầu tiên trên nhiệm vụ unlearn thật.
