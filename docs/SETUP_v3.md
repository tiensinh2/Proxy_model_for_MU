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
| NegGrad | gradient ascent trên U; dừng khi retain acc giảm quá 5 điểm. (NegGrad+, thêm CE trên retain, là phụ.) |
| SCRUB | teacher là O; student luân phiên bước tối đa hóa KL với teacher trên U và bước tối thiểu hóa KL cộng CE trên retain. **Lấy siêu tham số theo bài gốc hoặc repo tham chiếu, kiểm tra lại** |
| SalUn | tính mặt nạ saliency từ độ lớn gradient của loss quên trên U, giữ top phần trăm trọng số (bài gốc dùng mặc định cho phân loại; **kiểm tra lại**), rồi random label trên U chỉ cập nhật trọng số trong mặt nạ |

**Siêu tham số:** lấy từ Optuna ở mục 3c (không dùng mặc định từ repo hay bài gốc nữa, vì mặc định cũ làm NegGrad/SCRUB NaN và SalUn mất 5–10 điểm), ghi vào `hparams.json`, dùng chung mọi chiến lược và cả hai dataset. **Không** dùng KL tới R để chỉnh. Lịch checkpoint theo mục 3b (dày từ bước 0, tối đa 60). Hạn chế ghi ở mục 9.

## 3b. Sửa lỗi bắt buộc từ lần chạy trước (làm trước khi chạy Optuna)
Lần chạy đầu: NegGrad và SCRUB bị **NaN** gần như mọi run (NegGrad A 10/14 NaN, các run còn lại sập TA −71 đến −74 điểm; NegGrad B 14/14 NaN; SCRUB 27/28 NaN), nên chưa có số nào dùng được. SalUn (lr 1e-2) mất 5–10 điểm TA ngay checkpoint đầu. Yêu cầu:
1. **Bảo vệ NaN:** kiểm tra `isfinite(loss)` mỗi bước; khi NaN thì dừng, **giữ checkpoint hữu hạn gần nhất** và ghi `stop_reason = nan`. Kiểm tra có đang dùng AMP fp16 không (tắt cho các bước tối đa hóa loss) và có `log(0)` trong SCRUB không (dùng `log_softmax`).
2. **Gradient clipping** (norm) cho NegGrad và SCRUB, là siêu tham số được tìm bằng Optuna.
3. **Checkpoint dày:** mỗi 1 bước trong 10 bước đầu, mỗi 5 bước tới bước 100, sau đó mỗi 25 bước, tối đa 60 checkpoint. Điều kiện dừng `retain_drop` kiểm tra tại mọi checkpoint.
4. **Báo trạng thái trung thực:** nếu một phương pháp có bất kỳ run NaN hoặc 0 checkpoint nào thì `summary.md` ghi `INVALID (n/N run NaN)` cho phương pháp đó ở dataset đó; không in "xong" và không tính vào ước lượng thời gian. Pipeline kết thúc với `lỗi: có` nếu có phương pháp INVALID.

## 3c. Tìm siêu tham số bằng Optuna
**Mục tiêu:** mỗi phương pháp một bộ siêu tham số duy nhất, chọn **không dùng R, R2, s_main, test acc hay F_test**, rồi **đóng băng** trước khi chạy bất kỳ chiến lược nào (mục 7). Không chỉnh lại sau khi thấy kết quả các chiến lược.

**Dữ liệu dùng cho tuning:** chạy trên chiến lược ALL (U = F), dataset A, seed 0. Hai tập mới, lưu lại và cố định (`split_seed` = 0):
- `tune_retain_idx.npy`: 5,000 mẫu từ D \ F, **không giao** với `retain_eval.npy`;
- đo forget acc trên các mẫu F_cal (đã có từ mục 2). Đây là mẫu thuộc U, không phải held-out.
Không dùng test 10,000 và không dùng `retain_eval.npy` khi tuning.

**Hàm mục tiêu (cần tối thiểu hóa):** chạy trial tới `max_steps`, đo mỗi checkpoint (mục 3b) hai số: `fa_cal` = forget acc trên F_cal theo `y_train`; `rdrop` = độ giảm acc trên `tune_retain_idx` so với O. Giá trị trial = **min của `fa_cal` trên các checkpoint có `rdrop` ≤ 2 điểm** (giá trị tại bước 0 là forget acc của O, nên mọi trial có giá trị ≤ giá trị đó). Hòa thì chọn trial ít bước hơn. Trial NaN hoặc không có checkpoint hợp lệ thì trả giá trị = forget acc của O và gọi `trial.set_user_attr('nan', True)`. Ý nghĩa: **quên nhiều nhất trong ngân sách utility 2 điểm**, nhất quán với cách so sánh cùng utility ở mục 5. Ngân sách 2 điểm là đề xuất của mình; bạn chốt.

Lưu ý hạn chế (ghi vào báo cáo): mục tiêu này không biết R nên có thể chọn bộ quên quá mức (forget acc thấp hơn R). Đây là chủ đích, vì dùng R để tune sẽ làm chiến lược chọn lọc trông tốt hơn một cách gián tiếp.

**Cấu hình Optuna:**
- `optuna.create_study(direction="minimize", sampler=TPESampler(seed=0), pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10), storage="sqlite:///{out}/optuna_{method}.db", load_if_exists=True)`; cài bằng `pip install optuna` nếu thiếu. Dùng storage để chạy tiếp sau khi hết giờ Kaggle.
- **Số trial và ngân sách thời gian:** dùng `study.optimize(..., n_trials=N, timeout=T)`, dừng khi chạm một trong hai. NegGrad N = 300, T = 30 phút; SCRUB N = 200, T = 60 phút; SalUn N = 150, T = 90 phút. Tổng Optuna tối đa khoảng 3 giờ. Số trial là cận trên; ghi số trial thực sự hoàn thành.
- Thời gian thực của một trial gồm cả eval ở mỗi checkpoint. Để eval rẻ, trong Optuna chỉ đánh giá trên **2,000 mẫu cố định** của `tune_retain_idx` và trên F_cal (không dùng cả 5,000), checkpoint dày chỉ ở 10 bước đầu rồi thưa theo mục 3b.
- **Chọn bộ cuối cùng:** lấy top-5 trial theo giá trị mục tiêu, **chạy lại mỗi bộ với 3 seed** trên ALL (A), chọn bộ có trung bình giá trị mục tiêu thấp nhất và không có seed nào NaN. Cách này tránh chọn nhầm bộ thắng do nhiễu một seed.
- Dùng `TPESampler(seed=0, multivariate=True)` và `n_startup_trials=20`.
- Prune khi NaN hoặc khi `rdrop` > 10 điểm.
- Không chạy song song nhiều trial trên cùng GPU (để thời gian ghi nhận được so sánh).

| Phương pháp | Không gian tìm kiếm |
|---|---|
| NegGrad | `lr` log-uniform 1e-6..1e-3; `momentum` {0, 0.9}; `clip_norm` log-uniform 0.1..10; `forget_bs` {32, 64, 128}; `max_steps` {100, 300, 1000} |
| SCRUB | `lr` log-uniform 1e-5..1e-3; `alpha` {0.1, 0.5, 1.0}; `gamma` {0.5, 0.99}; `T` {2, 4}; `clip_norm` log-uniform 0.1..10; `max_iters` {100, 300, 600}; `forget_bs`, `retain_bs` giữ như cũ |
| SalUn | `lr` log-uniform 1e-4..3e-2; `ratio` {0.3, 0.5, 0.7}; `max_steps` {100, 300, 600}; `forget_bs`, `retain_bs` giữ như cũ |

**Đầu ra:** `hparams.json` (bộ tốt nhất, cùng `n_trials`, `best_value`, hash commit), `optuna_trials_{method}.csv` (mọi trial: tham số, giá trị, trạng thái, `nan`), và đường `fa_cal` theo `rdrop` của bộ tốt nhất. Sau khi chọn (top-5, 3 seed, xem trên): ghi độ lệch giữa seed của bộ được chọn vào `summary.md`.

**Quy tắc kiểm tra sau Optuna (dừng và báo, không tự chạy tiếp):**
- tỉ lệ trial NaN > 50% hoặc bộ tốt nhất không đạt `fa_cal` thấp hơn O ít nhất 5 điểm: báo phương pháp đó là không tuning được, kèm bảng trial;
- bộ tốt nhất nằm sát biên không gian tìm kiếm: báo và mở rộng biên một lần (ghi rõ).

**Chi phí:** thời gian Optuna là chi phí của thí nghiệm, **không** tính vào T_total/T_retrain (mục 7b), nhưng ghi riêng trong `timing.csv` (`step = optuna`) và báo trong `summary.md`.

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

**Bảng báo cáo chính** (mỗi dataset × phương pháp × chiến lược, ở mức δ ∈ {0.5, 1, 2}): UA, RA, TA, MIA, Avg Gap, KL(R ‖ U), Leak_KL, OverForget_KL, T_total / T_retrain. Không bỏ cột nào chỉ vì kết quả xấu.

## 5. Cách so sánh (cùng utility)
Không so ở cùng số bước. Với mỗi (dataset, phương pháp, chiến lược): lấy checkpoint đầu tiên mà test acc giảm ≥ δ điểm, δ ∈ {0.5, 1, 2}; chưa đạt thì ghi "không đạt". Vẽ đường KL(R ‖ U) theo độ giảm test acc (Pareto) cho mọi chiến lược, mỗi phương pháp một hình. Khoảng tin cậy: bootstrap 2000 lần theo mẫu F_test, so ghép cặp giữa các chiến lược. Với chiến lược có 3 seed, báo cáo trung bình và khoảng giữa 3 seed.

## 6. Tiêu chí thành công (chốt trước khi chạy)
Cho δ = 1 điểm (0.5 và 2 là phụ). Một "ô" là (dataset ∈ {A, B}) × (phương pháp ∈ {NegGrad, SCRUB, SalUn}), tổng 6 ô.
- **P1:** KL(R ‖ U) của s_rs hoặc s_hybrid thấp hơn RAND cùng cỡ và thấp hơn conf_O, hiệu số có khoảng tin cậy không chứa 0.
- **P2:** không tệ hơn ALL quá 10% khoảng (KL(R ‖ O) − sàn nhiễu) cùng ô. Biên 10% là đề xuất của mình; bạn chốt trước khi chạy.
- **P3:** phần cải thiện = (KL_RAND − KL_S) / (KL_RAND − KL_ORACLE) ≥ 0.5.

Đạt tổng thể nếu P1, P2, P3 cùng đúng ở **ít nhất 5 trong 6 ô**. Báo cáo từng ô; không loại ô nào ra sau khi thấy kết quả.

Ba kết cục cần báo cáo trung thực: (a) đạt; (b) chọn lọc không hơn ALL ở cùng utility (lợi ích chỉ là bớt xử lý mẫu); (c) ORACLE cũng không hơn RAND (chọn mẫu không quan trọng với bài toán này).

## 7. Run và chi phí
Mỗi ô: ALL (1) + s_rs (3) + s_hybrid (3) + RAND (6) + conf_O (1) + ORACLE (1) = 15 run. Sáu ô là 90 run. Mình chưa có số đo thời gian một run (SCRUB và SalUn thường nặng hơn NegGrad); **đo run đầu tiên mỗi phương pháp, in ước lượng tổng và so với quota Kaggle trước khi chạy tiếp.** Nếu quota không đủ, giảm theo thứ tự: chạy 1 seed R_s thay cho 3 (ghi rõ), rồi chỉ chạy dataset A trước. Không tự bỏ ô sau khi thấy kết quả.

## 7b. Đo thời gian và chi phí so với retrain
Mục tiêu: tổng chi phí của cách chọn + unlearn so với **một lần retrain đầy đủ (R)**, đo cùng GPU, cùng phiên Kaggle.

**Cách đo (bắt buộc):**
- Dùng `time.perf_counter()` với `torch.cuda.synchronize()` trước và sau mỗi đoạn. **Chỉ tính thời gian train/inference của chính bước đó**; loại thời gian eval, lưu checkpoint, ghi file. Ghi vào `timing.csv` (cột: dataset, method, strategy, seed, step, seconds, gpu_name, commit).
- T_retrain = thời gian train R (50 epoch) của chính dataset đó trong lần chạy này. R2 chỉ dùng để xem độ lệch giữa hai lần đo.
- T_select cho chiến lược s_rs / s_hybrid = T_train(R_s, f = 0.2, **một seed**) + T_infer(R_s trên F) + T_infer(O trên F, nếu dùng KL). Ghi cả hai: một seed (cách dùng thực tế) và ba seed (cách ta chạy trong thí nghiệm). conf_O chỉ tốn T_infer(O trên F). RAND tốn 0. ALL tốn 0.
- T_unlearn = thời gian train cộng dồn tới checkpoint đạt mức utility δ ở mục 5 (không phải tới hết 30 checkpoint). Nếu không có checkpoint nào đạt δ thì ghi `not_reached`, không ngoại suy.
- T_total = T_select + T_unlearn. Báo **T_total / T_retrain** cho từng ô (dataset × phương pháp × chiến lược × δ), kèm trung vị và khoảng min–max qua seed. Không gộp giữa các phương pháp.

**Hai thứ phải nói rõ trong báo cáo:**
1. θ được hiệu chuẩn bằng R và R2 (mục 2), tức cần retrain đầy đủ. Chi phí này **không** nằm trong T_total vì nó là chi phí của thí nghiệm, không phải của quy trình thực tế; nhưng vì vậy T_total/T_retrain là chi phí của một quy trình cần một quy tắc chọn θ không cần R (ví dụ hạng cố định, chưa kiểm chứng). Ghi cả hai cách đọc, không chọn cách đẹp hơn.
2. ORACLE cần R và s_main nên **không có chi phí hợp lệ**, chỉ dùng làm mốc chất lượng.

**Tiêu chí chi phí (chốt trước):** chiến lược chọn được coi là có lợi về chi phí nếu T_total / T_retrain ≤ 0.30 (trần ban đầu) ở mức δ đang xét **và** đạt P1–P3 ở mục 6. Nếu chỉ đạt chất lượng mà T_total / T_retrain > 0.30 thì báo là không đạt chi phí. Cũng báo T_total của chiến lược chọn so với T_unlearn của ALL: chọn mẫu chỉ đáng khi T_select + T_unlearn(U) < T_unlearn(F) hoặc khi chất lượng hơn rõ ràng ở cùng utility.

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
- Siêu tham số tìm trên A bằng một seed và một mục tiêu (quên nhiều nhất trong ngân sách utility), dùng lại cho B; có thể không tối ưu cho B hoặc cho mục tiêu khác. Mục tiêu không biết R nên có thể chọn bộ quên quá mức.
- Ba forget set mỗi dataset nếu chạy hết mục 8 (không phải ba model O độc lập hoàn toàn: cùng recipe, khác tập F và seed); một model O, siêu tham số chọn trên ALL nên có thể bất lợi cho chiến lược khác.
- Điểm chọn (s_rs, s_hybrid) được phát hiện sau khi xem kết quả v2; v3 là lần kiểm chứng đầu tiên trên nhiệm vụ unlearn thật.
