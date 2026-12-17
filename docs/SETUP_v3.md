# Đặc tả v3.1: unlearn chỉ trên các mẫu được phân loại "cần quên" (không dùng retrain R để chọn mẫu hay tuning)

Bản này **bổ sung** cho v1 (`setup_neighbor_proxy_kaggle.md`) và v2 (`setup_v2_natural_data.md`). Phần nào không nói khác thì giữ nguyên: cấu trúc repo, cách chạy Kaggle, recipe train, công thức KL, bootstrap, quy tắc commit, output riêng cho từng thí nghiệm. Chỗ nào không chạy được thì **dừng và báo**, không tự đổi thiết kế, không điền số chưa chạy.

## 0. Câu hỏi
v2 cho thấy R_s (train trên 20% retain, chi phí khoảng 0.23 một retrain) phân loại mẫu forget thành "cần quên" (O khác R nhiều) và "không cần quên" ở mức balanced accuracy khoảng 0.75–0.88. v3 hỏi: **nếu chỉ unlearn trên các mẫu được phân loại là "cần quên", model sau unlearn có gần retrain hơn, ở cùng mức hao hụt utility, so với unlearn cả F, hoặc unlearn một tập ngẫu nhiên cùng cỡ, hoặc chọn theo confidence của O?** Thử với ba phương pháp: NegGrad, SCRUB, SalUn.

- **H4:** tập được phân loại cho KL(R ‖ U) thấp hơn tập ngẫu nhiên cùng cỡ, ở cùng mức giảm test acc.
- **H5:** không tệ hơn unlearn cả F (trong biên chốt trước).
- **H6:** hơn chọn theo confidence thấp của O (kiểu PeriUn).
- Kết quả có thể khác nhau theo phương pháp; báo cáo từng phương pháp riêng, không gộp.
- **Thay đổi v3.1 so với v3 (theo kết quả lần chạy fs0):** (1) bỏ ngưỡng θ hiệu chuẩn bằng R/R2, thay bằng **top q% cố định** (mục 2); (2) tuning hparams và T\* **không dùng R** (mục 3c); (3) **tách notebook theo phương pháp** (mục 1); (4) so sánh chính là **cùng TA drop** (nội suy), mốc cố định chỉ còn là phụ (mục 5); (5) bỏ Avg Gap làm tiêu chí, mọi chỉ số báo riêng (mục 6); (6) R chỉ còn dùng để **đánh giá**, không dùng ở khâu chọn hay tuning.

Điều này **không** chứng minh xóa dữ liệu theo yêu cầu quyền riêng tư (mục 9).

## 1. Pipeline tách notebook theo giai đoạn và theo phương pháp
Mỗi notebook chỉ một cell: clone repo, checkout `REF`, chạy một lệnh. Các notebook phương pháp **độc lập nhau**, chạy được ở các phiên Kaggle khác nhau, mỗi phiên một phương pháp.

| Notebook | Lệnh | GPU | Việc |
|---|---|---|---|
| **nb0_prep** | `python run.py --exp v3 --stage prep --datasets A,B --out /kaggle/working/v3_prep` | có | split, train O, R, R2, R_s (3 seed), tính điểm S (s_rs, s_hybrid, conf_O, s_main), chọn tập U theo q, kiểm tra toàn vẹn |
| **nb1_neggrad** | `python run.py --exp v3 --stage method --method neggrad --prep-dir /kaggle/input/v3-prep --datasets A,B --out /kaggle/working/v3_neggrad` | có | Optuna (A, không dùng R), đóng băng, chạy mọi run NegGrad cho A và B |
| **nb2_salun** | như trên với `--method salun` | có | như trên cho SalUn |
| **nb3_scrub** | như trên với `--method scrub` | có | như trên cho SCRUB |
| **nb4_report** | `python run.py --exp v3 --stage report --inputs /kaggle/input/v3-prep,/kaggle/input/v3-neggrad,/kaggle/input/v3-salun,/kaggle/input/v3-scrub --out /kaggle/working/v3_report` | không cần | gộp bảng, nội suy, CI, tiêu chí, `report.md` |

**Quy tắc:**
- **nb0 xong trước.** Lưu output của nb0 thành một Kaggle Dataset (`v3-prep`); các notebook phương pháp gắn nó làm input. Mỗi notebook phương pháp lưu output thành Dataset riêng (`v3-neggrad`, ...) cho nb4.
- **Không tự train lại O, R, R2, R_s trong notebook phương pháp.** Khi nạp, kiểm tra hash (commit, `split_seed`, hash dữ liệu, hash trọng số O); không khớp thì **dừng và báo**, không âm thầm train lại.
- Mỗi bước ghi `DONE_<bước>` và tự bỏ qua nếu đã có; `--time-budget-hours` (mặc định 11): gần hết giờ thì hoàn tất bước đang chạy, ghi `RESUME.md` và thoát sạch. `/kaggle/working` không giữ giữa các phiên, nên muốn chạy tiếp phải lưu output thành Dataset và truyền vào `--resume-dir`.
- **Đo thời gian cho từng phiên (bắt buộc):** nếu GPU khác nhau giữa các notebook thì T_retrain của nb0 không dùng được cho notebook phương pháp. Vì vậy mỗi notebook phương pháp chạy `bench` đầu phiên: 1 epoch huấn luyện trên D \ F và 1 epoch trên tập R_s (f = 0.2), nhân với 50 để ra `t_retrain_ref` và `t_rs_ref` **trên chính GPU của phiên đó**. Mọi tỉ số chi phí dùng hai số này; ghi `gpu_name`.
- Không chạy job khác song song trên cùng GPU trong cùng phiên.
- Lỗi toàn vẹn dữ liệu → ghi `STOPPED_<dataset>.txt` và chạy tiếp dataset còn lại; vấn đề chất lượng (test acc O hoặc R thấp bất thường, R và R2 lệch nhiều) → chỉ gắn cờ trong `summary.md`.

Utility: test acc trên CIFAR-100 test (nhãn sạch; trừ 2,000 mẫu `tune_test_idx`) và retain acc trên `retain_eval.npy`.

## 2. Chọn tập cần quên: top q% cố định (không dùng R)
Điểm cao nghĩa là "cần quên". **Không còn ngưỡng θ**: θ cũ được hiệu chuẩn bằng R và R2 (nhãn s_main ≥ 0.5) nên không dùng được ngoài thực tế. Thay bằng chọn **top q% của F theo điểm số**, q cố định trước, không phụ thuộc R.

**Quy tắc:** n = ⌈q · |F|⌉ (|F| = 500). Với điểm S và seed k của R_s: U_q(S, k) = n mẫu trong **cả F** có S_k cao nhất. Unlearn chạy trên U_q lấy từ cả F; **đánh giá chính chỉ trên F_test (250 mẫu)**; F_cal (250 mẫu) chỉ dùng cho tuning hparams (mục 3c). Mọi chiến lược chọn mẫu chọn **đúng n mẫu**, nên kích thước tập bằng nhau và RAND khớp chính xác.

**q chốt trước:** q chính = **40%** (khoảng tỉ lệ mẫu need ở A; ở B khoảng 80% nên dự kiến q = 40% chọn thiếu, ghi nhận khi diễn giải). Quét q ∈ {20%, 40%, 60%}; q = 80% thêm cho B nếu còn giờ. Báo cáo đủ các q, **không chọn q sau khi thấy kết quả** để đưa vào tiêu chí (tiêu chí ở q chính).

| Chiến lược | Tập unlearn | Số lần mỗi (dataset, phương pháp, q) |
|---|---|---|
| ALL | cả F (500), không phụ thuộc q | 3 seed unlearn, chạy một lần |
| s_rs | top n theo s_rs = 1 − p_Rs(y), R_s seed k = 0, 1, 2 | 3 |
| s_hybrid | top n theo s_hybrid = KL(R_s ‖ O), R_s seed k | 3 |
| conf_O | top n theo 1 − p_O(y_train) (kiểu PeriUn) | 3 (seed unlearn) |
| RAND | n mẫu ngẫu nhiên của F, rng theo seed | 3 |

Mẫu F không thuộc tập unlearn **không tham gia** quá trình (không là forget, không là retain). Biến thể đưa chúng vào retain chỉ là phụ.

**Chất lượng chọn (chỉ để phân tích, dùng R):** vì tập chọn có kích thước cố định nên báo precision@n và AUROC/AUPRC so với nhãn s_main ≥ 0.5 trên F_test. R dùng ở đây chỉ để đánh giá bộ chọn, không tham gia quá trình chọn.

**Chi phí chọn:** một lần chọn dùng **một** seed R_s (khoảng 0.23 một retrain); quy trình không cần R ở bất kỳ bước nào. θ cũ (hiệu chuẩn bằng R) giữ như **tham chiếu phụ** từ lần chạy fs0, không chạy lại.

## 3. Phương pháp unlearn
Tất cả bắt đầu từ trọng số O, forget set = tập unlearn U (hoặc F với ALL), retain = D \ F. **Dùng lại cài đặt từ bản benchmark trước của bạn (repo REGUN) cho NegGrad, SCRUB và SalUn** nếu có, cùng quy ước siêu tham số.

| Phương pháp | Mô tả và việc cần kiểm tra |
|---|---|
| NegGrad | gradient ascent trên U; chạy đủ số bước của mục 5 (không dừng theo retain acc). (NegGrad+, thêm CE trên retain, là phụ.) |
| SCRUB | teacher là O; student luân phiên bước tối đa hóa KL với teacher trên U và bước tối thiểu hóa KL cộng CE trên retain. **Lấy siêu tham số theo bài gốc hoặc repo tham chiếu, kiểm tra lại** |
| SalUn | tính mặt nạ saliency từ độ lớn gradient của loss quên trên U, giữ top phần trăm trọng số (bài gốc dùng mặc định cho phân loại; **kiểm tra lại**), rồi random label trên U chỉ cập nhật trọng số trong mặt nạ |

**Siêu tham số:** lấy từ Optuna ở mục 3c (không dùng mặc định từ repo hay bài gốc nữa, vì mặc định cũ làm NegGrad/SCRUB NaN và SalUn mất 5–10 điểm), ghi vào `hparams_{method}.json`, dùng chung mọi chiến lược, mọi q và cả hai dataset. **Không dùng R, R2 hay KL tới R để chỉnh.** Lịch checkpoint theo mục 3b (dày từ bước 0, tối đa 60). Hạn chế ghi ở mục 9.

## 3b. Sửa lỗi bắt buộc từ lần chạy trước (làm trước khi chạy Optuna)
Lần chạy đầu: NegGrad và SCRUB bị **NaN** gần như mọi run (NegGrad A 10/14 NaN, các run còn lại sập TA −71 đến −74 điểm; NegGrad B 14/14 NaN; SCRUB 27/28 NaN), nên chưa có số nào dùng được. SalUn (lr 1e-2) mất 5–10 điểm TA ngay checkpoint đầu. Yêu cầu:
1. **Bảo vệ NaN:** kiểm tra `isfinite(loss)` mỗi bước; khi NaN thì dừng, **giữ checkpoint hữu hạn gần nhất** và ghi `stop_reason = nan`. Kiểm tra có đang dùng AMP fp16 không (tắt cho các bước tối đa hóa loss) và có `log(0)` trong SCRUB không (dùng `log_softmax`).
2. **Gradient clipping** (norm) cho NegGrad và SCRUB, là siêu tham số được tìm bằng Optuna.
3. **Checkpoint dày:** mỗi 1 bước trong 10 bước đầu, mỗi 5 bước tới bước 100, sau đó mỗi 25 bước, tối đa 60 checkpoint. Không có điều kiện dừng theo `retain_drop` hay TA (mục 5); chỉ đo và ghi. Lịch checkpoint phải chứa các mốc `{0.25, 0.5, 0.75, 1.0, 1.5} × T*` của phương pháp.
4. **Báo trạng thái trung thực:** nếu một phương pháp có bất kỳ run NaN hoặc 0 checkpoint nào thì `summary.md` ghi `INVALID (n/N run NaN)` cho phương pháp đó ở dataset đó; không in "xong" và không tính vào ước lượng thời gian. Pipeline kết thúc với `lỗi: có` nếu có phương pháp INVALID.

## 3c. Tìm siêu tham số bằng Optuna, không dùng R (v3.1)
**Vì sao sửa:** v3 tuning theo Avg Gap tới R. Hai vấn đề: (i) ngoài thực tế không có R; (ii) Avg Gap giảm khi TA tiến về TA của R (thấp hơn O) nên có thể giảm mà U không giống R hơn: SCRUB trial 27 đạt Avg Gap 0.037 nhưng KL(R ‖ U) = 1.85 (O: 1.43), và T\* của NegGrad tại bước 250 có KL(R ‖ U) trở về ≈ 1.46 (bằng O) dù Avg Gap vẫn giảm.

**Nguyên tắc:** tuning chạy trên chiến lược **ALL** ở **A**, seed 0, chỉ dùng dữ liệu hiệu chuẩn (không R, R2): F_cal, `tune_retain_idx` (5,000 mẫu từ D \ F, không giao `retain_eval.npy`) và `tune_test_idx` (2,000 mẫu test, **loại khỏi TA báo cáo**; TA cuối báo trên 8,000 mẫu còn lại). Rồi đóng băng. R chỉ dùng **sau cùng để kiểm chứng**, không dùng để chọn.

**Hàm mục tiêu (tối thiểu hóa), tính ở mỗi checkpoint:**
- J₁ = |acc_U(F_cal; y_train) − acc_U(tune_test)|: sau khi quên, độ chính xác trên mẫu đã quên phải bằng độ chính xác trên dữ liệu chưa thấy cùng phân phối.
- J₂ = |AUROC − 0.5|, AUROC của (−loss) phân biệt mẫu F_cal với mẫu `tune_test_idx` (không cần bộ phân loại): sau khi quên, F_cal phải không phân biệt được với dữ liệu lạ.
- **J = (J₁ + J₂) / 2.**
- **Ràng buộc cứng:** TA giảm ≤ 3 điểm trên `tune_test_idx` và RA giảm ≤ 1 điểm trên `tune_retain_idx`, so với O. Checkpoint vi phạm không được xét; trial NaN hoặc không có checkpoint hợp lệ trả J của O.
- Giá trị trial = min J qua các checkpoint hợp lệ; `best_step` = checkpoint đạt min đó. Ghi J, J₁, J₂, TA drop, RA drop và (chỉ để kiểm chứng) KL(R ‖ U) trên F_cal làm `user_attr`. Báo J của O làm mốc.

**T\*** = trung vị trên 3 seed (chạy lại bộ tốt nhất trên ALL, A) của `best_step`. Chốt và ghi vào `hparams_{method}.json` trước khi chạy chiến lược chọn nào.

**Kiểm chứng sau tuning (bắt buộc, ghi vào `diag.md`):** Spearman giữa J và KL(R ‖ U) trên F_cal qua mọi trial; KL(R ‖ U), Avg Gap, UA và MIA của bộ đã chọn so với O. Nếu J không tương quan với KL(R ‖ U) (Spearman < 0.3) hoặc bộ chọn có KL(R ‖ U) tệ hơn O thì **ghi cờ** và báo; không đổi mục tiêu sau khi thấy số.

**Khởi động nóng (đỡ chạy lại):** enqueue vào đầu study các cấu hình tốt của lần tuning theo R: NegGrad {lr 4.7e-4, mom 0.9, clip 0.47, bs 32, bn eval; lr 3.3e-4, mom 0.9, clip 4.08, bs 32, bn train}, SalUn {lr 3.8e-4, ratio 0.5, clip 7.1, bn train}, SCRUB {lr 3.4e-5, alpha 0.1, gamma 0.99, T 2, clip 7.4, bn train}, cộng cấu hình mặc định REGUN. Đây chỉ là điểm xuất phát; J được tính lại.

**Cấu hình:** `TPESampler(seed=0, multivariate=True, n_startup_trials=20)`; storage sqlite để chạy tiếp; **pruner chỉ cắt khi NaN hoặc TA giảm > 15 điểm**. Số trial và timeout cho mỗi phiên notebook phương pháp: NegGrad 200 (60 phút), SCRUB 150 (360 phút), SalUn 200 (60 phút). Không chạy song song trên cùng GPU.

**Không gian tìm kiếm (giữ như lần trước, đã nới biên):**
| Phương pháp | Tham số |
|---|---|
| chung | `bn_mode` ∈ {train, eval} |
| NegGrad | `lr` log 1e-6..1e-3; `momentum` {0, 0.9}; `clip_norm` log 0.05..5; `forget_bs` {32, 64, 128}; `max_steps` {100, 300, 1000} |
| SCRUB | `lr` log 1e-5..1e-3; `alpha` {0.01, 0.03, 0.1, 0.5}; `gamma` {0.5, 0.99}; `T` {2, 4}; `clip_norm` log 0.5..50; `max_iters` {100, 300, 600, 1000} (nới vì T\* trước đây 675–750 vượt 600; kiểm tra đơn vị "bước" của SCRUB) |
| SalUn | `lr` log 1e-6..1e-3; `ratio` {0.3, 0.5, 0.7}; `clip_norm` log 0.1..10; `max_steps` {100, 300, 600} |

**Chẩn đoán trước Optuna (5 phút, vào `diag.md`):** (1) NegGrad trên ALL với lr mặc định cũ: loss, norm gradient và retain acc mỗi bước; (2) lr = 0 nhưng forward ở chế độ train 50 bước, đo retain acc.

**Dừng và báo nếu:** tỉ lệ trial NaN > 50%; bộ tốt nhất không có J thấp hơn J của O ít nhất 20%; bộ tốt nhất sát biên không gian tìm kiếm (một lần mở biên, ghi rõ); kiểm chứng ở trên bị gắn cờ.

**Chi phí:** Optuna là chi phí thí nghiệm, ghi riêng trong `timing.csv` (`step = optuna`), không tính vào T_total/T_retrain.

## 4. Metric (mỗi checkpoint)
**R, R2 chỉ dùng để đánh giá** (không dùng để chọn mẫu hay tuning). Reference là R (R2 để ước lượng sàn nhiễu). Tính trên F_test, tách nhóm `need` (s_main ≥ 0.5) và `noneed`, và theo `selected`/`unselected`.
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

**Bảng báo cáo chính** (mỗi dataset × phương pháp × chiến lược × q, ở TA drop δ = 3 theo nội suy, kèm mốc 1.0 T\* và các mốc phụ ở mục 5): **báo từng chỉ số riêng, không gộp thành một số**: UA/forget acc (toàn F_test, need, noneed, selected, unselected), RA, TA, MIA, KL(R ‖ U) (toàn bộ, need, noneed), Leak_KL, OverForget_KL, JS, activation distance, |ΔUA|, |ΔRA|, |ΔTA|, |ΔMIA|, T_total / T_retrain. Avg Gap vẫn tính nhưng chỉ là cột phụ, không dùng làm tiêu chí. Mỗi hàng là mean ± std qua 3 seed; không bỏ cột nào chỉ vì kết quả xấu.

## 5. Cách so sánh: cùng TA drop (chính) và cùng số bước (phụ)
**Vì sao đổi so với bản trước:** ở cùng số bước, các chiến lược chọn mẫu dịch chuyển nhanh hơn ALL (A/NegGrad tại 1.0 T\*: TA drop ALL 4.0, s_hybrid 8.3, s_rs 11.4 điểm), nên cùng số bước **không** là cùng utility và kết luận bị lệch theo hướng này hay hướng kia. Cổng dừng theo TA drop (v3) cũng bị bỏ vì nhiễu và vì dùng TA như tín hiệu dừng. Giải pháp: **chạy đủ số bước cố định cho mọi chiến lược (không dừng), rồi so sánh trên đường cong theo TA drop.**

**Chạy:** trong cùng một (dataset, phương pháp), mọi chiến lược dùng **cùng hparams, cùng batch size, cùng seed unlearn, và chạy đúng cùng số bước** `T_max = 1.5 × T*`. Không có điều kiện dừng nào theo TA hay retain; chỉ dừng sớm khi NaN (giữ checkpoint hữu hạn gần nhất, ghi `stop_reason = nan`). Lịch checkpoint dày (mục 3b) chứa các mốc `{0.25, 0.5, 0.75, 1.0, 1.5} × T*`.

**So sánh chính: cùng TA drop (nội suy trên đường cong).**
- TA drop đo trên `tune_test_idx` (2,000 mẫu, không phải test báo cáo; dữ liệu hiệu chuẩn nên không vi phạm quy tắc không dùng held-out cho unlearn).
- Với mỗi run và mỗi δ ∈ {1, 2, 3, 5} điểm: lấy điểm đầu tiên đường cong TA drop chạm δ và **nội suy tuyến tính** giá trị mọi chỉ số giữa hai checkpoint kề nhau. Chưa chạm δ thì ghi `not_reached` (không ngoại suy). Đây là phân tích trên đường cong đã chạy đủ T_max, không phải cổng dừng.
- **δ chính = 3 điểm** (chốt trước). δ = 1, 2, 5 là phụ.
- Ghi thêm "tốt nhất trong các checkpoint có TA drop ≤ δ" làm cận trên; nó dùng R để chọn checkpoint nên chỉ là tham khảo, áp dụng giống nhau cho mọi chiến lược.

**So sánh phụ: cùng số bước.** Báo cáo ở 5 mốc của T\*; mốc chính là 1.0 T\*. Dùng để thấy tốc độ dịch chuyển của từng chiến lược (kèm cột TA drop), không dùng để kết luận chính.

**T\*** lấy từ mục 3c (min J, không dùng R). Thiên lệch cần ghi: T\* rút ra từ ALL, nên có thể có lợi cho ALL (mục 9); mốc 0.75 và 1.5 T\* kiểm tra.

**Số seed:** mọi chiến lược chạy 3 seed unlearn (ALL, conf_O cũng vậy). Với chiến lược chọn bằng R_s, seed unlearn i ghép với seed R_s i (cùng khởi tạo, cùng thứ tự batch với ALL seed i). So sánh theo **hiệu số ghép cặp** theo seed (s_hybrid − ALL, s_hybrid − conf_O, s_hybrid − RAND, tương tự s_rs), bootstrap 2000 lần theo mẫu F_test và theo seed. Báo cáo mean ± std theo seed cho **mọi** hàng, kể cả ALL. **Bảng nội suy phải có khoảng tin cậy** (bản trước không có).

**Biến thể phụ (cùng số epoch):** ALL (500 mẫu) thấy mỗi mẫu ít lần hơn tập đã chọn khi cùng số bước và batch size; đây là hiệu ứng thật của việc chọn nên giữ ở so sánh chính. Chạy thêm một biến thể cùng số epoch trên forget set để tách hiệu ứng, chỉ báo cáo ở δ = 3.

**Đường cong:** với mỗi phương pháp, vẽ từng chỉ số (KL(R ‖ U), forget acc, Leak_KL, OverForget_KL, MIA, ...) theo số bước và theo TA drop, mỗi chiến lược một đường, kèm vùng min–max giữa 3 seed.

**Bảng cấu hình mỗi run (bắt buộc):** `report_table` và `runs.csv` có đủ cột: dataset, phương pháp, chiến lược, q, seed R_s, seed unlearn, lr, momentum, wd, clip, bn_mode, ratio hoặc alpha, T\*, số bước, TA drop (tune_test), stop_reason, `gpu_name`, `t_retrain_ref`.

## 6. Tiêu chí thành công (chốt trước khi chạy)
**Mục tiêu đã chốt (bạn xác nhận):** chọn lọc phải **tốt hơn ALL** ở cùng utility; **không** đòi U gần R, vì khoảng cách tới R với phương pháp xấp xỉ vốn rất lớn. R chỉ là mốc để đo.

**Không dùng Avg Gap làm tiêu chí** (bạn muốn xem từng chỉ số; Avg Gap có thể giảm chỉ vì TA tiến về TA của R). Chỉ số chính: **KL(R ‖ U)**. Mọi chỉ số khác (UA/forget acc, Leak_KL, OverForget_KL, MIA, JS, activation distance, |ΔUA|, |ΔRA|, |ΔTA|, |ΔMIA|) được báo riêng với **bảng dấu**: với từng chỉ số, s_rs và s_hybrid tốt hơn / ngang / tệ hơn ALL (theo khoảng tin cậy ghép cặp). Không loại chỉ số nào sau khi thấy kết quả.

Mọi so sánh ở **δ = 3 (TA drop, nội suy), q = 40%** (mục 2, 5). Một "ô" là (dataset ∈ {A, B}) × (phương pháp ∈ {NegGrad, SCRUB, SalUn}), tổng 6 ô.
- **P1 (chính): hơn ALL.** KL(R ‖ U) của s_rs hoặc s_hybrid thấp hơn ALL, hiệu số ghép cặp có khoảng tin cậy không chứa 0.
- **P2: hơn RAND** (cùng q, cùng cỡ), cùng điều kiện khoảng tin cậy.
- **P3 (chi phí):** T_total / T_retrain ≤ 0.30 (mục 7b, tính theo `t_retrain_ref`). ALL chỉ tốn khoảng 0.01–0.03 retrain nên phải ghi rõ s_rs đắt hơn ALL bao nhiêu lần và chất lượng hơn bao nhiêu.
- **P4 (báo cáo, không phải điều kiện đạt):** so với conf_O (khoảng tin cậy ghép cặp). Nếu s_rs, s_hybrid không hơn conf_O có ý nghĩa thì kết luận ghi là "chọn lọc giúp, còn R_s chưa chứng minh được hơn chọn theo confidence của O".

Đạt tổng thể nếu P1, P2, P3 cùng đúng ở **ít nhất 5 trong 6 ô**. Báo cáo từng ô, từng forget set; không loại ô nào ra sau khi thấy số.

**Độ vững (báo cáo, không phải tiêu chí):** lặp lại P1 ở δ ∈ {2, 5}, q ∈ {20%, 60%}, mốc 1.0 T\*, và theo từng forget set. Kết luận "hơn ALL" chỉ được viết nếu hướng này giữ ở đa số các điều kiện đó.

Kết cục cần báo cáo trung thực: (a) đạt; (b) chọn lọc không hơn ALL ở cùng utility; (c) không hơn RAND (chọn mẫu không quan trọng); (d) hơn ALL nhưng không hơn conf_O (P4); (e) hơn ALL chỉ ở một số chỉ số (ví dụ OverForget_KL ở B) và không ở KL.

Lưu ý: khi F gần như toàn mẫu cần quên (B: khoảng 80% need), ALL gần giống tập chọn, và q = 40% chọn thiếu so với tỉ lệ need; lợi ích dự kiến nhỏ hơn ở B so với A, trừ over-forget. Điều này không phải lỗi thiết kế, cần ghi nhận khi diễn giải.

## 7. Run và chi phí
Mỗi ô (dataset × phương pháp): ALL (3 seed) + với mỗi q: s_rs (3) + s_hybrid (3) + conf_O (3) + RAND (3) = 12 run mỗi q.
- NegGrad và SalUn: q ∈ {20, 40, 60}% cho cả A và B: 3 + 36 = **39 run mỗi ô**, 4 ô = 156 run.
- SCRUB: A với q ∈ {20, 40, 60}% (39 run); B chỉ q = 40% (15 run). Tổng 54 run. SCRUB nặng nhất (≈ 177 s tới T\* ở lần trước, nên khoảng 265 s tới 1.5 T\*).
- Mỗi run chạy đủ 1.5 T\* bước, đánh giá ở lịch checkpoint dày.

**Đo run đầu tiên mỗi phương pháp, in ước lượng tổng (gồm thời gian đánh giá) và so với quota phiên trước khi chạy tiếp.** Nếu quota không đủ, cắt theo thứ tự: (1) SCRUB chỉ q = 40% ở cả A; (2) bỏ q = 20% ở B; (3) 1 seed R_s thay cho 3 (ghi rõ). Không tự bỏ ô sau khi thấy kết quả.

## 7b. Đo thời gian và chi phí so với retrain
Mục tiêu: tổng chi phí của cách chọn + unlearn so với **một lần retrain đầy đủ (R)**, đo cùng GPU, cùng phiên Kaggle.

**Cách đo (bắt buộc):**
- Dùng `time.perf_counter()` với `torch.cuda.synchronize()` trước và sau mỗi đoạn. **Chỉ tính thời gian train/inference của chính bước đó**; loại thời gian eval, lưu checkpoint, ghi file. Ghi vào `timing.csv` (cột: dataset, method, strategy, seed, step, seconds, gpu_name, commit).
- T_retrain = `t_retrain_ref` (mục 1: 1 epoch × 50, đo trên **cùng GPU của phiên chạy phương pháp**); thời gian train R thật ở nb0 chỉ để đối chiếu. R2 chỉ dùng để xem độ lệch giữa hai lần đo.
- T_select cho chiến lược s_rs / s_hybrid = T_train(R_s, f = 0.2, **một seed**) + T_infer(R_s trên F) + T_infer(O trên F, nếu dùng KL). Ghi cả hai: một seed (cách dùng thực tế) và ba seed (cách ta chạy trong thí nghiệm). conf_O chỉ tốn T_infer(O trên F). RAND tốn 0. ALL tốn 0.
- T_unlearn = thời gian train cộng dồn tới mốc 1.0 T* (không phải tới 1.5 T*); ghi thêm thời gian tới các mốc phụ. Không ngoại suy.
- T_total = T_select + T_unlearn. Báo **T_total / T_retrain** cho từng ô (dataset × phương pháp × chiến lược × q × δ), kèm trung vị và khoảng min–max qua seed. Không gộp giữa các phương pháp.

**Điều phải nói rõ trong báo cáo:**
- Quy trình v3.1 **không dùng R, R2 ở bất kỳ bước nào của chọn mẫu và tuning** (q cố định, J không cần R), nên T_total / T_retrain là chi phí triển khai thực tế, cộng **chi phí tuning một lần** (Optuna, ghi riêng, không chia cho từng lần unlearn). R chỉ dùng để đánh giá trong thí nghiệm.
- Hparams và T\* được tuning trên ALL ở A, một lần cho mỗi phương pháp; trong triển khai thực tế đây là chi phí cố định, không lặp lại mỗi yêu cầu xóa.

**Tiêu chí chi phí (chốt trước):** chiến lược chọn được coi là có lợi về chi phí nếu T_total / T_retrain ≤ 0.30 (trần ban đầu) ở mốc 1.0 T* **và** đạt P1–P3 ở mục 6. Nếu chỉ đạt chất lượng mà T_total / T_retrain > 0.30 thì báo là không đạt chi phí. Cũng báo T_total của chiến lược chọn so với T_unlearn của ALL: chọn mẫu chỉ đáng khi T_select + T_unlearn(U) < T_unlearn(F) hoặc khi chất lượng hơn rõ ràng ở cùng utility.

Lưu ý: nhiều phương pháp unlearn chạy ít bước hơn retrain nhiều lần, nên T_select (một R_s ≈ 0.23 retrain) có thể lớn hơn bản thân T_unlearn. Nếu vậy, T_total/T_retrain sẽ bị T_select chi phối; tách riêng hai cột để thấy rõ.

## 8. Thứ tự và thời gian (theo notebook)
Ước tính thô, **chỉ là điểm xuất phát; các notebook in thời gian thực sau mỗi bước**:

| Notebook | Nội dung | Ước tính GPU T4 |
|---|---|---|
| nb0_prep | O, R, R2 và R_s ×3 cho A và B, điểm số | khoảng 1.5–2 giờ |
| nb1_neggrad | Optuna 60 phút + 78 run (A và B, mỗi run khoảng 24 s tới 1.5 T\* cộng đánh giá) | khoảng 2–2.5 giờ |
| nb2_salun | Optuna 60 phút + 78 run SalUn (mỗi run khoảng 10 s tới 1.5 T\* cộng đánh giá) | khoảng 1.5–2 giờ |
| nb3_scrub | Optuna 360 phút + chạy lại top-5 x 3 seed (≈ 1 giờ) + 54 run (≈ 4 giờ nếu mỗi run ≈ 265 s) | khoảng 11 giờ: vượt một phiên, chia hai phiên bằng `RESUME.md` |
| nb4_report | gộp, nội suy, CI | CPU, dưới 30 phút |

Thứ tự chạy: **nb0 trước**; nb1, nb2, nb3 chạy độc lập (phiên Kaggle khác nhau hoặc nối tiếp); nb4 cuối. Nếu phiên 11 giờ không đủ cho một notebook, dùng `RESUME.md` và `--resume-dir`.

**Forget set 1 và 2 (`split_seed` = 1, 2) khi còn giờ:** mỗi forget set cần chạy lại nb0 (split mới) rồi các notebook phương pháp với `--forget-set k` và **dùng lại hparams và T\* của forget set 0** (không chạy lại Optuna). Bỏ forget set 2 trước nếu thiếu giờ, rồi forget set 1. Báo cáo cuối tổng hợp qua các forget set (mean, độ lệch, số ô đạt P1–P3 theo từng forget set); không đổi tiêu chí mục 6 sau khi thấy số.

Kiểm tra tự động: smoke 1 bước đầu mỗi notebook (`smoke = False` ở bản thật); mỗi notebook in bảng cấu hình (hparams, T\*, q, GPU) ở đầu `summary.md`.

## 9. Giới hạn cần ghi
- **Không phải xóa theo yêu cầu quyền riêng tư.** Mẫu không được chọn vẫn nằm trong dữ liệu đã train; "không cần quên" chỉ nghĩa là đầu ra của O gần R trên mẫu đó. Kiểm tra membership ở mục 4 là bước an toàn tối thiểu, không phải chứng nhận.
- "Cần quên" (s_main ≥ 0.5) và R, R2 chỉ dùng để **đánh giá** chất lượng chọn và các chỉ số tới R; không dùng ở khâu chọn mẫu hay tuning. q cố định là một siêu tham số mới: q = 40% là giá trị chốt trước, chưa có cơ sở lý thuyết; ở B (khoảng 80% need) có thể chọn thiếu.
- **Mục tiêu tuning J (không dùng R) chưa được kiểm chứng.** Kiểm chứng tương quan với KL(R ‖ U) ở mục 3c có thể không đạt; nếu không đạt thì báo là chưa có cách tuning không dùng R đáng tin, và kết quả tuning chỉ là một lựa chọn hợp lý, không phải tối ưu.
- Hparams và T\* tìm trên A, chiến lược ALL, một forget set, dùng lại cho B và cho các chiến lược khác; có thể thiên về ALL. F_cal (dùng để tuning) và F_test (dùng để báo cáo) là hai nửa của cùng một F, cùng O, nên kết quả ở A có phần trong mẫu so với B. Tuning độc lập hơn cần tuning trên một forget set riêng.
- Ba forget set mỗi dataset nếu chạy hết (không phải ba model O độc lập: cùng recipe, khác tập F và seed).
- Điểm chọn (s_rs, s_hybrid) được phát hiện sau khi xem kết quả v2; v3 và v3.1 là lần kiểm chứng trên nhiệm vụ unlearn thật. T\* chỉ từ ALL; các phương pháp dịch chuyển nhanh hơn ở cùng số bước nên so sánh chính dùng cùng TA drop (mục 5).
- Giữa các notebook có thể khác GPU; chi phí chỉ so được trong một phiên (`t_retrain_ref`).

