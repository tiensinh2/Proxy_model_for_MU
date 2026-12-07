# Đặc tả v3: unlearn chỉ trên các mẫu được phân loại "cần quên"

Bản này **bổ sung** cho v1 (`setup_neighbor_proxy_kaggle.md`) và v2 (`setup_v2_natural_data.md`). Phần nào không nói khác thì giữ nguyên: cấu trúc repo, cách chạy Kaggle, recipe train, công thức KL, bootstrap, quy tắc commit, output riêng cho từng thí nghiệm. Chỗ nào không chạy được thì **dừng và báo**, không tự đổi thiết kế, không điền số chưa chạy.

## 0. Câu hỏi
v2 cho thấy R_s (train trên 20% retain, chi phí khoảng 0.23 một retrain) phân loại mẫu forget thành "cần quên" (O khác R nhiều) và "không cần quên" ở mức balanced accuracy khoảng 0.75–0.88. v3 hỏi: **nếu chỉ unlearn trên các mẫu được phân loại là "cần quên", model sau unlearn có gần retrain hơn, ở cùng mức hao hụt utility, so với unlearn cả F, hoặc unlearn một tập ngẫu nhiên cùng cỡ, hoặc chọn theo confidence của O?** Thử với ba phương pháp: NegGrad, SCRUB, SalUn.

- **H4:** tập được phân loại cho KL(R ‖ U) thấp hơn tập ngẫu nhiên cùng cỡ, ở cùng mức giảm test acc.
- **H5:** không tệ hơn unlearn cả F (trong biên chốt trước) và gần ORACLE.
- **H6:** hơn chọn theo confidence thấp của O (kiểu PeriUn).
- Kết quả có thể khác nhau theo phương pháp; báo cáo từng phương pháp riêng, không gộp.

Điều này **không** chứng minh xóa dữ liệu theo yêu cầu quyền riêng tư (mục 9).

## 1. Dữ liệu và model đã có (không train lại)
Dùng đúng split và model của v2 cho **cả A (CIFAR-100, F ngẫu nhiên) và B (CIFAR-100N)**: O, R, R2 (có trọng số), logits R_s (`rand`, f = 0.2, seed 0, 1, 2) và `scores.csv`. Kiểm tra trước khi chạy: |F| = 500, hash commit của run cũ, `epochs = 50`, `smoke = False`. Thiếu trọng số O thì **dừng và báo**, không train lại O.

Utility: test acc trên CIFAR-100 test (10,000, nhãn sạch) và retain acc trên tập 10,000 mẫu cố định lấy ngẫu nhiên từ D \ F (lưu `retain_eval.npy`, `split_seed` = 0).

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

**Quy tắc chỉnh siêu tham số:** mỗi phương pháp chỉnh một lần trên chiến lược ALL ở một dataset, **chỉ theo utility** (tốc độ giảm retain acc, độ ổn định của loss) và theo tiêu chí hội tụ của chính phương pháp. **Không** dùng KL tới R. Ghi giá trị cuối, dùng chung cho mọi chiến lược và cả hai dataset. Lưu checkpoint mỗi 50 bước (hoặc mỗi epoch với phương pháp đo theo epoch), tối đa 30 checkpoint.

## 4. Metric (mỗi checkpoint)
Reference là R (R2 để ước lượng sàn nhiễu). Tính trên F_test, tách nhóm `need` (s_main ≥ 0.5) và `noneed`, và theo `selected`/`unselected`.
1. **KL(R ‖ U)** trung bình (100 lớp, từ logits, float64).
2. **Leak_KL** = mean trên `need` của 1[p_U(y) > p_R(y)] · kl(p_R(y) ‖ p_U(y)); **OverForget_KL** = mean trên `noneed` của 1[p_U(y) < p_R(y)] · kl(p_R(y) ‖ p_U(y)); kl là KL nhị phân trên nhãn y_train như ở v1.
3. **Utility:** test acc, retain acc, độ giảm so với O.
4. **Sàn nhiễu:** các số trên khi coi R2 là "U". **Điểm xuất phát:** khi U = O.
5. (An toàn) AUROC membership dựa trên loss giữa mẫu F không được chọn và mẫu test, so U với R (mục 9).

Chỉ lưu logits F (500 × 100) mỗi checkpoint và các số utility; không lưu logits test hay retain.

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

## 8. Stage
| Stage | Việc | Kiểm tra |
|---|---|---|
| 0 | tests, smoke 1 bước, kiểm tra mục 1 | `smoke = False` ở bản thật |
| 1 | pilot ALL từng phương pháp trên A | KL(R ‖ U) giảm so với KL(R ‖ O); utility không sập; chỉnh siêu tham số theo mục 3 |
| 2 | ORACLE và RAND, A, NegGrad | ORACLE không được kém RAND; nếu kém thì dừng và báo |
| 3 | s_rs, s_hybrid, conf_O, A, NegGrad | |
| 4 | lặp stage 2–3 cho SalUn, SCRUB | |
| 5 | lặp cho B | |
| 6 | đánh giá (CPU) | |

## 9. Giới hạn cần ghi
- **Không phải xóa theo yêu cầu quyền riêng tư.** Mẫu không được chọn vẫn nằm trong dữ liệu đã train; "không cần quên" chỉ nghĩa là đầu ra của O gần R trên mẫu đó. Kiểm tra membership ở mục 4 là bước an toàn tối thiểu, không phải chứng nhận.
- "Cần quên" định nghĩa bằng KL với ngưỡng 0.5 từ R và R2; θ hiệu chuẩn bằng chúng. Ngoài thực tế cần một quy tắc khác (ví dụ chọn theo hạng cố định ở phụ lục mục 2); chưa kiểm chứng.
- Một forget set mỗi dataset, một model O, siêu tham số chọn trên ALL nên có thể bất lợi cho chiến lược khác.
- Điểm chọn (s_rs, s_hybrid) được phát hiện sau khi xem kết quả v2; v3 là lần kiểm chứng đầu tiên trên nhiệm vụ unlearn thật.
