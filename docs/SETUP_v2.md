# Đặc tả v2: model retrain nhỏ trên dữ liệu tự nhiên (CIFAR-100 và CIFAR-100N)

Bản này **bổ sung** cho `setup_neighbor_proxy_kaggle.md` (gọi là v1). Phần nào không nói khác thì giữ nguyên v1: cấu trúc repo, cách chạy Kaggle, recipe train, công thức KL, lưới ngưỡng, bootstrap, cách ghi file, quy tắc commit. Chỗ nào không chạy được thì **dừng và báo**, không tự đổi thiết kế, không điền số chưa chạy.

## 0. Vì sao có v2, và cái gì là giả thuyết
Kết quả v1 (CIFAR-10, một forget set có 83 mẫu đổi nhãn nhân tạo):
- Phép đo hợp lệ: trần nhiễu (R so với R2) Spearman 0.92.
- Ý tưởng gốc (láng giềng, cặp R_s và O_s) không đạt tiêu chí. Láng giềng không hơn ngẫu nhiên cùng cỡ. O_s nhớ F quá đều nên không giúp.
- Biến thể s_hybrid = KL(R_s ‖ O) (O là model thật) đạt khoảng 85% trần ở precision@50 với k=50, chi phí khoảng 0.26 một retrain. Biến thể này xuất hiện **sau khi thấy số liệu**, nên v2 coi nó là giả thuyết cần kiểm chứng, không phải kết luận.
- Baseline s_conf_O thất bại ở nhóm đổi nhãn vì O nhớ nhãn sai. Chưa rõ trên dữ liệu tự nhiên nó còn thất bại không.

**H1:** s_hybrid từ R_s train trên một tỉ lệ nhỏ của retain xếp hạng mẫu forget theo KL gần giống cặp (O, R) đầy đủ, ở chi phí ≤ 30% một retrain.
**H2:** s_hybrid hơn các baseline rẻ (s_conf_O, s_ent_O, s_knn) ngay cả trên dữ liệu tự nhiên.
**H3:** R_s còn cho biết mẫu nào **không suy ra được từ retain** (p_Rs(y) thấp), và nhận định đó khớp với R đầy đủ.

## 1. Hai thí nghiệm
| | A: CIFAR-100, forget set ngẫu nhiên | B: CIFAR-100N, nhãn nhiễu do người gán |
|---|---|---|
| Dữ liệu train | CIFAR-100 train (50,000), nhãn gốc | CIFAR-100 train, **nhãn nhiễu** (noisy_label) cho toàn bộ |
| F | 500 mẫu ngẫu nhiên | 500 mẫu: 250 nhãn nhiễu sai (noisy ≠ clean) + 250 nhãn đúng (noisy = clean) |
| Dup, flip nhân tạo | không | không |
| Test | CIFAR-100 test (nhãn sạch) | như A |

Tách F_cal và F_test 50/50 (250/250), phân tầng theo nhóm của B. `split_seed = 0`, lưu `split_{A,B}.npz`.

**Chi tiết CIFAR-100N cần kiểm tra khi code (mình nhớ, chưa tra lại):** tập nhãn người gán nằm trong repo công khai của nhóm tác giả CIFAR-N, file `CIFAR-100_human.pt` gồm `clean_label` và `noisy_label`, tỉ lệ nhiễu khoảng 40%. Khi tải về phải:
- assert `clean_label` trùng hoàn toàn `torchvision.datasets.CIFAR100(train=True).targets`;
- in tỉ lệ nhiễu thực tế và số mẫu mỗi lớp;
- nếu khác kỳ vọng nhiều hoặc tải không được thì **dừng và báo**, không thay bằng nhiễu tự sinh.

## 2. Model
- ResNet-18 CIFAR (stem 3×3, không maxpool), FC 100 lớp. Mọi thứ khác theo v1: SGD nesterov, wd 5e-4, OneCycle, không label smoothing hay mixup, AMP, augment trên GPU.
- Model chính: **50 epoch, batch 512, max_lr 0.2**. Model phụ: **50 epoch, batch 128, max_lr 0.05**. Đây là giá trị đã dùng ở v1; chỉ được chỉnh theo accuracy, **không** theo KL; ghi lại giá trị đã dùng.
- Mỗi lần chạy chung nhãn train: A dùng nhãn gốc, B dùng `noisy_label` cho **mọi** mẫu (kể cả retain và R).

| Run | Train trên | Seed |
|---|---|---|
| O | D (có F) | 0 |
| R | D \ F | 0 |
| R2 | D \ F | 1 |

Gồm 3 run mỗi thí nghiệm, 6 run chính.

## 3. Model phụ (chỉ R_s, **bỏ O_s**)
Lý do bỏ O_s: ở v1 nó nhớ F gần như 100% (O thật chỉ khoảng 90%) và không hơn R_s.

- Tập S lấy từ D \ F theo **tỉ lệ f của |D \ F|**, f ∈ {0.10, 0.20, 0.40} (khoảng 4,950 / 9,900 / 19,800 mẫu). (CIFAR-100 có 100 lớp nên cần tỉ lệ cao hơn v1.)
- `rand` (**cấu hình chính**): S lấy đều không lặp, rng theo (f, seed).
- `nn` (phụ, chỉ f = 0.20): đặc trưng penultimate của O, chuẩn hóa L2, không augment. Với mỗi mẫu retain tính cosine lớn nhất tới bất kỳ mẫu nào trong F; lấy đúng |S| mẫu có giá trị cao nhất, hòa thì ID nhỏ hơn.
- Seed ∈ {0, 1, 2}. Run: `Rs_{mode}_f{f}_s{seed}`.
- Tổng: rand 3 f × 3 seed = 9, nn 3 seed = 3, tức 12 run mỗi thí nghiệm, 24 run phụ cho hai thí nghiệm.

## 4. Điểm số (float64, từ logits, không nhiệt độ)
| Tên | Công thức | Cần train |
|---|---|---|
| s_main (mốc) | (KL(R‖O) + KL(R2‖O)) / 2 | R, R2 |
| **s_hybrid(mode,f)** | trung bình theo seed của KL(R_s ‖ O) trên 100 lớp | R_s |
| s_rs(mode,f) | trung bình theo seed của 1 − p_Rs(y_train) | R_s |
| s_conf_O | 1 − p_O(y_train), tính bằng tổng xác suất các lớp khác y | không |
| s_ent_O | entropy softmax của O | không |
| s_knn | 1 − tỉ lệ 20 láng giềng gần nhất (đặc trưng O, trong D \ F) cùng nhãn y_train | không |

p(y) = softmax(logits)[y_train]. Điểm cao nghĩa là dự đoán KL cao. KL từng mẫu trên 100 lớp rất nhiễu, nên chỉ đọc ở mức nhóm và thứ hạng.

## 5. Nhóm mẫu (dùng cho mọi phân tích)
**Theo R (hậu nghiệm, để chấm):**
- `rec` nếu p_R(y_train) ≥ 0.5, ngược lại `nonrec`. Quét thêm ngưỡng 0.1 và 0.3, và bản phân vị (20% thấp nhất của p_R).
- `dep` (O phụ thuộc vào mẫu) nếu s_main ≥ τ_d, τ_d ∈ {0.1, 0.5, 1}; thêm bản phân vị top 20%.
- Bảng 2×2 (`rec`/`nonrec` × `dep`/`nodep`): n, trung bình s_main, trung bình s_hybrid, s_rs, s_conf_O từng ô.

**Theo O:** `memorized` nếu argmax logits của O trên mẫu bằng y_train. Không dùng KL để định nghĩa. Ở B, báo cáo thêm theo nhóm `noisy`/`clean` và `noisy_memorized`/`noisy_not_memorized`.

## 6. Đánh giá
Lưới ngưỡng và bootstrap như v1 (mục 7 và 8 của v1): ngưỡng tuyệt đối {0.01 … 8}, phân vị {5…50}, hiệu chỉnh trên F_cal và báo trên F_test, bootstrap 2000 lần, so sánh bằng bootstrap ghép cặp.

Thêm cho v2:
1. **Phát hiện phụ thuộc (H1):** Spearman toàn F và trong từng nhóm 5; precision@50 và precision@100 so với top của s_main (|F| = 500); AUROC, AUPRC ở mỗi ngưỡng và phân vị.
2. **Phát hiện "không suy ra được" (H3):** AUROC, AUPRC của (1 − p_Rs(y)) dự đoán `nonrec` theo R; Spearman giữa p_Rs(y) và p_R(y). Chỉ dùng R_s, không dùng O.
3. **Trần nhiễu:** KL(R‖O) làm "chính", KL(R2‖O) làm "dự đoán", cùng mọi metric ở trên.
4. Bảng theo nhóm 2×2, kể cả s_conf_O và s_ent_O từng ô.
5. Chi phí = thời gian R_s / thời gian R, **đo thật** (không dùng ước lượng theo số mẫu). Vẽ precision@50 và Spearman theo chi phí cho mọi cấu hình.

## 7. Tiêu chí chốt trước khi chạy
Cho mỗi thí nghiệm, cấu hình chính = `rand` với f = 0.10 và f = 0.20 (hai mức đủ dưới 30% chi phí). Mọi thứ khác là khám phá.

Đạt nếu **cả bốn** điều sau cùng đúng:
1. precision@100 (top 20% của F) của s_hybrid ≥ 70% trần nhiễu cùng metric.
2. s_hybrid hơn s_conf_O, s_ent_O và s_knn ở precision@100 với khoảng tin cậy của hiệu số (bootstrap ghép cặp) không chứa 0.
3. Chi phí đo thật ≤ 30% một retrain.
4. Kết quả cùng chiều ở cả A và B. (Nếu chỉ một thí nghiệm đạt thì báo cáo nó như vậy, không gộp.)

Câu hỏi phụ (cũng chốt trước):
- s_hybrid có hơn s_rs không? Nếu không, KL chưa thêm giá trị so với confidence của R_s.
- `nn` có hơn `rand` cùng f, ghép cặp, không?
- Trần nhiễu: nếu Spearman giữa KL(R‖O) và KL(R2‖O) < 0.5 thì mốc quá nhiễu để kết luận; báo cáo, không tự đi tiếp.

Ba kết cục cần báo cáo trung thực: đạt; s_conf_O tốt ngang s_hybrid (khi đó không cần model phụ); R_s quá yếu (test acc thấp) làm KL cao giả.

## 8. Kiểm tra bắt buộc
Như v1 mục 10, cộng thêm:
- |F| = 500; ở B có đúng 250 nhóm `noisy` và 250 nhóm `clean`; F ∩ (D \ F) = ∅.
- assert nhãn B khớp torchvision như mục 1.
- Đưa s_main vào làm điểm dự đoán thì Spearman = 1, F1 = 1 ở cùng ngưỡng.
- Smoke test 1 epoch cho mọi stage, output ghi riêng; **không** dùng kết quả smoke (`epochs` trong `runs_summary.csv` phải bằng 50 ở bản chạy thật; cờ `SMOKE` phải tắt và log ra ở đầu mỗi notebook).

## 9. Stage
| Stage | Việc | Kiểm tra |
|---|---|---|
| 0 | tests, smoke, tải và kiểm tra CIFAR-100N | assert mục 8 |
| 1 | A: O, R, R2 | ghi test acc, trần nhiễu; Spearman trần < 0.5 thì dừng và báo |
| 2 | A: R_s `rand` f = 0.10, 0.20, 0.40 và `nn` f = 0.20, seed 0 | ghi test acc của R_s |
| 3 | A: seed 1, 2 | |
| 4 | B: O, R, R2 | như stage 1 |
| 5 | B: R_s như stage 2 và 3 | |
| 6 | đánh giá cả hai (CPU) | |

Không có cổng nào dựa trên acc của O trên F hoặc trên KL. Không dùng `--force` để vượt cổng đã sửa.

**Chi phí ước tính (chưa đo, theo v1 khoảng 10 phút một lần train 50 epoch trên 50k ảnh):** mỗi thí nghiệm khoảng 3 lần train đầy đủ cộng 12 run phụ, tổng cỡ 5–6 lần retrain, khoảng 1 giờ GPU. Cả hai thí nghiệm khoảng 2 giờ. Đo thời gian run đầu tiên và so với quota Kaggle trước khi chạy tiếp.

## 10. Giới hạn cần ghi
- Mỗi thí nghiệm một forget set; seed chỉ có ở model phụ. Kết luận ở mức pilot.
- Nhãn CIFAR-100N là nhiễu do người, có tương quan với hình ảnh, nên một phần mẫu nhiễu vẫn suy ra được từ retain. Đây là đặc điểm, không phải lỗi.
- s_hybrid là giả thuyết sinh sau khi xem kết quả v1; tiêu chí ở mục 7 là lần kiểm chứng đầu tiên của nó.
- Model phụ có recipe khác (batch, lr, số bước) so với model chính.
- Chưa chạy thuật toán unlearning. Đánh giá Leak trên phần `nonrec` là bước sau, chỉ làm nếu H1 và H3 đạt.
