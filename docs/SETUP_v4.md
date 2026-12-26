# Đặc tả v4.1: dừng R_s không cần test, chọn mẫu theo ngưỡng + k, điều chỉnh độ quên bằng λ

Bản này **bổ sung** cho v3.1 (`docs/SETUP_v3.md`). Phần nào không nói khác thì giữ nguyên: cấu trúc repo, cách chạy Kaggle, recipe train O/R/R2, ba phương pháp quên, công thức KL, bootstrap, đo thời gian, quy tắc commit. Chỗ nào không chạy được thì **dừng và báo**, không tự đổi thiết kế, không điền số chưa chạy. Mọi giá trị số mới trong bản này là **đề xuất chốt trước**, chưa được kiểm chứng.

## 0. Câu hỏi

| Mã | Câu hỏi |
|---|---|
| Q1 | Dừng R_s theo loss trên tập validation H có chọn mẫu tốt ngang OneCycle 50 epoch, với thời gian không lớn hơn không? |
| Q2 | Số ảnh train R_s tính theo m = κ·\|F\| cần κ bao nhiêu? Trên tập retain lớn hơn, m cố định có còn giữ được chất lượng không? |
| Q3 | Chọn n = min(k, số mẫu vượt ngưỡng) có tốt hơn q% cố định không? |
| Q4 | Đích theo từng mẫu với tham số λ có điều chỉnh được độ quên một cách đơn điệu không? |

Không câu nào dùng R để chọn mẫu, dừng hay tuning. **R và R2 chỉ để đánh giá.** Riêng việc chọn biến thể ở E1 và κ ở E2 có nhìn vào chỉ số tính từ R: đây là phát triển phương pháp, phải ghi rõ trong báo cáo.

## 1. Chia dữ liệu (khác v3.1)

| Tập | Lấy từ | Cỡ (CIFAR-100) | Dùng cho |
|---|---|---|---|
| V | train, cắt **trước khi train O** | 2.500 (25 mỗi lớp) | tuning, phanh ε, so sánh cùng mức giảm acc |
| D | train \ V | 47.500 | train O |
| F | ngẫu nhiên từ D | 500 (F_cal 250, F_test 250) | tập cần quên |
| D_r | D \ F | 47.000 | train R, R2 |
| S | ngẫu nhiên từ D_r, phân tầng theo lớp | m = κ·\|F\| | train R_s |
| H | D_r \ S, phân tầng theo lớp | 5.000 (50 mỗi lớp) | dừng R_s, temperature scaling |
| Test | test CIFAR-100 | 10.000 | **chỉ báo cáo** |

- A: nhãn gốc, F ngẫu nhiên. B: CIFAR-100N, F gồm 250 nhãn nhiễu và 250 nhãn đúng. V và H ở B dùng nhãn người gán.
- S và H chia bằng seed riêng, chốt trước khi train. Kiểm tra V, F, S, H không giao nhau như đặc tả; sai thì dừng.
- Vì O train trên 47.500 ảnh, **phải train lại O, R, R2**. Số của v3.1 không so trực tiếp được.

## 2. E1: cách dừng R_s (κ = 20, A và B, 3 seed)

| Biến thể | Lịch LR | Dừng |
|---|---|---|
| oc50 (mốc) | OneCycle, max 0,05 | hết 50 epoch |
| oc20, oc30 | OneCycle trọn chu kỳ | hết 20 hoặc 30 epoch |
| plateau | warmup 5 epoch tới 0,05, rồi nhân 0,1 khi loss H không giảm 5 epoch | hạ LR 2 lần mà không cải thiện thêm; trần 100 epoch |

- plateau lấy checkpoint có cross-entropy trên H thấp nhất.
- Sau khi dừng, fit một hệ số nhiệt độ T_s trên H. Lưu điểm trước và sau scaling.
- Ghi mỗi epoch: loss H, acc H, thời gian. Thêm AUROC trên F_cal (dùng R, chỉ để phân tích). **Mọi việc chọn ở E1, E2 và cổng ở E3 dùng F_cal; F_test chỉ để báo cáo.**

**Tiêu chí:** nhận plateau nếu ở cả A và B, AUROC trung bình không thấp hơn oc50 quá 0,01 (hiệu số ghép cặp trên F_cal, báo kèm CI 95%) và thời gian train không lớn hơn. Đây là quy tắc chọn, không phải bằng chứng hai cách ngang nhau (sai số chuẩn AUROC với 250 mẫu khoảng 0,03). Nếu không đạt, chọn biến thể OneCycle ngắn nhất thỏa điều kiện AUROC; không có thì giữ oc50.

**Kiểm tra H:** với biến thể được chọn, đổi 3 seed chia H. Báo độ dao động của epoch dừng và AUROC.

## 3. E2: cỡ tập train R_s (cách dừng lấy từ E1)

- κ ∈ {5, 10, 20, 40}, tức m = 2.500, 5.000, 10.000, 20.000. |F| = 500. A và B, 3 seed.
- Đo: AUROC, AUPRC, precision và recall tại ngưỡng (mục 4), thời gian, tỉ số chi phí so với retrain.
- Chọn κ nhỏ nhất có AUROC không thấp hơn κ = 40 quá 0,02 (hiệu số ghép cặp trên F_cal, kèm CI 95%; cũng chỉ là quy tắc chọn).

**E2b, tập retain lớn hơn (chỉ đo chất lượng chọn, không chạy quên):**
- Dữ liệu: ImageNet 32×32 đầy đủ; nếu không kịp quota thì ImageNet-100 (chỉ lớn hơn CIFAR-100 khoảng 2,5 lần, ghi rõ). Trước khi chạy, đo 1 epoch và báo ước lượng cho O, R, R2, R_s.
- |F| = 500, m ∈ {10.000; 20% của D_r}. H lấy 50 ảnh mỗi lớp nếu đủ.
- Câu cần trả lời: m = 10.000 cố định có giữ được AUROC so với 20% D_r không.
- Số lớp và độ khó khác CIFAR-100 nên không quy sự khác biệt AUROC chỉ cho cỡ retain.

## 4. E3: ngưỡng và k

**Ngưỡng τ (không cần R):**

| Tên | Mẫu vượt ngưỡng khi |
|---|---|
| τ_argmax (chính) | R_s đoán sai nhãn y |
| τ_p50 (phụ) | p_Rs(y) sau scaling < 0,5 |

**Chọn:** n = min(k, N_τ), với N_τ là số mẫu vượt ngưỡng. Xếp theo s_rs = 1 − p_Rs(y). k ∈ {100, 200, 300, ∞}. Không bao giờ chọn mẫu dưới ngưỡng.

**Đo trên F_cal cho cổng đi tiếp, F_test cho báo cáo:** n, precision, recall theo nhãn need (s_main ≥ 0,5). So với q% cố định (20, 40, 60) cùng n, conf_O cùng n, RAND cùng n.

E3 không cần chạy quên.

## 5. E4: điều chỉnh độ quên bằng λ

**Cùng một thang xác suất:** fit hệ số nhiệt độ T_O cho O trên V; p_O và p_U dùng T_O, p_Rs dùng T_s.

**Đích của mẫu i:** τᵢ(λ) = (1 − λ)·p_O(yᵢ) + λ·p_Rs(yᵢ), trong đó p_O, p_Rs đều sau scaling. λ ∈ {0,25; 0,5; 0,75; 1}. Không dùng λ > 1.

**Vòng lặp quên:**
1. Đo p_U(yᵢ) của mọi mẫu được chọn ở chế độ eval, sau mỗi bước.
2. Mẫu có p_U(yᵢ) ≤ τᵢ rút khỏi lô quên. Nếu bật lên trên τᵢ thì đưa lại.
3. Mẫu có p_Rs(yᵢ) ≥ p_O(yᵢ) coi như đã đạt từ đầu.
4. Dừng khi một trong ba điều xảy ra: mọi mẫu đã đạt (`target`); acc trên V giảm hơn ε so với O, đo mỗi bước trong 10 bước đầu rồi mỗi 5 bước, thời gian đo tính vào chi phí (`brake`, lấy checkpoint cuối còn trong ngân sách); hết T_max (`budget`). NaN thì giữ checkpoint hữu hạn gần nhất.

ε = 3 điểm. Không chạy ε = 1: trên 2.500 ảnh V mức này quá sát nhiễu.

**Theo phương pháp:**

| Phương pháp | Áp dụng tập đang hoạt động |
|---|---|
| NegGrad | lô ascent chỉ lấy từ tập đang hoạt động |
| SCRUB | bước quên chỉ lấy từ tập đang hoạt động; bước retain giữ nguyên |
| SalUn | mặt nạ tính một lần trên tập chọn ban đầu; lô random label chỉ lấy từ tập đang hoạt động |

Khi tập đang hoạt động rỗng thì dừng cả run.

**Chiến lược so (cùng λ, cùng ε):**

| Chiến lược | Tập quên |
|---|---|
| sel | s_rs, τ_argmax, k = ∞ |
| ALL | cả F |
| conf_O | cùng n với sel |
| RAND | cùng n với sel |

Mỗi ô (dataset × phương pháp): 4 chiến lược × 4 λ × 3 seed = 48 run. Chạy NegGrad và SalUn trước, SCRUB sau.

**Quét k (phụ):** λ = 1, k ∈ {100, 200, 300}, chiến lược sel.

## 6. Tuning siêu tham số

Như v3.1 mục 3c, chỉ đổi: `tune_test` thay bằng **V** ở cả J₁, J₂ và ràng buộc. Tuning trên ALL, A, seed 0, chạy theo bước cố định (không dùng λ). Đóng băng lr, momentum, clip, ratio, α, γ, T, T\*. T_max = 1,5 T\*. λ, k, ε là núm của người dùng, **không tune**.

**SCRUB:** J từng không đi cùng KL(R‖U). Nếu bị gắn cờ theo v3.1 mục 3c thì vẫn chạy, giữ nguyên trong tiêu chí và ghi cờ trong mọi bảng.

## 7. Metric

Giữ nguyên bộ chỉ số của v3.1 mục 4 (tính trên F_test; tách need/noneed và selected/unselected). Thêm:

- `stop_reason`, số bước thực chạy.
- Tỉ lệ mẫu đạt đích; khoảng cách trung bình p_U(y) − τᵢ lúc dừng.
- Độ giảm acc trên V và trên test (test chỉ báo cáo).
- Thời gian tách riêng: train R_s, chấm điểm, quên, **kiểm tra p_U mỗi bước**, đo V.

Hai cách đọc kết quả, không trộn:
- **Vận hành:** chỉ số tại điểm dừng theo λ và ε. Đây là kết quả chính.
- **So sánh chiến lược:** run riêng, không có đích λ và không có phanh (4 chiến lược × 3 seed mỗi ô, 72 run), chạy đủ T_max, nội suy tại cùng mức giảm acc trên V = 3 (như v3.1 mục 5). Kết quả phụ.

## 8. Tiêu chí (chốt trước)

| Mã | Đạt khi |
|---|---|
| P1 (Q1) | theo tiêu chí mục 2 |
| P2 (Q2) | tồn tại κ ≤ 20 đạt điều kiện mục 3 |
| P3 (Q3) | τ_argmax với k = ∞ có F1 (need) cao hơn q = 40% cố định ở cả A và B |
| P4 (Q4) | ở sel, acc trên F_test nhóm need (trung bình 3 seed) không tăng theo λ và ở λ = 1 thấp hơn ở λ = 0,25, ở ít nhất 4 trong 6 ô |
| P5 | ở cùng λ, sel có OverForget_KL thấp hơn ALL và CI ghép cặp 95% của hiệu số Leak_KL không nằm hoàn toàn trên 0 (tiêu chí yếu) |
| P6 (chi phí) | (train R_s + chấm điểm + quên + đo p_U và V) / retrain ≤ 0,30, một seed R_s |

Báo từng ô. Không loại ô, không chọn λ hay k sau khi thấy số để đưa vào tiêu chí. Ghi thêm λ có KL(R‖U) thấp nhất ở mỗi ô, chỉ để phân tích.

## 9. Thứ tự chạy

| Notebook | Việc | Điều kiện đi tiếp |
|---|---|---|
| nb0_prep | chia dữ liệu, train O, R, R2 (A, B) | kiểm tra toàn vẹn qua |
| nb1_rs_stop | E1 | chốt cách dừng |
| nb2_rs_size | E2 và E3 | chốt κ; xem precision tại ngưỡng |
| nb3_tune | tuning mục 6 | hparams đóng băng |
| nb4_neggrad, nb5_salun, nb6_scrub | E4 | |
| nb7_report | bảng, CI, tiêu chí | |
| nb8_large | E2b | chạy sau cùng, khi còn quota |

Run đầu tiên của mỗi notebook in thời gian thực và ước lượng tổng trước khi chạy tiếp.

Nếu precision tại ngưỡng ở E3 không cao hơn RAND rõ rệt, **dừng trước E4** và báo.

## 10. Giới hạn cần ghi
- P5 được lợi sẵn: sel bỏ qua nhiều mẫu noneed nên OverForget_KL dễ thấp hơn.
- P3 ở B gần như chắc đạt: khoảng 80% là need nên q = 40% có recall tối đa 0,5.

- R_s yếu hơn R, nên λ = 1 có thể đã quên quá tay. λ chưa có cơ sở lý thuyết.
- Đích p_Rs phụ thuộc seed của S; báo độ lệch qua 3 seed.
- S lấy sau khi đã bỏ F. Khi vận hành thật, mẫu bị yêu cầu xóa có thể nằm trong S: **chưa giải quyết** trong bản này.
- V phải được chừa từ trước khi train O; mô hình đã train trên toàn bộ dữ liệu thì không có V sạch.
- F_cal và F_test là hai nửa của cùng F.
- Mẫu không được chọn vẫn nằm trong dữ liệu đã train: đây không phải bảo đảm xóa dữ liệu theo quyền riêng tư.
