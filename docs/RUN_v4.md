# v4.1 — chạy Kaggle

Đây là implementation của [đặc tả v4.1](SETUP_v4.md), không thay thế v3.1. Không lấy kết quả v3.1 làm số của v4.1.

## Notebook và đầu ra

| Thứ tự | Notebook | Stage | Đầu ra mới |
|---|---|---|---|
| 0 | kaggle_v4_nb0_prep | prep | split, V, F_cal/F_test, O/R/R2, reference, hash |
| 1 | kaggle_v4_nb1_rs_stop | rs_stop | 24 run chính E1 (A,B × 4 × 3), 18 lần đổi H; E1_choice.json, E1_rs_stop.csv, E1_H_stability.csv |
| 2 | kaggle_v4_nb2_rs_size | rs_size | E2 (4 κ × 2 × 3, dùng lại κ=20 E1 khi đúng cấu hình); E3_threshold.csv, E3_gate.json, E2_choice.json, độ lệch đích |
| 3 | kaggle_v4_nb3_tune | tune | Optuna SQLite, trial csv, diag.md, hparams_*.json |
| 4 | kaggle_v4_nb4_neggrad | neggrad | 138 run |
| 5 | kaggle_v4_nb5_salun | salun | 138 run |
| 6 | kaggle_v4_nb6_scrub | scrub | 138 run, kể cả cờ kiểm chứng SCRUB |
| 7 | kaggle_v4_nb7_report | report | report_operational.csv, report_static_at_V_drop3.csv, seed summaries, ci_v4.csv, criteria_v4.csv, static_curves.csv, figures/, summary.md |
| 8 | kaggle_v4_nb8_large | large | estimate.json, E2b.csv, comparison.json hoặc thông báo quota |

Mỗi ô E4: 48 run vận hành + 9 quét k + 12 run cố định = 69. Sáu ô = 414 run (288 chính, 54 quét k, 72 run cố định). Không ghép lẫn hai nhóm kết quả.

1. Dùng cùng commit sạch ở tất cả notebook; sửa REF thành SHA đã chốt trước khi chạy chính thức. Bật Internet (clone/tải CIFAR), GPU cho nb0–6 và nb8. nb7 dùng CPU.
2. Sau mỗi notebook, Save Version rồi tạo Kaggle Dataset từ thư mục `/kaggle/working/v4_<stage>`. Đặt INPUT đúng đường dẫn output của notebook ngay trước. Stage tiếp theo copy output tích lũy, kiểm tra commit, split và hash. Không dùng output v3.1.
3. Nếu gặp RESUME.md, lưu output chưa xong, gắn làm Input mới và đặt RESUME bằng đường dẫn đó; thay INPUT, không cần thêm lại output cũ nếu đã nằm trong output tích lũy. DONE chỉ ghi sau khi file hoàn chỉnh, kèm SHA-256. Loại tệp dữ liệu/mô hình khỏi GitHub; không đưa checkpoint, logits hay token vào commit.
4. STOPPED.md là cổng lỗi: đọc nguyên nhân và dừng. Không có cờ ép qua E3. Nếu E3 fail có thể chạy report riêng để tổng kết E1–E3 (E4 sẽ thiếu, không gán pass). Nếu tuning NegGrad/SalUn bị cờ kiểm chứng thì dừng; SCRUB chỉ bỏ qua đúng cờ kiểm chứng J/KL, vẫn phải có bộ hparams và T* hợp lệ.
5. Giữ ngân sách phiên đủ thấp so với giới hạn thực tế; lệnh in thời gian thật và ước lượng theo run đầu. Resume theo đơn vị run hoàn thành; một run train chưa hoàn thành sẽ chạy lại từ đầu. Optuna dùng SQLite và resume study. Có thể tách stage tune theo `--tune-method neggrad|salun|scrub` nếu cần giữ ngân sách, dùng output tích lũy.

## E2b: dữ liệu lớn (chỉ chọn mẫu)

Chuẩn bị input **ImageNet downsampled 32×32 thật** từ bản dữ liệu được phép sử dụng, không tự sinh/thay nhiễu vào nghiên cứu. Trainer đọc ảnh bằng mmap trên CPU, chuyển từng batch lên GPU. Định dạng thư mục:

- `images.npy`: uint8 NHWC, kích thước (N,32,32,3).
- `labels.npy`: int, (N,), class ID 0..999 (ImageNet32), hoặc 0..99 (ImageNet100; remap trước khi chạy).
- ImageNet32 cần ít nhất 1,200,000 train images; ImageNet100 ít nhất 100,000. Người dùng xác nhận nguồn dữ liệu và class mapping; kiểm tra dạng/kích cỡ/hash không chứng minh được provenance.

```bash
python run.py --exp v4 --stage large --inputs /kaggle/input/v4-report \
  --large-data /kaggle/input/imagenet32 --large-fallback-data /kaggle/input/imagenet100 \
  --out /kaggle/working/v4_large --time-budget-hours 9.5
```

Nếu ước lượng trên GPU phiên vượt budget, tự chuyển sang ImageNet100 **chỉ khi** người dùng cung cấp fallback data. Nếu không có dữ liệu đúng hoặc không đủ giờ thì dừng, không sinh số. Có thể chọn `--large-kind imagenet100` nếu đã xác nhận ImageNet32 không đủ quota. Báo số lớp, số retain, loại dữ liệu, thời gian, CI; không quy chênh AUROC chỉ cho cỡ retain.

## Quyết định triển khai chốt trước tại chỗ đặc tả để mở

- Seed split 0; V/S/H phân tầng theo nhãn train (nhãn người gán ở B). S chia đều theo lớp; seed riêng cho S/H. E1/E2 cùng chọn **một** variant/κ thỏa cả A và B. H phụ dùng 3 seed chia H mới cho mỗi seed S. Không dùng R để dừng R_s; AUROC F_cal dùng R chỉ để đánh giá/chọn cấu hình nghiên cứu. AUROC để chọn dùng p_Rs đã temperature-scale; vẫn báo raw.
- Plateau: warmup tuyến tính theo epoch 5 epoch; sau 5 epoch không cải thiện giảm LR ×0,1; nếu đã giảm 2 lần và thêm 5 epoch không cải thiện thì dừng (trần 100), phục hồi checkpoint loss H thấp nhất. Temperature fit log(T) trong [-7,7], chỉ dùng H/V.
- E3: chọn trên toàn F, đánh giá mask riêng trên F_cal và F_test. Đối chứng q=20/40/60% dùng top score không ngưỡng với đúng cỡ q; thêm top-score matched-n, conf_O và RAND đúng n. conf_O = 1 − p_O(y) (như v3). Tie giải bằng ID nhỏ. Vì “rõ rệt” chưa chỉ định ngưỡng số, đặt cổng trước khi chạy: **cận dưới CI 95% paired precision(τ_argmax,k=∞) − matched RAND > 0 trên F_cal cả A,B**. P3 trên F_test chỉ là báo cáo, không dùng đi tiếp.
- Mẫu p_Rs ≥ p_O đạt từ đầu. Mọi mẫu ban đầu được chọn được kiểm tra sau mỗi bước; nếu về sau vượt đích thì trở lại active. E4 dùng λ∈{.25,.5,.75,1} và ε=3 điểm, không tune. V được kiểm tra bước 1..10, mỗi 5 bước sau đó, thêm kiểm tra ở cuối/bước đạt target để không trả về checkpoint ngoài ngân sách. NaN trả checkpoint hữu hạn gần nhất còn trong ngân sách; brake trả checkpoint gần nhất đã qua đo V. Đo p_U ở eval fp32.
- SCRUB giữ định nghĩa “bước” v3: một iteration gồm cập nhật forget (nếu còn pha maximize) và retain; kiểm tra active sau iteration. T_max/milestones làm tròn lên bội 5 như v3.1. Static không có phanh/đích; nếu sel rỗng, NegGrad/SalUn không cập nhật, SCRUB giữ retain steps, ghi n=0. SalUn tạo mask từ tập được chọn ban đầu.
- Tuning dùng đúng search space và cơ chế Optuna v3; J và ràng buộc đo V và tune_retain, F_cal. MIA dùng V trong tuning diagnostics; test CIFAR chỉ xuất hiện ở báo cáo (TA toàn 10,000; 500 mẫu dùng MIA cũng thuộc test nhưng không ảnh hưởng điều khiển). Metric KL/JS/gap giữ logits gốc, nhiệt độ chỉ dùng score và đích. 
- P4 kiểm tra monotonic trên mean ba seed ở từng ô, không bỏ ô. P5 so sánh overforget điểm trung bình < ALL và cận dưới CI leak ≤0; P6 báo chi phí từng run và trung bình seed trong từng ô/λ, mỗi run chỉ dùng một R_s. Không diễn giải các tiêu chí yếu như một chứng minh tương đương. Bootstrap 2000 lần ghép cặp mẫu và seed.
- Cost so cùng GPU theo recipe v3: retrain benchmark epoch × 50; proxy benchmark epoch gồm H validation × số epoch thực dừng. Báo riêng thời gian R_s thực đã đo ở notebook E1/E2, calibration/score, quên, kiểm tra p_U và V; đánh giá khoa học/ghi file không tính chi phí vận hành. E1 so thời gian train giữa cùng loại GPU (dừng nếu khác loại); E2 báo ratio từ benchmark retrain 1 epoch × 50 trên GPU tương ứng. Bench proxy là ước lượng, không tuyên bố số đo train R_s toàn phiên ở GPU đó.
- E2b dùng V 25 ảnh/lớp, H 50 ảnh/lớp nếu đủ, ImageNet normalization; nếu không đủ mỗi lớp thì dừng và báo. Benchmark 1 epoch cho từng cấu hình, ước lượng plateau theo trần 100 trước khi bắt đầu.

## Kiểm tra

```bash
python tests_v4.py
python -m compileall -q run_v4.py src/v4_core.py src/train_v4.py src/tune_v4.py src/unlearn_v4.py src/report_v4.py src/large_v4.py
```

Tests CPU kiểm tra logic/split/threshold/calibration/CI/kế hoạch run. Chạy thêm kiểm tra có torch và GPU ở notebook prep. Không lấy smoke/test giả làm kết quả nghiên cứu.


## Sửa phân tầng S khi lớp thiếu ảnh

S được phân bổ gần đều theo lớp, giới hạn bởi số ảnh còn lại sau khi dành đủ quota H; số thiếu được phân phối vòng qua những lớp còn khả năng. CIFAR vẫn giữ đúng |S| = κ × 500 và H = 50 mỗi lớp. Nếu không đủ tổng khả dụng thì dừng. Hạt giống cố định, không trùng mẫu. Với những phân chia cũ vốn đủ quota, S/H không đổi.

Chỉ với output v4.1 gốc (commit 1cb42e79 hoặc 7249a56c), có thể dùng cờ --migrate-proxy-fix để tiếp tục output prep/E1 hoặc E2 chưa xong. Code kiểm tra hash của prep và các run đã hoàn thành, tính lại S/H, chỉ tái sử dụng nếu từng tập trùng tuyệt đối; ghi migration_proxy_fix.json để giữ nguồn gốc commit cũ. Không tự chuyển output E2 đã hoàn tất hoặc tuning. Nếu kiểm tra không đạt, dừng và báo. Tiếp tục theo cùng commit mới cho mọi stage sau.
