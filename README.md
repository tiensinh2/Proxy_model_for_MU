# Proxy model for MU

Kiểm tra xem cặp model nhỏ (train trên láng giềng của forget set F) có tìm được cùng những mẫu có KL cao
như cặp model đầy đủ không. Đặc tả đầy đủ: [`docs/SETUP.md`](docs/SETUP.md). Chưa chạy thuật toán unlearning ở bản này.

## Cấu trúc

```
src/config.py     mọi hằng số (mục 3-7)
src/data.py       nạp CIFAR-10, split.npz, augment trên GPU
src/model.py      ResNet-18 CIFAR (forward(x, return_features=False))
src/train.py      train(...) -> model, log
src/neighbors.py  danh sách 53 run, đặc trưng, kNN, N_k, tập ngẫu nhiên
src/scores.py     KL, s_main, s_proxy, s_hybrid, s_knn, s_rs, s_conf_O
src/evaluate.py   ngưỡng, metric, bootstrap, hình, summary.md
run.py            chạy theo stage
tests.py          kiểm tra bắt buộc (mục 10)
notebooks/kaggle_run.ipynb
```

## Chạy

```
python run.py --stage {0..5} --out /kaggle/working [--resume-from <thư mục output cũ>]
```

| Stage | Việc | Cổng kiểm tra (tự động) |
|---|---|---|
| 0 | tests, rồi smoke 1 epoch cho cả pipeline ở `<out>/smoke` | tất cả pass |
| 1 | O, R, R2 | test acc >= 92% (chỉ chặn dưới); O nhớ nhóm clean và dup (acc >= 95%); s_main flip > dup. acc của O trên từng nhóm chỉ ghi lại |
| 2 | láng giềng; k=10, seed 0, `nn` và `rand`, 50 epoch, và cặp `nn` 200 epoch | test acc của Rs không gần 10% |
| 3 | k=30, 50 seed 0; `mix` và `rand2` ở k=10 seed 0 | |
| 4 | seed 1, 2 | |
| 5 | đánh giá (CPU đủ) | |

Tổng 3 + 36 + 12 + 2 = 53 run. Không đạt cổng thì `run.py` dừng (mã thoát 3) và báo. Chỉ dùng `--force` sau khi đã đọc
kết quả và quyết định chạy tiếp. `max_lr` chỉ được chỉnh ở stage 1 theo accuracy, không theo KL; ghi lại giá trị đã dùng.
Ngưỡng của cổng nằm ở `src/config.py` (`GATE*`). Không có cổng cho acc của O trên F hay trên nhóm flip vì O là model cho trước.

Mỗi run ghi `runs/{run_id}/` (`logits_F.npy`, `logits_test.npy`, `log.json`, `DONE`; `model.pt` chỉ cho O, R, R2).
`log.json` có commit hash; mọi run dùng để so sánh phải cùng một commit (`summary.md` cảnh báo nếu không).
Run đầu tiên của mỗi batch size in ước lượng tổng thời gian so với quota (`--gpu-quota-hours`, mặc định 30).
Kaggle: bật GPU và Internet, mở phiên mới thì gắn output phiên trước làm input và dùng `--resume-from`.

## Đầu ra

`split.npz`, `neighbors_k{k}.npz`, `neighbors_stats.json`, `scores.csv`, `results_thresholds.csv`,
`results_ranking.csv` (cả hiệu số ghép cặp và tỉ lệ so với trần nhiễu), `runs_summary.csv`, `cost.csv`,
`figures/fig1..fig5`, `summary.md` (chỉ số liệu đã chạy, ghi rõ run lỗi hoặc thiếu).
Chỉ commit kết quả nhỏ vào `results/` khi đã chạy thật, kèm commit hash. Không commit dữ liệu, trọng số, logits, token.

## Ground truth cho nhóm flip

`flip_memorized` = mẫu flip mà O đoán đúng nhãn đã train (argmax của O khớp `train_label`); còn lại là
`flip_not_memorized`. Quy tắc cố định theo O, không phụ thuộc điểm của model phụ. AUROC flip vs dup
(`auroc_flip_dup`) chỉ tính trên flip_memorized; `auroc_flipnm_dup` (flip_not_memorized vs dup) và
`auroc_flip_dup_allflip` (định nghĩa cũ, toàn bộ flip) báo riêng. Tiêu chí chính (top 20% của s_main trên toàn F)
không đổi. Nhóm flip gộp vẫn dùng cho Spearman và top 20% theo nhóm ở câu hỏi phụ.

## Quyết định cài đặt ở chỗ spec để mở (đều ghi trong `log.json` hoặc code)

- OneCycleLR dùng `cycle_momentum=False` để momentum giữ đúng 0.9 như spec.
- Logits của đánh giá tính ở fp32 (không autocast); train dùng AMP fp16.
- Augment train: zero padding 4 + crop + lật, trên uint8 trước khi normalize. Bản `dup` dùng reflect padding đúng như spec;
  contrast nhân quanh trung bình pixel của ảnh.
- Làm tròn `round(q*n/100)` là nửa lên (n = 250, q = 5 cho 13; n = 125, q = 5 cho 6).
- Mẫu dương theo ngưỡng tuyệt đối: `s_main >= tau`. Hoà khi xếp hạng: theo ID nhỏ hơn.
- Chọn `tau_proxy` trên F_cal: hoà F1 thì lấy tau lớn nhất. Với ngưỡng phân vị, tập dương của F_cal và F_test được
  tính riêng trong từng split, `tau_proxy` chọn trên F_cal rồi dùng nguyên cho F_test.
- Tiêu chí chính chưa chốt k: `summary.md` báo cả k = 10, 30, 50, không chọn k đẹp nhất.
- Bootstrap 2000 lần theo mẫu, chung một bộ resample cho mọi điểm nên hiệu số là ghép cặp.
- Run thiếu seed: biến thể dùng các seed có đủ cặp (Rs, Os) và `summary.md` ghi rõ chưa đủ seed.
- cuDNN không đảm bảo tái lập từng bit dù đã đặt `random`, `numpy`, `torch`, `torch.cuda`.

## Trước khi push

```
python tests.py --no-gpu
```

## DEV (không dùng trên Kaggle)

`MU_DEV=1` dùng ảnh giả và mạng hẹp để kiểm tra pipeline trên máy không có GPU hay CIFAR. Output nằm ở `<out>/dev`,
kết quả không có giá trị khoa học.

## v2: CIFAR-100 và CIFAR-100N (chỉ model phụ R_s)

Đặc tả: [`docs/SETUP_v2.md`](docs/SETUP_v2.md). Code mới: `run_v2.py`, `tests_v2.py`, `src/data_v2.py`, `src/runs_v2.py`,
`src/scores_v2.py`, `src/evaluate_v2.py`, notebook `notebooks/kaggle_run_v2.ipynb`. v1 (`run.py`) giữ nguyên.

```
python run_v2.py --stage {0..6 | 1-6 | 1,2,3} --out /kaggle/working [--resume-from <thư mục output cũ>]
```

| Stage | Việc | Kiểm tra |
|---|---|---|
| 0 | tests, tải và kiểm tra CIFAR-100N, smoke 1 epoch (output `<out>/v2_smoke`) | assert mục 8 |
| 1 | A: O, R, R2 (CIFAR-100, F ngẫu nhiên 500) | ghi test acc; trần nhiễu Spearman < 0.5 thì dừng |
| 2 | A: R_s `rand` f = 0.10, 0.20, 0.40 và `nn` f = 0.20, seed 0 | ghi test acc của R_s |
| 3 | A: seed 1, 2 | |
| 4 | B: O, R, R2 (CIFAR-100N, nhãn nhiễu cho mọi mẫu) | như stage 1 |
| 5 | B: R_s (seed 0, 1, 2) | |
| 6 | đánh giá A và B (CPU) | |

Output ở `<out>/v2/{A,B}/` (`split_X.npz`, `runs/`, `nn_retain.npz`, `knn20.npz`, `scores.csv`, `results_thresholds.csv`,
`results_ranking.csv`, `table_2x2.csv`, `table_groups.csv`, `runs_summary.csv`, `cost.csv`, `figures/`, `summary.md`) và
`<out>/v2/summary_v2.md` (tiêu chí (4): cùng chiều ở A và B, báo riêng từng thí nghiệm).

Quyết định cài đặt ở chỗ spec v2 để mở:
- Chuẩn hoá ảnh dùng mean/std của CIFAR-100 (v1 dùng của CIFAR-10); các thứ khác theo v1.
- `nn`: S không phụ thuộc seed (chỉ seed train khác nhau). `rand`: rng theo (f, seed).
- `rec` theo R (seed 0) dùng `p_R >= ngưỡng` (0.5, quét 0.1 và 0.3) và bản phân vị (20% thấp nhất của p_R là `nonrec`);
  `dep` dùng `s_main >= tau` (0.5, quét 0.1 và 1) và bản top 20%. Bảng 2x2 đủ mọi cặp ở `table_2x2.csv`.
- Trong bootstrap, nhóm (rec, dep, memorized, nonrec) cố định theo mẫu từ dữ liệu gốc, không tính lại theo từng lần resample.
- Spearman trong nhóm nhỏ hơn 20 mẫu để NaN.
- Cờ "R_s yếu": test acc R_s < 0.5 x test acc R (ngưỡng của code, chỉnh ở `V2_RS_WEAK_RATIO`).
- Chi phí = thời gian train R_s / thời gian train R, đo thật từ `log.json` (trung bình theo seed).
- Stage 6 dừng nếu có run có `epochs` khác 50 hoặc cờ smoke bật (không dùng kết quả smoke làm kết quả thật).
- CIFAR-100N tải từ `raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-100_human.pt` (hoặc file cùng tên
  trong `/kaggle/input`); assert `clean_label` trùng nhãn CIFAR-100 train, in tỉ lệ nhiễu (kỳ vọng 0.40 ± 0.05) và số mẫu mỗi lớp;
  lệch hoặc không tải được thì dừng và báo, không thay bằng nhiễu tự sinh.

## v3: unlearn chỉ trên các mẫu được phân loại "cần quên"

Đặc tả: [`docs/SETUP_v3.md`](docs/SETUP_v3.md). Code: `run_v3.py` (luồng một lệnh), `tests_v3.py`, `src/select_v3.py`, `src/unlearn.py`,
`src/metrics_v3.py`, `src/evaluate_v3.py`; dùng lại `src/data_v2.py`, `src/runs_v2.py`, `src/scores_v2.py` và `run_v2.py` (train). v3 tự train O, R, R2 và R_s,
không cần output của v2.

```
python run.py --exp v3 --datasets A,B --out /kaggle/working/v3 [--time-budget-hours 11] [--reuse <output cũ>] [--p2-margin 0.10] [--extras]
```

Thứ tự trong một lần chạy: tests không cần GPU và preflight (1 bước mỗi phương pháp) -> mỗi dataset: split và kiểm tra toàn vẹn, O/R/R2, R_s (rand,
f = 0.2, seed 0-2), điểm và chọn tập, tham chiếu, unlearn (3 phương pháp x 15 chiến lược) -> đánh giá. Bước hoặc run đã có `DONE` thì bỏ qua.
Lỗi toàn vẹn dữ liệu (|F|, split, nhãn CIFAR-100N không khớp, logits tái tạo lệch) -> `STOPPED_<dataset>.txt` rồi chạy tiếp dataset còn lại; vấn đề chất lượng
(test acc thấp, R và R2 lệch, trần nhiễu thấp, ORACLE kém RAND ở ô đầu tiên) chỉ gắn cờ trong `summary.md`.

`--time-budget-hours`: không bắt đầu run mới nếu thời gian run cùng loại gần nhất x 1.15 làm vượt ngân sách; run đang chạy được hoàn tất, ghi `RESUME.md` và thoát sạch.
`/kaggle/working` không được giữ giữa các phiên: lưu output thành Kaggle Dataset và chạy lại với `--reuse`. Chỉ run có cùng commit (sạch), split, seed, siêu tham số
và tập forget mới được dùng lại; run khác train lại.

Output: `<out>/{A,B}/` (`split_X.npz`, `runs/`, `scores.csv`, `selection.*`, `reference.npz`, `timing_ref.json`, `retain_eval.npy`, `mia_*`, `unlearn/<phương pháp>/<chiến lược>/`),
và ở gốc `summary.md`, `report.md`, `report_table.csv`, `criteria_v3.csv`, `timing.csv`, `hparams.json`, `figures/pareto_*.png`.

Chỉ số (mỗi dataset x phương pháp x chiến lược x δ in {0.5, 1, 2}, trên toàn F_test): UA (= 1 - forget acc), RA, TA, MIA-efficacy, Avg Gap (trung bình |U - R|
của bốn chỉ số đó), KL(R||U), Leak_KL, OverForget_KL, JS, activation distance, UA tách selected/unselected/need/noneed, AUROC membership, và T_total/T_retrain.
MIA-efficacy: hồi quy logistic trên entropy phân biệt 500 mẫu retain cố định với 500 mẫu test cố định (`mia_test_idx.npy`, không giao với test dùng cho TA),
rồi báo tỉ lệ F_test bị phân loại là "không thuộc train".

Quyết định cài đặt ở chỗ spec để mở:
- **TA tính trên test trừ 500 mẫu MIA-test (9,500 mẫu)** vì spec yêu cầu hai tập không giao nhau; spec cũng ghi "test 10,000". 500 mẫu MIA-retain lấy khác `retain_eval`.
- Checkpoint mỗi 50 bước cho cả ba phương pháp, tối đa 30 checkpoint (1500 bước), cộng điểm xuất phát (U = O). NegGrad dừng sớm khi retain acc giảm quá 5 điểm.
- BatchNorm giữ thống kê chạy khi unlearn; tham số affine vẫn được cập nhật.
- SCRUB: teacher là O; mỗi bước lặp gồm một bước tối đa hóa KL (nhiệt độ T) trên batch U (chỉ trong `max_iters` bước đầu) rồi một bước tối thiểu hóa gamma*CE + alpha*KL
  trên batch retain. SalUn: mặt nạ giữ top `ratio` trọng số theo |gradient| của CE trên U tại O (ngưỡng toàn cục); mỗi bước dùng batch U nhãn ngẫu nhiên (khác nhãn thật) cộng batch
  retain, nhân gradient với mặt nạ và đặt lại trọng số ngoài mặt nạ về giá trị của O (kiểm tra `unmasked_params_changed = 0`).
- **Siêu tham số cố định, không pilot**, ghi `hparams.json`. Lưới trong literature đã đối chiếu (SCRUB: lr {5e-4, 1e-3, 5e-3, 1e-2}, ResNet msteps = 2; SalUn: lr {5e-3, 1e-2, 1e-1},
  ngưỡng mask {0.1..1.0}); **mặc định chính xác của repo REGUN, SalUn, SCRUB chưa kiểm tra được** và tôi không có repo REGUN, nên ba phương pháp được cài lại từ mô tả. Mặc định có thể không tối ưu cho CIFAR-100.
- Chi phí: T_unlearn = thời gian train tích lũy tới checkpoint đạt δ (loại eval và lưu file, có tính thời gian tạo mặt nạ SalUn). T_select = T_train(R_s một seed) + T_infer(R_s trên F)
  (+ T_infer(O trên F) với s_hybrid); conf_O = T_infer(O); ALL và RAND = 0; ORACLE không có chi phí hợp lệ. T_infer đo bằng ResNet-18 của O (cùng kiến trúc với R_s).
  Báo cả T_select một seed và ba seed; tiêu chí chi phí dùng một seed. T_retrain = thời gian train R của chính dataset đó trong lần chạy này.
  Chi phí hiệu chuẩn θ (cần R và R2) không nằm trong T_total.
- θ: balanced accuracy cực đại trên F_cal, hoà thì θ lớn nhất. RAND(S, k) lấy ngẫu nhiên trong F cùng cỡ với U(S, k).
- Mốc so sánh: checkpoint đầu tiên mà TA giảm >= δ điểm; chưa đạt thì "not_reached". Ô chỉ "đánh giá được" khi ALL, ORACLE, conf_O, S và RAND_S đều đạt δ; chiến lược nhiều seed dùng các seed đã đạt.
- Một ô đạt khi tồn tại S in {s_rs, s_hybrid} sao cho cùng một S thỏa P1, P2, P3; "có lợi chi phí" khi thêm chi phí (một seed) <= 0.30.
- Chưa cài các biến thể phụ: NegGrad+, đưa mẫu F không chọn vào retain. Chiến lược top-m: `--extras`.
- Cờ "test acc thấp bất thường" (ngưỡng 0.60 cho A, 0.40 cho B) và "R, R2 lệch > 2 điểm" là ngưỡng của code (`V3_FLAG_*`).
