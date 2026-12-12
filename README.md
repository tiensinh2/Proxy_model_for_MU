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

Đặc tả: [`docs/SETUP_v3.md`](docs/SETUP_v3.md). Code: `run_v3.py` (luồng một lệnh), `src/tune_v3.py` (Optuna), `src/unlearn.py`, `src/select_v3.py`, `src/metrics_v3.py`,
`src/evaluate_v3.py`, `tests_v3.py`; dùng lại `src/data_v2.py`, `src/runs_v2.py`, `src/scores_v2.py`, `run_v2.py` (train). v3 tự train O, R, R2 và R_s, không cần output của v2.

```
python run.py --exp v3 --datasets A,B --forget-sets 0,1,2 --out /kaggle/working/v3 [--time-budget-hours 11] [--reuse <output cũ>] [--extras] [--same-epoch]
```

Thứ tự ưu tiên (mục 8, mỗi bước độc lập có `DONE`, dừng sạch khi còn dưới 30 phút ngân sách):
1. tests không cần GPU và preflight (1 bước mỗi phương pháp);
2. **Hparams đã chốt (spec 3d):** nếu có `hparams_v3_frozen.json` cạnh `run_v3.py` (hoặc `--hparams-file <đường dẫn>`), pipeline nạp nó (cần `hp` theo từng phương pháp và `T_star` là dict phương pháp -> số bước), ghi `hparams.json` đóng băng và **không chạy Optuna**. SCRUB: nếu 2 x `max_iters` < 1.5 T\* thì `max_iters` được nâng để chạm được 1.5 T\*. Nếu không có file thì chạy Optuna như dưới.
   **Optuna** trên A, forget set 0: train O, rồi chọn siêu tham số cho NegGrad, SCRUB, SalUn -> `hparams.json` (đóng băng, dùng chung mọi chiến lược, dataset và forget set), kèm **T\*** của từng phương pháp (trung vị `best_step` của bộ được chọn trên 3 seed chạy lại ALL), chốt trước khi chạy bất kỳ chiến lược chọn nào;
3. forget set 0, hai dataset: R, R2, R_s, điểm, chọn tập, tham chiếu, **72 run unlearn** (3 phương pháp x 12 run x 2 dataset: ALL, s_rs, s_hybrid, conf_O, mỗi chiến lược 3 seed. **ORACLE và RAND đang tắt** bằng `###` trong `src/select_v3.py::strategy_ids`; bỏ `###` ở hai dòng đó thì quay lại 21 run mỗi ô và 126 run tổng. Khi tắt, P2, cận trên ORACLE và cổng ORACLE >= RAND không đánh giá được và `summary.md` ghi rõ; seed unlearn i ghép với seed R_s i). Mọi chiến lược trong cùng (dataset, phương pháp) dùng cùng hparams, batch size, seed và chạy đúng cùng số bước T_max = 1.5 T\*, đánh giá ở các mốc {0.25, 0.5, 0.75, 1.0, 1.5} x T\* (mốc chính 1.0 T\*);
4. biến thể phụ (chỉ khi có cờ): `--extras` thêm top-m, `--same-epoch` thêm ALL cùng số epoch trên forget set (mục 5);
5. forget set 1, 2: split_seed và seed train khác, train lại O, R, R2, R_s, dùng lại `hparams.json`, chạy toàn bộ chiến lược;
6. đánh giá: `summary.md` (cờ, Optuna, kết luận theo ô và theo forget set, tổng hợp qua forget set), `report_fs<f>.md`, `report_table_fs<f>.csv`, `report_interp_fs<f>.csv` (phân tích phụ cùng utility), `criteria_v3.csv`, `runs.csv` (cấu hình mỗi run), `timing.csv`, `figures_fs<f>/curves_<phương pháp>_<dataset>.png`.

Lỗi toàn vẹn dữ liệu -> `STOPPED_fs<f>_<dataset>.txt` rồi chạy tiếp; vấn đề chất lượng (test acc thấp, R và R2 lệch, trần nhiễu thấp, ORACLE kém RAND ở ô đầu tiên) chỉ gắn cờ.
Phương pháp có run NaN hoặc 0 checkpoint -> `INVALID (n/N run NaN)` trong `summary.md`, không tính ô đó, và pipeline kết thúc với `lỗi: có`.
Optuna không tuning được (tỉ lệ trial NaN > 50%, hoặc bộ tốt nhất không hạ forget acc F_cal ít nhất 5 điểm so với O) -> `TUNING_FAILED.md` và dừng, không tự chạy tiếp.
`--time-budget-hours`: hết ngân sách thì hoàn tất bước đang chạy, ghi `RESUME.md`. `/kaggle/working` không được giữ giữa các phiên: lưu output thành Kaggle Dataset và chạy lại với `--reuse`;
run chỉ được dùng lại khi cùng commit (sạch), split, seed, siêu tham số và tập forget; trạng thái Optuna (`optuna_*.db`, `tune_result_*.json`) được copy để chạy tiếp (không kiểm commit).

Bố cục output: `<out>/fs<f>/{A,B}/` (`split_X.npz`, `runs/`, `scores.csv`, `selection.*`, `reference.npz`, `timing_ref.json`, `retain_eval.npy`, `mia_*`, `unlearn/<phương pháp>/<chiến lược>/`),
`<out>/hparams.json`, `optuna_<phương pháp>.db`, `optuna_trials_*.csv`, `tune_curve_*.csv`, `tune_result_*.json`.

**Sửa lỗi NaN (mục 3b):** `isfinite(loss)` mỗi bước (dừng, giữ checkpoint hữu hạn gần nhất); gradient clipping (NegGrad, SCRUB); không dùng AMP fp16 cho các bước tối đa hóa loss (NegGrad, bước max của SCRUB);
SCRUB tính KL bằng `log_softmax` (không log(0)); lịch checkpoint dày: mỗi bước trong 10 bước đầu, mỗi 5 bước tới 100, rồi mỗi 25 bước, tối đa 60, và luôn chứa các mốc {0.25, 0.5, 0.75, 1.0, 1.5} x T\* (làm tròn lên bội của 5). **Không có điều kiện dừng nào theo TA hay retain acc** (kể cả NegGrad); chỉ dừng khi loss NaN.

**Optuna (mục 3c):** chỉ trên A, forget set 0, chiến lược ALL, seed 0. Mục tiêu = min Avg Gap tới R (|ΔUA| trên F_cal, |ΔRA| trên `tune_retain_idx`, |ΔTA| trên `tune_test_idx`, |ΔMIA|) trên các checkpoint có TA giảm <= 5 điểm so với O (tuning có dùng R, như các benchmark; không dùng F_test).
`TPESampler(multivariate=True, n_startup_trials=20)`, storage sqlite; NegGrad 300 trial hoặc 60 phút, SCRUB 200 hoặc 90, SalUn 300 hoặc 90. Chỉ cắt trial khi NaN hoặc TA giảm > 15 điểm; trial NaN trả Avg Gap của O (đánh dấu `nan`). Top-5 trial chạy lại 3 seed, chọn bộ có trung bình thấp nhất, báo độ lệch giữa seed.
**T\* của phương pháp = trung vị `best_step` của bộ được chọn trên 3 seed chạy lại**; ghi vào `hparams.json` (`t_star`). Nếu `hparams.json` đóng băng từ trước khi có T\*, `run_v3.py` suy T\* từ `tune_result_<phương pháp>.json` và ghi lại trước khi chạy chiến lược nào. Tham số liên tục sát biên (trong 5% khoảng log) thì mở biên 10 lần một lần duy nhất (study `<phương pháp>_ext`, nửa ngân sách).

Chỉ số (mỗi dataset x phương pháp x chiến lược x mốc in {0.25, 0.5, 0.75, 1.0, 1.5} T\*, mốc chính 1.0 T\*, trên toàn F_test): UA (= 1 - forget acc), RA, TA, MIA-efficacy, Avg Gap, KL(R||U), Leak_KL, OverForget_KL, JS, activation distance,
UA tách selected/unselected/need/noneed, AUROC membership, T_total/T_retrain. MIA-efficacy: hồi quy logistic trên entropy phân biệt 500 mẫu retain cố định với 500 mẫu test cố định (không giao với test dùng cho TA).

Quyết định cài đặt ở chỗ spec để mở:
- **TA tính trên test trừ 500 mẫu MIA-test (9,500 mẫu)** vì spec yêu cầu hai tập không giao nhau; 500 mẫu MIA-retain lấy khác `retain_eval`.
- **SCRUB:** tổng số bước = 2 x `max_iters` (pha max dài `max_iters` bước, rồi `max_iters` bước chỉ tối thiểu hóa), vì không gian tìm kiếm chỉ có `max_iters`.
- **NaN trong Optuna:** trial trả Avg Gap của O (hoàn thành, gắn `nan`), không prune; chỉ prune khi TA giảm > 15 điểm.
- Seed train của forget set f = seed gốc + 100 x f; `split_seed` = f; `retain_eval`, `mia_*` lấy theo seed f.
- BatchNorm giữ thống kê chạy khi unlearn; SalUn: mặt nạ top `ratio` theo |gradient| của CE trên U tại O, nhãn ngẫu nhiên (khác nhãn thật) cho batch U cộng batch retain, đặt lại trọng số ngoài mặt nạ (kiểm tra `unmasked_params_changed = 0`).
- Chi phí: T_unlearn = thời gian train tích lũy tới mốc 1.0 T\* (loại eval và lưu file; thời gian tới các mốc phụ được ghi thêm). T_select = T_train(R_s một seed) + T_infer(R_s) (+ T_infer(O) với s_hybrid); conf_O = T_infer(O); ALL và RAND = 0; ORACLE không có chi phí hợp lệ.
  Báo cả một seed và ba seed; tiêu chí chi phí dùng một seed. Chi phí hiệu chỉnh θ (cần R và R2) và thời gian Optuna (`timing.csv`, step = optuna) là chi phí của thí nghiệm, không tính vào T_total.
- θ: balanced accuracy cực đại trên F_cal, hoà thì θ lớn nhất. So sánh ở ngân sách bước cố định (mục 5), mốc chính 1.0 T\*. 'Hơn' trong P1, P2 (và P4) nghĩa là KL(R||U) và Avg Gap đều thấp hơn với hiệu số ghép cặp theo seed (bootstrap 2000 lần theo mẫu F_test và theo seed) có CI không chứa 0. So sánh cùng utility (nội suy tại TA drop = 1, 2, 3, 5 điểm, đo trên `tune_test_idx`, và 'tốt nhất trong các checkpoint có TA drop <= δ') chỉ là phân tích phụ.
- Một ô đạt khi tồn tại S in {s_rs, s_hybrid} sao cho cùng một S thỏa P1, P2, P3; "có lợi chi phí" khi thêm chi phí (một seed) <= 0.30.
- Ngưỡng cờ "test acc thấp bất thường" (0.60 cho A, 0.40 cho B) và "R, R2 lệch > 2 điểm" là ngưỡng của code (`V3_FLAG_*`).
- Chưa cài NegGrad+ và biến thể đưa mẫu F không chọn vào retain (phụ). Chiến lược top-m: `--extras`.
