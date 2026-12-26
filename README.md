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

## v3.1: unlearn chỉ trên top q% mẫu được chấm "cần quên" (docs/SETUP_v3.md)

Một câu hỏi: nếu chỉ unlearn trên top q% forget set theo điểm của R_s, model có gần retrain hơn **ở cùng TA drop** so với unlearn cả F, so với chọn ngẫu nhiên cùng cỡ và so với chọn theo confidence của O? NegGrad, SCRUB, SalUn; A (CIFAR-100, F ngẫu nhiên) và B (CIFAR-100N).
**v3.1 không dùng R hay R2 ở khâu chọn mẫu hay tuning** (R, R2 chỉ để đánh giá).

### Chạy theo stage (mỗi stage một notebook, xem `notebooks/`)

| Notebook | Lệnh | Việc |
|---|---|---|
| nb0_prep | `python run.py --exp v3 --stage prep --datasets A,B --out /kaggle/working/v3_prep` | split, train O, R, R2, R_s (3 seed), điểm, chọn top q%, `prep_manifest.json` (hash) |
| nb1_neggrad, nb2_salun, nb3_scrub | `python run.py --exp v3 --stage method --method <m> --prep-dir /kaggle/input/v3-prep --datasets A,B --out /kaggle/working/v3_<m>` | kiểm tra hash, `bench_<m>.json`, Optuna (không R) hoặc `--hparams-file`, mọi run của phương pháp |
| nb4_report | `python run.py --exp v3 --stage report --inputs <prep>,<neggrad>,<salun>,<scrub> --out /kaggle/working/v3_report` | gộp, nội suy, CI, tiêu chí, `report.md`, `summary.md` |

`--stage all` chạy cả chuỗi trong một lệnh (DEV, hoặc máy có nhiều giờ). Thứ tự: nb0 trước; nb1 đến nb3 độc lập nhau (mỗi phiên một phương pháp); nb4 cuối.
Lưu output mỗi notebook thành Kaggle Dataset; `--resume-dir` (= `--reuse`) nạp phiên trước; `--time-budget-hours` (mặc định 11, nên đặt thấp hơn giới hạn phiên của bạn) dừng sạch và ghi `RESUME.md`.
Các cờ khác: `--forget-set k` (hoặc `--forget-sets 0,1,2`), `--hparams-file` (hparams và T* đã chốt, dùng lại cho forget set 1, 2), `--same-epoch` (biến thể phụ), `--q-extra` (q = 80% cho B).

### Chọn mẫu và chiến lược
n = ceil(q |F|); mọi chiến lược chọn mẫu chọn đúng n mẫu của cả F. q in {20, 40, 60}%, q chính 40% (q = 80% thêm cho B với `--q-extra`). Mỗi ô: ALL (3 seed) + với mỗi q: `s_rs`, `s_hybrid`, `conf_O`, `RAND` (3 seed mỗi cái). Seed unlearn i ghép với seed R_s i. **ORACLE đã bỏ.**
Số run: NegGrad và SalUn 39 run mỗi ô (156 run cho A và B), SCRUB 39 (A) + 15 (B chỉ q = 40%) = 54; tổng 210 run cho một forget set.
Chất lượng chọn (precision, recall, AUROC, AUPRC trên F_test so với nhãn s_main >= 0.5) chỉ để phân tích, ghi trong `report_fs*.md`.

### Ngân sách bước cố định và hai cách so sánh
Mọi chiến lược trong cùng (dataset, phương pháp) dùng cùng hparams, batch size, seed và chạy đúng T_max = 1.5 T\* bước, không dừng theo TA hay retain (chỉ dừng khi loss NaN). Lịch checkpoint dày (tối đa 60) luôn chứa các mốc {0.25, 0.5, 0.75, 1.0, 1.5} x T\* (làm tròn lên bội của 5).
- **So sánh CHÍNH:** cùng TA drop = 3 điểm (nội suy tuyến tính giữa hai checkpoint kề nhau trên đường cong TA drop, đo trên `tune_test_idx`; chưa tới thì `not_reached`, không ngoại suy), q = 40%. Nội suy cả mảng theo mẫu nên bootstrap vẫn đúng.
- **Phụ:** TA drop 1, 2, 5; và cùng số bước ở các mốc theo T\*.

### Tiêu chí (mục 6)
Chỉ số chính **KL(R || U)** trên F_test; 'hơn' = hiệu số ghép cặp theo seed (bootstrap 2000 lần theo mẫu và theo seed) có cận trên CI < 0. P1: hơn ALL. P2: hơn RAND cùng q. P3: T_total / T_retrain <= 0.30 ở mốc 1.0 T\* (mục 7b; `t_retrain_ref` đo trong chính phiên chạy phương pháp). P4 (báo cáo): hơn conf_O. Ô đạt khi P1 đến P3 đúng; đạt tổng thể khi >= 5 trên 6 ô.
Các chỉ số khác (Leak_KL, OverForget_KL, JS, activation distance, |ΔUA|, |ΔMIA|, |ΔRA|, |ΔTA|) báo thành **bảng dấu** (tốt hơn / ngang / tệ hơn ALL theo CI ghép cặp); Avg Gap chỉ là cột phụ. Độ vững của P1 báo ở TA drop 2 và 5, q = 20% và 60%, mốc 1.0 T\*, theo từng forget set.

### Optuna không dùng R (mục 3c)
Chỉ trên A, forget set 0, ALL, seed 0, mỗi phương pháp trong notebook của nó. J = (J1 + J2) / 2: J1 = |acc(F_cal; y_train) - acc(tune_test)|, J2 = |AUROC(-loss: F_cal so với tune_test) - 0.5|. Ràng buộc cứng: TA giảm <= 3 điểm (tune_test) và RA giảm <= 1 điểm (tune_retain). Giá trị trial = min J qua các checkpoint hợp lệ. Pruner chỉ cắt khi NaN hoặc TA giảm > 15 điểm; trial NaN trả J của O.
`TPESampler(multivariate=True, n_startup_trials=20)`; NegGrad 200 trial hoặc 60 phút, SCRUB 150 hoặc 90, SalUn 200 hoặc 60; khởi động nóng bằng cấu hình mặc định REGUN và các cấu hình tốt của lần tuning theo R (`V3_WARM_START` trong `src/config.py`; **riêng `max_steps` và `max_iters` của các cấu hình này do code đặt, spec không nêu**). Top-5 chạy lại 3 seed, chọn bộ có J trung bình thấp nhất; **T\* = trung vị `best_step` trên 3 seed**; ghi `hparams_<phương pháp>.json`.
**Kiểm chứng bắt buộc** (ghi vào `diag.md` và `summary.md`): Spearman(J, KL(R || U)) qua mọi trial; KL, Avg Gap, UA, MIA của bộ chọn so với O. Gắn cờ (và dừng, `TUNING_FAILED_<m>.md`) nếu Spearman < 0.3 hoặc bộ chọn có KL tệ hơn O. Không đổi mục tiêu sau khi thấy số.
Nếu có `hparams_<phương pháp>.json` hoặc `hparams_v3_frozen.json` cạnh `run_v3.py` (hoặc `--hparams-file`), nạp nó thay vì chạy Optuna (cần `hp` và `T_star`). SCRUB: nếu 2 x `max_iters` < 1.5 T\* thì `max_iters` được nâng để chạm được 1.5 T\*.

### Chi phí (mục 7b)
Mỗi notebook phương pháp đo `bench_<m>.json` ở đầu phiên: 1 epoch train trên D trừ F và 1 epoch train R_s, nhân 50 -> `t_retrain_ref`, `t_rs_ref` trên GPU của phiên đó. T_unlearn = thời gian train cộng dồn tới mốc 1.0 T\* (nội suy theo TA drop cho các điểm so sánh khác); T_select = train R_s (1 seed) + suy luận. Báo T_total / T_retrain cho 1 seed và 3 seed, và gấp bao nhiêu lần ALL.

### Đầu ra
`summary.md` (bảng cấu hình, cờ, Optuna, kết luận theo ô, độ vững, bảng dấu), `report.md`, `report_fs<f>.md`, `report_table_fs<f>.csv` (mọi họ chiến lược x mọi điểm so sánh, kèm cột cấu hình), `report_robust_fs<f>.csv`, `criteria_v3.csv`, `runs.csv`, `timing.csv`, `figures_fs<f>/curves_<phương pháp>_<dataset>.png` (6 chỉ số theo số bước và theo TA drop, vùng min-max giữa seed).

### Kiểm tra
`MU_DEV=1 python tests_v3.py` (phần không cần GPU chạy được trên CPU). DEV dùng ảnh giả và mạng hẹp, chỉ kiểm tra pipeline.

## v4.1: dừng R_s theo H, ngưỡng/k, điều khiển mức quên λ

Đặc tả gốc: [docs/SETUP_v4.md](docs/SETUP_v4.md). Hướng dẫn cài đặt và các quyết định ở chỗ đặc tả để mở: [docs/RUN_v4.md](docs/RUN_v4.md). v1, v2, v3.1 vẫn giữ nguyên.

Chạy theo thứ tự 9 notebook trong `notebooks/kaggle_v4_*`. Mỗi notebook lưu output tích lũy riêng, gắn output của notebook trước vào notebook sau. **Không dùng output v3.1.** Với v4, V được tách trước khi train O; R/R2 chỉ dùng cho đánh giá, trừ việc phát triển phương pháp E1/E2 dựa trên nhãn need của F_cal. Test chỉ báo cáo. Nếu E3 không qua cổng thì dừng trước E4.

```bash
python tests_v4.py
python run.py --exp v4 --stage prep --out /kaggle/working/v4_prep
python run.py --exp v4 --stage rs_stop --inputs /kaggle/input/v4-prep --out /kaggle/working/v4_rs_stop
# tiếp theo rs_size, tune, neggrad, salun, scrub, report, large
```

Chưa có kết quả thực nghiệm v4.1. Không commit dataset, checkpoint, logits hay số chưa chạy.
