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
