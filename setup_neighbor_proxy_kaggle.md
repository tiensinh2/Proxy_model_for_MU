# Đặc tả cài đặt: model phụ trên láng giềng để tìm mẫu forget có KL cao (Kaggle)

Tài liệu cho người/AI viết code. Làm đúng các giá trị dưới đây. Chỗ nào không chạy được thì **dừng và báo**, không tự đổi thiết kế. Không điền số liệu giả hay số liệu chưa chạy.

## 0. Mục tiêu
Forget set F gồm 250 mẫu CIFAR-10. Kiểm tra xem cặp model nhỏ (train trên láng giềng của F) có tìm được cùng những mẫu có KL cao như cặp model đầy đủ không. Chưa chạy thuật toán unlearning ở bản này.

## 1. Môi trường
- Kaggle, 1 GPU (T4 hoặc P100), PyTorch, không DataParallel.
- Dữ liệu: tìm `data_batch_1` dưới `/kaggle/input` (glob đệ quy); không có thì `torchvision.datasets.CIFAR10(download=True)`.
- Nạp toàn bộ ảnh thành tensor uint8 trên GPU. Augment và normalize theo batch trên GPU, không dùng DataLoader.
- AMP fp16 + GradScaler, channels_last.
- Seed: đặt `random`, `numpy`, `torch`, `torch.cuda`. cuDNN không đảm bảo tái lập từng bit, ghi chú điều này.

## 2. Cấu trúc code
```
config.py     # mọi hằng số ở mục 3–7
data.py       # nạp dữ liệu, tạo split, augment GPU
model.py      # ResNet-18 CIFAR
train.py      # train(ids, labels, seed, batch_size) -> model, log
neighbors.py  # đặc trưng, kNN, N_k, tập ngẫu nhiên
scores.py     # KL, s_main, s_proxy, s_hybrid, s_knn
evaluate.py   # ngưỡng, metric, bootstrap, hình
run.py        # chạy theo stage, bỏ qua việc đã có output
tests.py      # mục 10
```
Nếu gộp thành notebook thì giữ đúng ranh giới này theo cell.

## 3. Dữ liệu và split (tạo một lần, `split_seed = 0`, lưu `split.npz`)
- ID: 0..49999 là ảnh train gốc; 50000..50082 là bản trùng.
- Chọn 250 ID không lặp làm F, chia ngẫu nhiên: `clean` 84, `flip` 83, `dup` 83.
- `flip`: nhãn mới lấy đều từ 9 lớp còn lại. Lưu cả nhãn gốc và nhãn mới.
- `dup`: mỗi mẫu tạo **một** bản augment cố định, lưu thành ảnh uint8: pad 4 reflect + crop ngẫu nhiên, lật ngang xác suất 0.5, brightness và contrast nhân hệ số trong [0.9, 1.1]. Nhãn giữ nguyên. Lưu ánh xạ `dup_id -> original_id`.
- `D_r'` = (50000 ID gốc \ F) ∪ 83 bản trùng = **49833**.
- `D'` = D_r' ∪ F = **50083**.
- `train_label[id]`: nhãn dùng để train (mẫu flip dùng nhãn mới). F chỉ có trong model "O".
- Chia F thành `F_cal` / `F_test` 125/125, phân tầng theo 3 nhóm.
- Test CIFAR-10 (10000) chỉ để đo accuracy.

## 4. Model và train
**ResNet-18 CIFAR:** conv đầu 3×3 stride 1 padding 1, bỏ maxpool, 4 stage [2,2,2,2], global average pool, FC 10 lớp. `forward(x, return_features=False)` trả thêm vector 512 chiều trước FC.

| Tham số | Model chính | Model phụ |
|---|---|---|
| Epoch | 50 | 50 (riêng 2 run `_e200`: 200) |
| Batch | 512 | 128 |
| max_lr (OneCycle) | 0.2 | 0.05 |
| Optimizer | SGD, momentum 0.9, nesterov, wd 5e-4 | như trái |
| OneCycle | pct_start 0.3, step theo batch | như trái |

- Augment khi train: random crop 32 (pad 4), lật ngang. Normalize mean (0.4914, 0.4822, 0.4465), std (0.2470, 0.2435, 0.2616).
- Xáo lại mỗi epoch, `drop_last=True`.
- Không label smoothing, mixup, cutmix, early stopping.
- max_lr là giá trị khởi điểm. Chỉ được chỉnh ở stage 1 theo accuracy, **không** theo kết quả KL; ghi lại giá trị đã dùng.
- Mỗi run lưu: `logits_F.npy` (250×10, float32, eval mode, không augment, thứ tự theo `F_ids` đã sắp), `logits_test.npy`, `log.json` (loss và train acc mỗi epoch, test acc, acc trên F theo `train_label`, thời gian train, n_train, hyperparams, seed). Chỉ lưu trọng số của O, R, R2.

## 5. Danh sách run
**Chính:**
| run_id | Tập train | seed |
|---|---|---|
| O | D' | 0 |
| R | D_r' | 0 |
| R2 | D_r' | 1 |

**Láng giềng:**
- Đặc trưng 512 chiều của **O**, không augment, chuẩn hoá L2.
- Với mỗi z ∈ F: top-k cosine trong D_r', không lọc nhãn, hoà thì lấy ID nhỏ hơn. k ∈ {10, 30, 50}.
- `N_k` = hợp, bỏ trùng. Lưu `neighbors_k{k}.npz` (ma trận 250×k và N_k).
- Ghi: |N_k|, phân bố lớp, tỉ lệ mẫu `dup` có bản trùng của chính nó trong top-k.

**Phụ:** với mỗi k, `mode ∈ {nn, rand}`, `seed ∈ {0,1,2}`:
- `nn`: S = N_k. `rand`: S = |N_k| ID lấy đều không lặp từ D_r', rng theo (k, seed).
- `Rs_{mode}_k{k}_s{seed}` train trên S.
- `Os_{mode}_k{k}_s{seed}` train trên S ∪ F (theo `train_label`).

**Trộn láng giềng với ngẫu nhiên (chỉ k = 10, seed ∈ {0,1,2}):**
- `mix`: S = N_10 ∪ M, với M gồm |N_10| ID lấy đều không lặp từ D_r' \ N_10. Vậy |S| = 2·|N_10|.
- `rand2`: S = 2·|N_10| ID lấy đều không lặp từ D_r' (đối chứng cùng cỡ cho `mix`).
- Train cặp `Rs_{mode}_k10_s{seed}`, `Os_{mode}_k10_s{seed}` như trên, tính cùng các điểm. s_knn không đổi theo mode.
- So `mix` với `rand2` (cùng cỡ), với `nn` k = 10 (thêm dữ liệu có lợi không) và với `nn` k = 30, 50 (đường chất lượng theo chi phí).
- Đây là phân tích **khám phá**; tiêu chí chính vẫn tính trên `nn`.
- Chi phí một cặp theo số mẫu, |N_10| tối đa: khoảng 0.2 lần một retrain (chưa đo).

**Kiểm tra số bước cập nhật (k = 10, mode `nn`, chỉ seed 0):**
- `Rs_nn_k10_s0_e200`, `Os_nn_k10_s0_e200`: cùng tập và recipe với `nn` k = 10, chỉ đổi epoch từ 50 thành **200** (OneCycle trải trên 200 epoch).
- So với cặp 50 epoch **cùng seed 0** (không so với trung bình 3 seed): test acc của Rs, Spearman và precision@50 với s_main, cho s_proxy, s_hybrid, s_rs.
- Phân tích **khám phá**, một seed nên chỉ là tín hiệu. Tiêu chí chính vẫn tính trên 50 epoch.
- Chi phí theo số mẫu × epoch, |N_10| tối đa: một cặp khoảng 0.4 lần một retrain (chưa đo), vượt trần 30%; chỉ Rs khoảng 0.2.

Tổng 3 + 36 + 12 + 2 = 53 run.

## 6. Điểm số (float64)
```python
def kl_full(logits_p, logits_q):   # KL(p || q), mỗi mẫu
    lp = log_softmax(logits_p, axis=1)
    lq = log_softmax(logits_q, axis=1)
    return np.clip((np.exp(lp) * (lp - lq)).sum(1), 0, None)
```
Không nhiệt độ (T = 1), không epsilon.

| Tên | Công thức |
|---|---|
| s_main | (KL(R‖O) + KL(R2‖O)) / 2 |
| s_proxy(mode,k) | trung bình theo seed của KL(Rs‖Os) |
| s_hybrid(mode,k) | trung bình theo seed của KL(Rs‖O) |
| s_knn(k) | 1 − tỉ lệ trong top-k láng giềng có train_label bằng train_label của z |
| s_rs(mode,k) | trung bình theo seed của 1 − p_Rs(y_train); chỉ dùng model retrain phụ |
| s_conf_O | 1 − p_O(y_train); baseline kiểu confidence, không cần train thêm |

Lưu cả giá trị từng seed vào `scores.csv`: id, group, split, y_orig, y_train, mọi điểm.

## 7. Ngưỡng KL (thử nhiều)
Mẫu "KL cao" theo bản chính là **dương**.

**7a. Ngưỡng tuyệt đối:** τ ∈ {0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8} (nats).
- Chạy **đủ lưới** τ_main × τ_proxy (9×9), vì thang KL của model phụ có thể khác model chính.

**7b. Ngưỡng phân vị:** top q% với q ∈ {5, 10, 20, 30, 40, 50}.
- Áp q riêng cho từng bên (top q% của s_main so với top q% của điểm phụ).
- Số mẫu = round(q·n/100), hoà thì theo ID.

**7c. Chọn τ_proxy:** với mỗi τ_main (và mỗi q), chọn τ_proxy cho F1 cao nhất **trên F_cal**, giữ nguyên rồi báo cáo trên **F_test**. Ứng viên τ_proxy: mọi giá trị điểm phụ trên F_cal. Không chọn gì trên F_test.

**Với mỗi cặp ngưỡng, ghi:** n_pos_main, n_pos_pred, TP, FP, FN, TN, precision, recall, F1, balanced accuracy, tỉ lệ dương (mốc ngẫu nhiên), số lượng theo nhóm clean/flip/dup. Nếu n_pos_main < 5 hoặc > n − 5 thì vẫn ghi số đếm nhưng để metric = NaN và đánh dấu.

s_knn, s_rs và s_conf_O không cùng thang KL: chỉ dùng 7b và 7c. Với cả ba, điểm cao nghĩa là dự đoán KL cao. p(y) = softmax(logits)[y], T = 1.

Vì p_O(y) có thể bão hoà gần 1, tính 1 − p bằng tổng xác suất các lớp khác (float64) để giữ thứ hạng.

**Trần nhiễu:** lặp lại toàn bộ 7a, 7b, 7c với KL(R‖O) làm "chính" và KL(R2‖O) làm "dự đoán". Lưu ý s_main là trung bình hai cái nên trần này thiên thấp so với mốc s_main.

## 8. Metric không phụ thuộc ngưỡng
- Spearman(điểm phụ, s_main): toàn F và từng nhóm.
- Với mỗi τ_main và q: AUROC, AUPRC của điểm phụ.
- Precision@25, @50.
- AUROC flip (dương) so với dup, cho mọi điểm.
- Bootstrap 2000 lần theo mẫu, CI 95%. So sánh nn với rand, s_knn, s_conf_O và s_rs bằng **bootstrap ghép cặp** trên hiệu số.

## 9. Đầu ra
- `results_thresholds.csv`: score_name, mode, k, scheme (abs/quantile/calibrated), tau_main, tau_proxy, eval_split, các cột ở mục 7.
- `results_ranking.csv`: metric mục 8 kèm CI.
- `runs_summary.csv`: run_id, n_train, test_acc, acc_F, train_seconds.
- Hình: (1) histogram s_main theo nhóm; (2) scatter s_main với s_proxy và s_hybrid theo k, màu theo nhóm; (3) heatmap F1 trên lưới τ_main × τ_proxy; (4) precision/recall theo q cho nn, rand, s_rs, s_knn, s_conf_O, trần nhiễu; (5) AUROC và precision@50 theo chi phí, cho mọi mode và k.
- `summary.md`: chỉ số liệu đã chạy; ghi rõ run nào lỗi hoặc thiếu.

**Chi phí:** (thời gian Rs + Os) / thời gian R cho s_proxy; thời gian Rs / thời gian R cho s_hybrid và s_rs.

**Tiêu chí chính (chốt trước):** q = 20 (top 50), toàn F, điểm chính là **s_proxy** (cặp Rs, Os); precision của s_proxy với mode nn ≥ 70% trần nhiễu; hơn rand cùng k, s_knn và s_conf_O với CI của hiệu số không chứa 0; chi phí ≤ 30%. Mọi ngưỡng và k khác là **khám phá**, không được chọn cái đẹp nhất làm kết luận chính.

**Câu hỏi phụ (chốt trước):**
- s_proxy có hơn s_rs cùng mode, k không? Nếu không (CI của hiệu số chứa 0 hoặc âm) thì chưa có bằng chứng là cần train Os.
- Trong riêng nhóm `flip` và `clean`, thứ hạng theo s_conf_O khác s_main đến đâu (Spearman, precision top 20%)?

## 10. Kiểm tra bắt buộc trước khi chạy dài
- |F| = 250 (84/83/83), |D_r'| = 49833, |D'| = 50083, F ∩ D_r' = ∅ theo ID.
- Mọi mẫu flip có y_train ≠ y_orig.
- N_k ⊂ D_r', |N_k| ≤ 250·k.
- kl_full(a, a) = 0 và kl_full(a, b) ≥ 0.
- Đánh giá điểm phụ = s_main phải cho Spearman = 1 và F1 = 1 ở cùng ngưỡng.
- Chạy thử toàn pipeline với 1 epoch (`SMOKE=True`), output để thư mục riêng.

## 11. Stage và Kaggle
| Stage | Việc | Cổng kiểm tra |
|---|---|---|
| 0 | tests + smoke | tất cả pass |
| 1 | O, R, R2 | test acc khoảng 92–94%; acc của O trên F gần 100% kể cả flip; s_main của flip cao hơn dup |
| 2 | láng giềng; k=10, seed 0, cả 50 và 200 epoch | xem test acc của Rs; gần 10% thì báo lại |
| 3 | k=30, 50, seed 0; `mix` và `rand2` ở k=10, seed 0 | |
| 4 | seed 1, 2 | |
| 5 | đánh giá (CPU đủ) | |

- Không đạt cổng thì dừng và báo.
- Mỗi run ghi vào `/kaggle/working/runs/{run_id}/`, tạo file `DONE` sau cùng. `run.py` bỏ qua run đã có `DONE`.
- Khi mở phiên mới: gắn output phiên trước làm input, copy `split.npz`, `neighbors_*` và `runs/` vào working trước khi chạy. Không tạo lại split.
- Đo thời gian run đầu tiên, in ước lượng tổng, so với quota GPU hiện tại.

## 12. Giới hạn cần ghi trong báo cáo
- O đã thấy F và được dùng để chọn láng giềng.
- Recipe model phụ (batch, lr, số bước) khác model chính.
- Một forget set, một dataset, một kiến trúc; F_test chỉ 125 mẫu nên khoảng tin cậy rộng, nhất là ở ngưỡng cao.

## 13. Repo và chạy trên Kaggle
Code push lên **https://github.com/tiensinh2/Proxy_model_for_MU** (nhánh mặc định `main`, repo public). Notebook Kaggle chỉ clone repo và gọi script, **không chứa logic thí nghiệm**.

**Cấu trúc repo** (thay cho vị trí file ở mục 2, giữ nguyên ranh giới module):
```
README.md              # cách chạy từng stage
requirements.txt       # chỉ gói Kaggle chưa có; không cài lại torch
.gitignore             # runs/, data/, *.pt, *.npy, *.npz, __pycache__/, .ipynb_checkpoints/
docs/SETUP.md          # tài liệu này
src/                   # config, data, model, train, neighbors, scores, evaluate
run.py
tests.py
notebooks/kaggle_run.ipynb
LICENSE                # đã có, giữ nguyên
```

**CLI:** `python run.py --stage {0..5} --out /kaggle/working [--resume-from <thư mục output cũ>]`. Stage 0 chạy tests và smoke. `--resume-from` copy `split.npz`, `neighbors_*`, `runs/` như mục 11.

**Notebook** (bật GPU và Internet trong Settings):
```python
REPO = "https://github.com/tiensinh2/Proxy_model_for_MU.git"
REF  = "main"   # trước khi chạy chính thức: đổi thành commit hash
STAGE = 0
RESUME = ""     # đường dẫn output phiên trước, nếu có

!rm -rf /kaggle/working/code
!git clone {REPO} /kaggle/working/code
!git -C /kaggle/working/code checkout {REF}
!git -C /kaggle/working/code rev-parse HEAD
extra = f"--resume-from {RESUME}" if RESUME else ""
!cd /kaggle/working/code && python run.py --stage {STAGE} --out /kaggle/working {extra}
```
(`rm -rf` chỉ xoá thư mục code vừa clone, kết quả nằm ngoài thư mục này.)

**Quy tắc**
- Mỗi `log.json` ghi commit hash. Mọi run dùng để so sánh phải cùng một commit; nếu sửa code ảnh hưởng đến train hoặc dữ liệu thì chạy lại các run liên quan.
- Không commit token, dữ liệu, trọng số hay logits. Notebook không push ngược lên repo.
- Chỉ commit kết quả nhỏ (`results_*.csv`, `runs_summary.csv`, `summary.md`, hình) vào `results/` khi đã chạy thật, kèm commit hash của code.
- Trước khi push: chạy phần test không cần GPU.
