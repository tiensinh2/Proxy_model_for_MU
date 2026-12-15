"""Mọi hằng số của thí nghiệm (mục 3-7 của docs/SETUP.md)."""
import os

# --------------------------------------------------------------------------
# Chế độ DEV: CHỈ để kiểm tra pipeline trên máy không có GPU / không có CIFAR.
# Dùng ảnh giả và mạng hẹp. Kết quả DEV không có giá trị khoa học.
# Trên Kaggle KHÔNG đặt MU_DEV.
# --------------------------------------------------------------------------
DEV = os.environ.get("MU_DEV", "0") == "1"
MODEL_WIDTH = int(os.environ.get("MU_DEV_WIDTH", "8")) if DEV else 64

# ------------------------------- mục 3: dữ liệu ----------------------------
SPLIT_SEED = 0
N_ORIG = 50000
N_F = 250
N_CLEAN, N_FLIP, N_DUP = 84, 83, 83
GROUPS = ("clean", "flip", "dup")          # mã nhóm 0, 1, 2
F_CAL_PER_GROUP = (42, 42, 41)             # tổng 125; phần còn lại (42, 41, 42) vào F_test
SPLIT_NAMES = ("cal", "test")              # mã 0, 1

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

# ------------------------------- mục 4: train ------------------------------
MAIN = dict(epochs=50, batch_size=512, max_lr=0.2)
PROXY = dict(epochs=50, batch_size=128, max_lr=0.05)
EPOCHS_LONG = 200                           # hai run _e200
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
PCT_START = 0.3
SMOKE_EPOCHS = 1

# ------------------------------- mục 5: run --------------------------------
KS = (10, 30, 50)
SEEDS = (0, 1, 2)
MODES = ("nn", "rand")
MIX_K = 10
MIX_MODES = ("mix", "rand2")
MAIN_RUNS = {                               # run_id: (tập train, seed)
    "O": ("D'", 0),
    "R": ("D_r'", 0),
    "R2": ("D_r'", 1),
}

# ------------------------------- mục 7-8: đánh giá -------------------------
TAUS_ABS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
QS = (5, 10, 20, 30, 40, 50)
PRIMARY_Q = 20
P_AT_K = (25, 50)
MIN_POS = 5                                 # n_pos_main < 5 hoặc > n-5 -> metric NaN
N_BOOT = 2000
N_BOOT_SMOKE = 100
BOOT_SEED = 12345
CI = (2.5, 97.5)

# ------------------------------- mục 9: tiêu chí chính ---------------------
PRIMARY_RATIO_TO_CEILING = 0.70
PRIMARY_MAX_COST = 0.30

# ------------------------------- mục 11: cổng kiểm tra ---------------------
# "khoảng 92-94%" và "gần 100%" là diễn giải; chỉnh ở đây nếu cần, ghi lại vào báo cáo.
GATE1_MIN_TEST_ACC = 0.92     # chỉ chặn dưới, cho O, R, R2 (R, R2 vượt 94% là bình thường)
GATE1_ACC_F_O_GROUP = 0.95    # O phải nhớ gần hết nhóm clean và dup (theo train_label)
# Không có cổng cho acc của O trên F hay trên nhóm flip: O là model cho trước, nó nhớ gì thì là cái đó.
# acc theo nhóm chỉ được ghi lại. Nhóm flip được tách thành flip_memorized / flip_not_memorized.
GATE2_MIN_RS_ACC = 0.15       # test acc của Rs gần 10% (đoán bừa) thì báo lại

# ------------------------------- mục 11: Kaggle ----------------------------
DEFAULT_GPU_QUOTA_HOURS = 30.0   # quota GPU/tuần thường gặp trên Kaggle; chỉnh bằng --gpu-quota-hours
SESSION_LIMIT_HOURS = 12.0


# ============================================================================
# v2 (docs/SETUP_v2.md): CIFAR-100 và CIFAR-100N, chỉ model phụ R_s
# ============================================================================
V2_NUM_CLASSES = 100
V2_N_F = 500
V2_B_NOISY, V2_B_CLEAN = 250, 250
V2_N_CAL = 250
V2_FRACS = (0.10, 0.20, 0.40)          # tỉ lệ f của |D \ F| cho model phụ
V2_NN_FRAC = 0.20                       # `nn` chỉ chạy ở f = 0.20
V2_SEEDS = (0, 1, 2)
V2_MEAN = (0.5071, 0.4865, 0.4409)      # thống kê CIFAR-100 (v1 dùng thống kê CIFAR-10)
V2_STD = (0.2673, 0.2564, 0.2762)
V2_KNN_K = 20                           # s_knn: 20 láng giềng gần nhất trong D \ F
V2_P_AT_K = (50, 100)                   # |F| = 500; P@100 = top 20%
V2_REC_THRS = (0.5, 0.1, 0.3)           # rec nếu p_R(y) >= ngưỡng; mặc định 0.5
V2_DEP_TAUS = (0.5, 0.1, 1.0)           # dep nếu s_main >= tau; mặc định 0.5
V2_Q_GROUP = 20                         # bản phân vị: 20% thấp nhất p_R, 20% cao nhất s_main
V2_MIN_GROUP_N = 20                     # Spearman trong nhóm nhỏ hơn mức này thì để NaN
V2_PRIMARY_FRACS = (0.10, 0.20)         # cấu hình chính: rand với f này
V2_CEIL_SPEARMAN_MIN = 0.5              # trần nhiễu thấp hơn thì dừng và báo
V2_RS_WEAK_RATIO = 0.5                  # cờ "R_s yếu": test acc R_s < 0.5 x test acc R (ngưỡng của code)
V2_NOISE_RATE = (0.40, 0.05)            # tỉ lệ nhiễu CIFAR-100N kỳ vọng và dung sai; lệch hơn thì dừng
CIFAR100N_URL = ("https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/"
                 "CIFAR-100_human.pt")

# ============================================================================
# v3 (docs/SETUP_v3.md): unlearn chỉ trên các mẫu được phân loại "cần quên"
# ============================================================================
V3_METHODS = ("neggrad", "scrub", "salun")
V3_NEED_TAU = 0.5                       # nhãn đáp án "cần quên": s_main >= 0.5
V3_RS_VARIANT = "rand_f0.2"             # R_s của v2 dùng để chọn: rand, f = 0.2
V3_SEEDS = (0, 1, 2)
# v3.1 mục 2: chọn top q% của F theo điểm (không còn ngưỡng θ hiệu chuẩn bằng R). n = ceil(q * |F|).
V3_Q_LIST = (0.2, 0.4, 0.6)             # quét q
V3_Q_MAIN = 0.4                         # q chính (tiêu chí P1-P3 ở q này), chốt trước khi chạy
V3_Q_B_EXTRA = (0.8,)                   # thêm cho B nếu còn giờ (cờ --q-extra)
V3_Q_SCRUB_B = (0.4,)                   # SCRUB trên B chỉ chạy q chính (mục 7)
V3_RETAIN_EVAL_N = 1000 if DEV else 10000   # DEV: nhỏ để kiểm tra nhanh
V3_MAX_CKPT = 60                        # tối đa 60 checkpoint (chưa kể điểm xuất phát U = O); lịch: schedule_v3.ckpt_schedule()
# Mục 5 (ngân sách bước cố định): mọi chiến lược trong cùng (dataset, phương pháp) chạy đúng cùng số bước T_max = 1.5 T*,
# không có điều kiện dừng nào theo TA hay retain (chỉ dừng khi loss NaN). T* = best_step của bộ hparams đã đóng băng.
V3_MILESTONES = (0.25, 0.5, 0.75, 1.0, 1.5)   # mốc đánh giá, nhân với T*; làm tròn lên bội của V3_STEP_ROUND
V3_MAIN_MILESTONE = 1.0                 # mốc 1.0 T*: so sánh phụ (cùng số bước) và tiêu chí chi phí P3 (mục 7b)
V3_TMAX_FACTOR = max(V3_MILESTONES)     # T_max = 1.5 T*
V3_STEP_ROUND = 5
V3_INTERP_DELTAS = (1.0, 2.0, 3.0, 5.0)  # nội suy tại TA drop = delta (đo trên tune_test_idx)
V3_DELTA_MAIN = 3.0                     # so sánh CHÍNH ở delta = 3 điểm (chốt trước); 1, 2, 5 là phụ và dùng cho độ vững
V3_ROBUST_DELTAS = (2.0, 5.0)
V3_ROBUST_QS = (0.2, 0.6)
V3_P3_MIN = 0.5
V3_CELLS_REQUIRED = 5                   # đạt P1, P2, P3 ở ít nhất 5 trong 6 ô (ở delta chính, q chính)
V3_MIA_MIN_N = 5
V3_MIA_N = 500                          # mẫu test cố định và mẫu retain cố định để huấn luyện bộ phân loại MIA
V3_COST_MAX = 0.30                      # trần chi phí: T_total / T_retrain
V3_FLAG_MIN_TEST_ACC = dict(A=0.60, B=0.40)   # cờ "test acc thấp bất thường" (ngưỡng của code, chỉ gắn cờ, không dừng)
V3_FLAG_ACC_DIFF = 2.0                  # cờ: test acc của R và R2 lệch nhau quá ngần này (điểm phần trăm)
V3_TIME_MARGIN = 1.15                   # --time-budget-hours: dừng trước khi bắt đầu run nếu ước tính vượt ngân sách
# Siêu tham số thật do Optuna chọn (mục 3c, tune_v3.py) và ghi vào hparams.json. V3_HPARAMS CHỈ là giá trị khởi điểm
# an toàn dùng cho preflight (1 bước) và test, KHÔNG dùng cho kết quả.
V3_HPARAMS = dict(
    neggrad=dict(bn_mode="eval", lr=1e-5, momentum=0.0, weight_decay=0.0, clip_norm=1.0, forget_bs=64, max_steps=100),
    scrub=dict(bn_mode="eval", lr=1e-4, momentum=0.9, weight_decay=5e-4, T=4.0, alpha=0.5, gamma=0.99, clip_norm=1.0,
               max_iters=100, forget_bs=64, retain_bs=128),
    salun=dict(bn_mode="eval", lr=1e-3, momentum=0.9, weight_decay=5e-4, ratio=0.5, clip_norm=1.0, forget_bs=64,
               retain_bs=128, max_steps=100),
)

# ---- Optuna (mục 3c, v3.1): không dùng R. J = (J1 + J2) / 2 trên F_cal, tune_retain_idx, tune_test_idx.
V3_TUNE_RETAIN_N = 5000                 # tune_retain_idx.npy: không giao retain_eval.npy
V3_TUNE_TEST_N = 2000                   # tune_test_idx.npy: 2,000 mẫu của test CIFAR-100, bị loại khỏi TA báo cáo
V3_TUNE_TA_DROP_HARD_LIMIT = 3.0        # ràng buộc cứng: TA giảm <= 3 điểm trên tune_test_idx
V3_TUNE_RA_DROP_HARD_LIMIT = 1.0        # ràng buộc cứng: RA giảm <= 1 điểm trên tune_retain_idx
V3_TUNE_PRUNE_DROP = 15.0               # pruner chỉ cắt khi NaN hoặc TA giảm > 15 điểm
V3_TUNE_TOP_K = 5                       # top-5 trial chạy lại 3 seed
V3_TUNE_SEEDS = (0, 1, 2)
V3_TUNE_MIN_GAIN_RATIO = 0.20           # bộ tốt nhất phải có J thấp hơn J của O ít nhất 20%
V3_TUNE_NAN_MAX_FRAC = 0.5              # tỉ lệ trial NaN > 50% thì báo "không tuning được"
V3_TUNE_STARTUP = 20                    # TPESampler n_startup_trials
V3_TUNE_BOUNDARY = 0.05                 # tham số liên tục nằm trong 5% khoảng log gần biên thì coi là "sát biên"
V3_TUNE_MIN_SPEARMAN = 0.3              # kiểm chứng: Spearman(J, KL(R||U)) < 0.3 thì gắn cờ
V3_OPTUNA = dict(neggrad=dict(n=200, minutes=60), scrub=dict(n=150, minutes=360), salun=dict(n=200, minutes=60))
# Khởi động nóng (mục 3c): cấu hình tốt của lần tuning theo R, enqueue vào đầu study (J được tính lại), cộng cấu hình mặc định REGUN.
V3_WARM_START = dict(
    neggrad=[dict(bn_mode="eval", lr=4.7e-4, momentum=0.9, clip_norm=0.47, forget_bs=32, max_steps=300),
             dict(bn_mode="train", lr=3.3e-4, momentum=0.9, clip_norm=4.08, forget_bs=32, max_steps=300)],
    salun=[dict(bn_mode="train", lr=3.8e-4, ratio=0.5, clip_norm=7.1, max_steps=100)],
    scrub=[dict(bn_mode="train", lr=3.4e-5, alpha=0.1, gamma=0.99, T=2.0, clip_norm=7.4, max_iters=300)],
)
V3_BUDGET_MIN_REMAINING_MIN = 30        # còn dưới 30 phút ngân sách thì không bắt đầu bước mới
V3_FORGET_SETS = (0, 1, 2)              # split_seed của forget set; lịch ở mục 8
V3_SEED_OFFSET = 100                    # seed train của forget set f = seed gốc + 100 * f

V3_HP_DEFAULTS = V3_HPARAMS             # tên cũ, giữ để tương thích
