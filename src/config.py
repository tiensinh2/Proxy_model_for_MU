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
