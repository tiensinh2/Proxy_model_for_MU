"""v2: CIFAR-100 và CIFAR-100N, split cho thí nghiệm A và B (mục 1 của docs/SETUP_v2.md)."""
import glob
import os
import pickle
import sys
import urllib.request

import numpy as np

from . import config as C
from .data import load_split, save_split  # noqa: F401  (dùng lại cho split_{A,B}.npz)


def _stop(msg):
    print("\nDỪNG VÀ BÁO: " + msg, flush=True)
    raise SystemExit(4)


# ============================================================================
# CIFAR-100
# ============================================================================
def find_cifar100_dir():
    for pat in ("/kaggle/input/**/train", "./data/**/train"):
        for hit in sorted(glob.glob(pat, recursive=True)):
            d = os.path.dirname(hit)
            if os.path.isfile(hit) and os.path.isfile(os.path.join(d, "test")) \
                    and os.path.isfile(os.path.join(d, "meta")):
                return d
    return None


def _load_pickle100(d):
    def one(name):
        with open(os.path.join(d, name), "rb") as fh:
            b = pickle.load(fh, encoding="latin1")
        x = b["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        return np.ascontiguousarray(x), np.asarray(b["fine_labels"], dtype=np.int64)
    xtr, ytr = one("train")
    xte, yte = one("test")
    return xtr, ytr, xte, yte


def fake_cifar100(n_train=50000, n_test=10000, seed=321):
    """Ảnh giả 100 lớp. CHỈ cho chế độ DEV (kiểm tra pipeline)."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(30, 225, size=(100, 1, 1, 3)).astype(np.float32)
    pat = rng.normal(0, 30, size=(100, 8, 8, 3)).astype(np.float32).repeat(4, 1).repeat(4, 2)
    protos = base + pat

    def make(n):
        y = rng.integers(0, 100, n).astype(np.int64)
        x = np.empty((n, 32, 32, 3), np.uint8)
        for s in range(0, n, 5000):
            e = min(n, s + 5000)
            v = protos[y[s:e]] + rng.normal(0, 35, (e - s, 32, 32, 3)).astype(np.float32)
            x[s:e] = np.clip(v, 0, 255).astype(np.uint8)
        return x, y
    xtr, ytr = make(n_train)
    xte, yte = make(n_test)
    return xtr, ytr, xte, yte


def load_cifar100():
    if C.DEV:
        print("[DEV] dùng ảnh GIẢ 100 lớp, kết quả không có giá trị khoa học")
        return fake_cifar100()
    d = find_cifar100_dir()
    if d is None:
        from torchvision.datasets import CIFAR100
        CIFAR100(root="data", train=True, download=True)
        CIFAR100(root="data", train=False, download=True)
        d = find_cifar100_dir()
        if d is None:
            _stop("không tìm thấy CIFAR-100 (thư mục có train, test, meta) sau khi tải")
    print(f"CIFAR-100 từ: {d}")
    return _load_pickle100(d)


# ============================================================================
# CIFAR-100N
# ============================================================================
def fetch_cifar100n(y_clean):
    """Trả về noisy_label (50000,). Dừng và báo nếu không tải được hoặc không khớp kỳ vọng.
    Không bao giờ thay bằng nhiễu tự sinh (trừ chế độ DEV, để kiểm tra pipeline)."""
    if C.DEV:
        rng = np.random.default_rng(99)
        noisy = y_clean.copy()
        flip = rng.random(len(y_clean)) < 0.40
        noisy[flip] = (y_clean[flip] + rng.integers(1, 100, flip.sum())) % 100
        print("[DEV] nhãn nhiễu GIẢ (chỉ để kiểm tra pipeline)")
        return noisy
    import torch
    hits = sorted(glob.glob("/kaggle/input/**/CIFAR-100_human.pt", recursive=True))
    path = hits[0] if hits else os.path.join("data", "CIFAR-100_human.pt")
    if not os.path.exists(path):
        os.makedirs("data", exist_ok=True)
        try:
            print(f"tải {C.CIFAR100N_URL}")
            urllib.request.urlretrieve(C.CIFAR100N_URL, path)
        except Exception as e:  # noqa: BLE001
            _stop(f"không tải được CIFAR-100_human.pt ({e}). Bật Internet hoặc thêm file làm input. "
                  "Không thay bằng nhiễu tự sinh.")
    d = torch.load(path, weights_only=False)
    if "clean_label" not in d or "noisy_label" not in d:
        _stop(f"file {path} không có clean_label/noisy_label (keys: {list(d.keys())})")
    clean, noisy = np.asarray(d["clean_label"], np.int64), np.asarray(d["noisy_label"], np.int64)
    check_cifar100n(clean, noisy, y_clean)
    return noisy


def check_cifar100n(clean, noisy, y_clean):
    """assert clean_label trùng torchvision CIFAR-100 train; in tỉ lệ nhiễu và số mẫu mỗi lớp."""
    if clean.shape != y_clean.shape or not np.array_equal(clean, y_clean):
        _stop("clean_label của CIFAR-100N KHÔNG trùng nhãn CIFAR-100 train "
              f"({int((clean != y_clean).sum()) if clean.shape == y_clean.shape else 'khác kích thước'} "
              "mẫu lệch).")
    rate = float((noisy != clean).mean())
    cnt = np.bincount(noisy, minlength=100)
    print(f"CIFAR-100N: tỉ lệ nhiễu thực tế {rate:.4f}; số mẫu mỗi lớp (nhãn nhiễu): "
          f"min {cnt.min()}, max {cnt.max()}, trung vị {int(np.median(cnt))}")
    exp, tol = C.V2_NOISE_RATE
    if abs(rate - exp) > tol:
        _stop(f"tỉ lệ nhiễu {rate:.4f} lệch kỳ vọng {exp} quá {tol}. Không thay bằng nhiễu tự sinh.")


# ============================================================================
# Split
# ============================================================================
def make_split_v2(exp, y_clean, y_noisy=None, seed=C.SPLIT_SEED):
    """exp 'A': F ngẫu nhiên 500, nhãn train = nhãn gốc.
    exp 'B': F = 250 mẫu nhãn nhiễu sai + 250 mẫu nhãn nhiễu đúng; nhãn train = noisy_label cho MỌI mẫu.
    F_cal/F_test 250/250 phân tầng theo nhóm (B: 125/125 mỗi nhóm)."""
    rng = np.random.default_rng(seed)
    n = len(y_clean)
    if exp == "A":
        F = rng.choice(n, C.V2_N_F, replace=False)
        group = np.zeros(C.V2_N_F, np.int8)
        names = ("random",)
        train_label = y_clean.copy()
        F_ids = np.sort(F)
    elif exp == "B":
        assert y_noisy is not None
        wrong, right = np.where(y_noisy != y_clean)[0], np.where(y_noisy == y_clean)[0]
        fw = rng.choice(wrong, C.V2_B_NOISY, replace=False)
        fr = rng.choice(right, C.V2_B_CLEAN, replace=False)
        F_ids = np.sort(np.concatenate([fw, fr]))
        group = np.where(np.isin(F_ids, fw), 1, 0).astype(np.int8)    # 0 clean (noisy=clean), 1 noisy
        names = ("clean", "noisy")
        train_label = y_noisy.copy()
    else:
        raise ValueError(exp)
    split = np.empty(len(F_ids), np.int8)
    for g in range(len(names)):
        pos = np.where(group == g)[0]
        rng.shuffle(pos)
        split[pos[:len(pos) // 2]] = 0
        split[pos[len(pos) // 2:]] = 1
    D_all = np.arange(n, dtype=np.int64)
    return dict(F_ids=F_ids.astype(np.int64), group=group, split=split,
                group_names=np.array(names), train_label=train_label.astype(np.int64),
                y_clean=y_clean.astype(np.int64), D_r_ids=np.setdiff1d(D_all, F_ids),
                D_all_ids=D_all, split_seed=np.int64(seed), exp=np.array(exp))
