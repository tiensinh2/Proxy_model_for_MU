"""Nạp CIFAR-10, tạo split (một lần, split_seed=0), augment trên GPU (mục 1, 3)."""
import glob
import os
import pickle
from types import SimpleNamespace

import numpy as np

try:  # phần split/test không cần torch
    import torch
except ImportError:  # pragma: no cover
    torch = None

from . import config as C


# ============================================================================
# Nạp dữ liệu thô
# ============================================================================
def _load_pickles(d):
    def one(name):
        with open(os.path.join(d, name), "rb") as fh:
            b = pickle.load(fh, encoding="latin1")
        x = b["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # NHWC uint8
        return np.ascontiguousarray(x), np.asarray(b["labels"], dtype=np.int64)

    xs, ys = zip(*[one(f"data_batch_{i}") for i in range(1, 6)])
    xt, yt = one("test_batch")
    return np.concatenate(xs), np.concatenate(ys), xt, yt


def find_cifar_dir():
    """Tìm thư mục chứa data_batch_1 dưới /kaggle/input (glob đệ quy), rồi ./data."""
    for pat in ("/kaggle/input/**/data_batch_1", "./data/**/data_batch_1"):
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return os.path.dirname(hits[0])
    return None


def fake_cifar(n_train=C.N_ORIG, n_test=10000, seed=123):
    """Ảnh giả có cấu trúc theo lớp. CHỈ cho chế độ DEV (kiểm tra pipeline)."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(40, 215, size=(10, 1, 1, 3)).astype(np.float32)
    pat = rng.normal(0, 25, size=(10, 8, 8, 3)).astype(np.float32).repeat(4, 1).repeat(4, 2)
    protos = base + pat

    def make(n):
        y = rng.integers(0, 10, n).astype(np.int64)
        x = np.empty((n, 32, 32, 3), np.uint8)
        for s in range(0, n, 5000):
            e = min(n, s + 5000)
            v = protos[y[s:e]] + rng.normal(0, 35, (e - s, 32, 32, 3)).astype(np.float32)
            x[s:e] = np.clip(v, 0, 255).astype(np.uint8)
        return x, y

    xtr, ytr = make(n_train)
    xte, yte = make(n_test)
    return xtr, ytr, xte, yte


def load_cifar():
    if C.DEV:
        print("[DEV] dùng ảnh GIẢ, kết quả không có giá trị khoa học")
        return fake_cifar()
    d = find_cifar_dir()
    if d is None:
        from torchvision.datasets import CIFAR10
        CIFAR10(root="data", train=True, download=True)
        CIFAR10(root="data", train=False, download=True)
        d = find_cifar_dir()
        assert d is not None, "không tìm thấy data_batch_1 sau khi tải"
    print(f"CIFAR-10 từ: {d}")
    return _load_pickles(d)


# ============================================================================
# Split
# ============================================================================
def _augment_once(img, rng):
    """Một bản augment cố định: pad 4 reflect + crop ngẫu nhiên, lật ngang p=0.5,
    brightness và contrast nhân hệ số trong [0.9, 1.1] (contrast quanh trung bình ảnh)."""
    p = np.pad(img, ((4, 4), (4, 4), (0, 0)), mode="reflect")
    oy, ox = rng.integers(0, 9, 2)
    c = p[oy:oy + 32, ox:ox + 32].astype(np.float64)
    if rng.random() < 0.5:
        c = c[:, ::-1]
    b = rng.uniform(0.9, 1.1)
    k = rng.uniform(0.9, 1.1)
    c = c * b
    m = c.mean()
    c = (c - m) * k + m
    return np.clip(np.rint(c), 0, 255).astype(np.uint8)


def make_split(x_train, y_train, seed=C.SPLIT_SEED):
    """Trả về dict các mảng (lưu thẳng vào split.npz). F_ids luôn được sắp tăng dần."""
    rng = np.random.default_rng(seed)
    n0 = C.N_ORIG
    assert len(y_train) == n0
    F = rng.choice(n0, C.N_F, replace=False)
    perm = rng.permutation(F)
    a, b = C.N_CLEAN, C.N_CLEAN + C.N_FLIP
    clean, flip, dup = np.sort(perm[:a]), np.sort(perm[a:b]), np.sort(perm[b:])
    assert (len(clean), len(flip), len(dup)) == (C.N_CLEAN, C.N_FLIP, C.N_DUP)
    F_ids = np.sort(F)

    group = np.empty(C.N_F, np.int8)
    group[np.searchsorted(F_ids, clean)] = 0
    group[np.searchsorted(F_ids, flip)] = 1
    group[np.searchsorted(F_ids, dup)] = 2

    n_all = n0 + C.N_DUP
    y_orig = np.empty(n_all, np.int64)
    y_orig[:n0] = y_train
    dup_ids = n0 + np.arange(C.N_DUP, dtype=np.int64)
    y_orig[dup_ids] = y_train[dup]                      # bản trùng giữ nhãn gốc
    train_label = y_orig.copy()
    new_lab = (y_train[flip] + rng.integers(1, 10, size=len(flip))) % 10   # đều trên 9 lớp khác
    assert (new_lab != y_train[flip]).all()
    train_label[flip] = new_lab

    dup_imgs = np.stack([_augment_once(x_train[o], rng) for o in dup])

    D_r = np.concatenate([np.setdiff1d(np.arange(n0), F_ids), dup_ids]).astype(np.int64)
    D_all = np.sort(np.concatenate([D_r, F_ids]))

    split = np.empty(C.N_F, np.int8)                    # 0 = F_cal, 1 = F_test
    for g in range(3):
        pos = np.where(group == g)[0]
        rng.shuffle(pos)
        n_cal = C.F_CAL_PER_GROUP[g]
        split[pos[:n_cal]] = 0
        split[pos[n_cal:]] = 1

    return dict(
        F_ids=F_ids.astype(np.int64), group=group, split=split,
        y_orig=y_orig, train_label=train_label,
        dup_ids=dup_ids, dup_orig_ids=dup.astype(np.int64), dup_imgs=dup_imgs,
        D_r_ids=D_r, D_all_ids=D_all.astype(np.int64),
        split_seed=np.int64(seed),
    )


def save_split(path, split):
    np.savez(path, **split)


def load_split(path):
    z = np.load(path)
    return SimpleNamespace(**{k: z[k] for k in z.files})


def build_images(x_train, split):
    """Ảnh của mọi ID 0..50082 (NHWC uint8)."""
    return np.concatenate([x_train, split.dup_imgs], axis=0)


# ============================================================================
# Dữ liệu trên GPU + augment theo batch
# ============================================================================
class GPUData:
    def __init__(self, images, x_test, y_test, split, device, mean=C.MEAN, std=C.STD,
                 num_classes=10, group_names=C.GROUPS):
        self.device = device
        self.num_classes = num_classes
        self.group_names = tuple(group_names)
        self.split = split
        self.X = torch.from_numpy(images).to(device)                # (50083,32,32,3) uint8
        self.Xte = torch.from_numpy(x_test).to(device)
        self.yte = torch.from_numpy(y_test).to(device)
        self.train_label = torch.from_numpy(split.train_label).to(device)
        self.F_ids = torch.from_numpy(split.F_ids).to(device)
        mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        std = torch.tensor(std, device=device).view(1, 3, 1, 1)
        self._mean, self._std = mean, std

    def normalize(self, xb):
        """uint8 NHWC -> float32 NCHW (channels_last), đã chuẩn hoá."""
        x = xb.permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - self._mean) / self._std
        return x.contiguous(memory_format=torch.channels_last)

    def train_input(self, ids, gen):
        """Random crop 32 (pad 4, zero) + lật ngang, theo từng mẫu, trên GPU."""
        xb = self.X[ids]
        B = xb.shape[0]
        dev = self.device
        xp = torch.zeros(B, 40, 40, 3, dtype=torch.uint8, device=dev)
        xp[:, 4:36, 4:36] = xb
        oy = torch.randint(0, 9, (B,), device=dev, generator=gen)
        ox = torch.randint(0, 9, (B,), device=dev, generator=gen)
        ar = torch.arange(32, device=dev)
        iy = (oy[:, None] + ar)[:, :, None]
        ix = (ox[:, None] + ar)[:, None, :]
        bi = torch.arange(B, device=dev)[:, None, None]
        out = xp[bi, iy, ix]                                         # (B,32,32,3)
        flip = torch.rand(B, device=dev, generator=gen) < 0.5
        out = torch.where(flip[:, None, None, None], out.flip(2), out)
        return self.normalize(out)

    def eval_input(self, xb):
        return self.normalize(xb)


def predict(model, data, x_uint8, bs=1000, return_features=False):
    """Logits (và đặc trưng) ở eval mode, không augment, fp32. Trả về numpy float32."""
    was_training = model.training
    model.eval()
    logits, feats = [], []
    with torch.no_grad():
        for s in range(0, x_uint8.shape[0], bs):
            x = data.eval_input(x_uint8[s:s + bs])
            if return_features:
                lg, ft = model(x, return_features=True)
                feats.append(ft.float().cpu())
            else:
                lg = model(x)
            logits.append(lg.float().cpu())
    model.train(was_training)
    lg = torch.cat(logits).numpy().astype(np.float32)
    if return_features:
        return lg, torch.cat(feats).numpy().astype(np.float32)
    return lg
