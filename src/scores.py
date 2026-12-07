"""KL, s_main, s_proxy, s_hybrid, s_knn, s_rs, s_conf_O (mục 6). Tính bằng float64."""
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C
from .neighbors import load_neighbors, proxy_run_id


# ============================================================================
# Hàm cơ bản
# ============================================================================
def log_softmax(z, axis=1):
    z = np.asarray(z, dtype=np.float64)
    m = z.max(axis=axis, keepdims=True)
    s = z - m
    return s - np.log(np.exp(s).sum(axis=axis, keepdims=True))


def kl_full(logits_p, logits_q):
    """KL(p || q) mỗi mẫu. T = 1, không epsilon."""
    lp = log_softmax(logits_p, axis=1)
    lq = log_softmax(logits_q, axis=1)
    return np.clip((np.exp(lp) * (lp - lq)).sum(1), 0, None)


def one_minus_p(logits, y):
    """1 - softmax(logits)[y], tính bằng tổng xác suất các lớp khác (float64) để giữ thứ hạng
    khi p(y) bão hoà gần 1."""
    z = np.asarray(logits, dtype=np.float64)
    e = np.exp(z - z.max(1, keepdims=True))
    mask = np.ones_like(e, dtype=bool)
    mask[np.arange(len(y)), np.asarray(y)] = False
    return (e * mask).sum(1) / e.sum(1)


def s_knn_from_nbr(nbr, train_label, z_ids):
    """1 - tỉ lệ trong top-k láng giềng có train_label bằng train_label của z."""
    lab_nb = train_label[nbr]                                  # (n, k)
    same = (lab_nb == train_label[z_ids][:, None]).mean(1)
    return 1.0 - same


# ============================================================================
# Biến thể (mode, k, seeds, epochs)
# ============================================================================
@dataclass(frozen=True)
class Variant:
    name: str
    mode: str
    k: int
    seeds: tuple
    epochs: int


def variants():
    v = []
    for mode in C.MODES:
        for k in C.KS:
            v.append(Variant(f"{mode}_k{k}", mode, k, C.SEEDS, 50))
    for mode in C.MIX_MODES:
        v.append(Variant(f"{mode}_k{C.MIX_K}", mode, C.MIX_K, C.SEEDS, 50))
    v.append(Variant("nn_k10_s0", "nn", 10, (0,), 50))          # cặp 50 epoch cùng seed 0
    v.append(Variant("nn_k10_e200", "nn", 10, (0,), C.EPOCHS_LONG))
    return v


# ============================================================================
# Đọc logits
# ============================================================================
def run_dir(out, run_id):
    return os.path.join(out, "runs", run_id)


def run_done(out, run_id):
    return os.path.exists(os.path.join(run_dir(out, run_id), "DONE"))


def load_logits_F(out, run_id):
    if not run_done(out, run_id):
        return None
    return np.load(os.path.join(run_dir(out, run_id), "logits_F.npy")).astype(np.float64)


# ============================================================================
# scores.csv
# ============================================================================
def build_scores(out, split):
    """Tạo bảng điểm cho mọi mẫu của F. Biến thể thiếu run thì dùng các seed có đủ cặp
    (Rs, Os) và ghi rõ vào scores_meta.json."""
    F = split.F_ids
    y_train = split.train_label[F]
    df = pd.DataFrame(dict(
        id=F, group=[C.GROUPS[g] for g in split.group],
        split=[C.SPLIT_NAMES[s] for s in split.split],
        y_orig=split.y_orig[F], y_train=y_train))
    meta = dict(variants={}, missing=[])

    O, R, R2 = (load_logits_F(out, r) for r in ("O", "R", "R2"))
    if O is None or R is None or R2 is None:
        meta["missing"] += [r for r, x in (("O", O), ("R", R), ("R2", R2)) if x is None]
        return df, meta
    cols = {}                                    # gom cột rồi concat một lần (tránh DataFrame phân mảnh)
    cols["kl_RO"] = kl_full(R, O)
    cols["kl_R2O"] = kl_full(R2, O)
    cols["s_main"] = (cols["kl_RO"] + cols["kl_R2O"]) / 2
    cols["s_conf_O"] = one_minus_p(O, y_train)
    # flip_memorized: O đoán đúng nhãn đã train (argmax); chỉ định nghĩa cho nhóm flip.
    # Quy tắc cố định theo O, không phụ thuộc điểm của model phụ.
    mem = O.argmax(1) == y_train
    g = split.group
    cols["flip_memorized"] = np.where(g == 1, mem.astype(float), np.nan)
    cols["group4"] = np.where(g == 0, "clean", np.where(g == 2, "dup",
                              np.where(mem, "flip_memorized", "flip_not_memorized")))

    for k in C.KS:
        if os.path.exists(os.path.join(out, f"neighbors_k{k}.npz")):
            nbr, _ = load_neighbors(out, k)
            cols[f"s_knn_k{k}"] = s_knn_from_nbr(nbr, split.train_label, F)

    for v in variants():
        used = []
        for s in v.seeds:
            rs = load_logits_F(out, proxy_run_id("R", v.mode, v.k, s, v.epochs))
            os_ = load_logits_F(out, proxy_run_id("O", v.mode, v.k, s, v.epochs))
            if rs is None or os_ is None:
                meta["missing"] += [proxy_run_id(t, v.mode, v.k, s, v.epochs)
                                    for t, x in (("R", rs), ("O", os_)) if x is None]
                continue
            used.append(s)
            cols[f"kl_RsOs__{v.name}__s{s}"] = kl_full(rs, os_)
            cols[f"kl_RsO__{v.name}__s{s}"] = kl_full(rs, O)
            cols[f"om_p_Rs__{v.name}__s{s}"] = one_minus_p(rs, y_train)
        if not used:
            continue
        for fam, pre in (("proxy", "kl_RsOs"), ("hybrid", "kl_RsO"), ("rs", "om_p_Rs")):
            cols[f"s_{fam}_{v.name}"] = np.mean([cols[f"{pre}__{v.name}__s{s}"] for s in used], axis=0)
        meta["variants"][v.name] = dict(mode=v.mode, k=v.k, epochs=v.epochs,
                                        seeds_expected=list(v.seeds), seeds_used=used,
                                        complete=(len(used) == len(v.seeds)))
    df = pd.concat([df, pd.DataFrame(cols)], axis=1)
    meta["missing"] = sorted(set(meta["missing"]))
    return df, meta


def score_registry(df, meta):
    """Danh sách điểm sẽ đánh giá: dict(name, family, mode, k, variant, kl_scale)."""
    reg = []
    for vname, vm in meta["variants"].items():
        for fam in ("proxy", "hybrid", "rs"):
            reg.append(dict(name=f"s_{fam}_{vname}", family=fam, mode=vm["mode"], k=vm["k"],
                            variant=vname, kl_scale=fam in ("proxy", "hybrid")))
    for k in C.KS:
        if f"s_knn_k{k}" in df:
            reg.append(dict(name=f"s_knn_k{k}", family="knn", mode="", k=k, variant="",
                            kl_scale=False))
    if "s_conf_O" in df:
        reg.append(dict(name="s_conf_O", family="conf_O", mode="", k=0, variant="",
                        kl_scale=False))
    return reg


def save_scores(out, df, meta):
    df.to_csv(os.path.join(out, "scores.csv"), index=False)
    with open(os.path.join(out, "scores_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
