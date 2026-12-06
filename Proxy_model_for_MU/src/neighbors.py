"""Danh sách run, đặc trưng, kNN, N_k, tập ngẫu nhiên (mục 5)."""
import json
import os
from dataclasses import dataclass

import numpy as np

from . import config as C


# ============================================================================
# Danh sách run (53 run)
# ============================================================================
@dataclass(frozen=True)
class RunSpec:
    run_id: str
    kind: str            # 'main' | 'rs' | 'os'
    mode: str = ""       # nn | rand | mix | rand2 (rỗng với main)
    k: int = 0
    seed: int = 0
    epochs: int = 50     # số epoch DANH NGHĨA (chế độ smoke ép về 1 lúc chạy)
    stage: int = 1

    @property
    def batch_size(self):
        return C.MAIN["batch_size"] if self.kind == "main" else C.PROXY["batch_size"]

    @property
    def max_lr(self):
        return C.MAIN["max_lr"] if self.kind == "main" else C.PROXY["max_lr"]


def proxy_run_id(kind, mode, k, seed, epochs=50):
    """kind: 'R' hoặc 'O' -> Rs_/Os_..."""
    rid = f"{kind}s_{mode}_k{k}_s{seed}"
    return rid + ("_e200" if epochs == C.EPOCHS_LONG else "")


def _stage_of(mode, k, seed, epochs):
    if epochs == C.EPOCHS_LONG:
        return 2
    if seed != 0:
        return 4
    if mode in C.MIX_MODES or k in (30, 50):
        return 3
    return 2           # nn / rand, k = 10, seed 0


def run_specs():
    specs = [RunSpec(r, "main", epochs=C.MAIN["epochs"], seed=s, stage=1)
             for r, (_, s) in C.MAIN_RUNS.items()]

    def add_pair(mode, k, seed, epochs):
        st = _stage_of(mode, k, seed, epochs)
        for kind, tag in (("R", "rs"), ("O", "os")):
            specs.append(RunSpec(proxy_run_id(kind, mode, k, seed, epochs), tag, mode, k, seed,
                                 epochs, st))

    for mode in C.MODES:
        for k in C.KS:
            for seed in C.SEEDS:
                add_pair(mode, k, seed, C.PROXY["epochs"])
    for mode in C.MIX_MODES:
        for seed in C.SEEDS:
            add_pair(mode, C.MIX_K, seed, C.PROXY["epochs"])
    add_pair("nn", 10, 0, C.EPOCHS_LONG)
    assert len(specs) == 53 and len({s.run_id for s in specs}) == 53
    return specs


def specs_for_stage(stage):
    return [s for s in run_specs() if s.stage == stage]


# ============================================================================
# Đặc trưng và kNN
# ============================================================================
def compute_features(model, data, ids, bs=1000):
    """Đặc trưng 512 chiều của model (eval mode, không augment), L2-chuẩn hoá, float64."""
    import torch
    from .data import predict
    ids_t = torch.as_tensor(np.asarray(ids), device=data.device, dtype=torch.long)
    _, ft = predict(model, data, data.X[ids_t], bs=bs, return_features=True)
    ft = ft.astype(np.float64)
    return ft / np.maximum(np.linalg.norm(ft, axis=1, keepdims=True), 1e-12)


def knn_topk(feat_F, feat_Dr, Dr_ids, kmax):
    """Top-kmax cosine trong D_r' (không lọc nhãn). Hoà thì lấy ID nhỏ hơn.

    feat_* đã L2-chuẩn hoá. Dr_ids phải sắp tăng; sắp xếp ổn định theo -sim nên hoà
    được giải theo vị trí = ID nhỏ hơn. Top-k là tiền tố của top-kmax. -> (|F|, kmax) ID.
    """
    Dr_ids = np.asarray(Dr_ids)
    assert (np.diff(Dr_ids) > 0).all(), "D_r_ids phải sắp tăng"
    sims = feat_F @ feat_Dr.T
    out = np.empty((sims.shape[0], kmax), np.int64)
    for i in range(sims.shape[0]):
        order = np.argsort(-sims[i], kind="stable")[:kmax]
        out[i] = Dr_ids[order]
    return out


def neighbor_union(nbr_k):
    return np.unique(nbr_k)


def save_neighbors(out_dir, nbr_top, split, ks=C.KS):
    """Lưu neighbors_k{k}.npz (ma trận 250xk và N_k) và neighbors_stats.json."""
    stats = {}
    for k in ks:
        nbr = nbr_top[:, :k]
        N = neighbor_union(nbr)
        np.savez(os.path.join(out_dir, f"neighbors_k{k}.npz"), nbr=nbr, N=N)
        lab = split.train_label[N]
        cls = np.bincount(lab, minlength=10).tolist()
        # tỉ lệ mẫu dup có bản trùng của chính nó trong top-k
        dup_pos = np.where(split.group == 2)[0]
        copy_of = {int(o): int(d) for d, o in zip(split.dup_ids, split.dup_orig_ids)}
        hit = [copy_of[int(split.F_ids[p])] in set(nbr[p].tolist()) for p in dup_pos]
        stats[f"k{k}"] = dict(size_N=int(len(N)), max_possible=int(C.N_F * k),
                              class_counts=cls, dup_copy_in_topk_rate=float(np.mean(hit)))
    with open(os.path.join(out_dir, "neighbors_stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)
    return stats


def load_neighbors(out_dir, k):
    z = np.load(os.path.join(out_dir, f"neighbors_k{k}.npz"))
    return z["nbr"], z["N"]


# ============================================================================
# Tập train của từng run
# ============================================================================
def make_set(mode, k, seed, split, N10_and_Nk):
    """Tập S (đã sắp) cho model phụ. N10_and_Nk: dict {k: N_k}."""
    Dr = split.D_r_ids
    Nk = N10_and_Nk[k]
    if mode == "nn":
        return np.sort(Nk)
    if mode == "rand":
        rng = np.random.default_rng(np.random.SeedSequence([k, seed, 1]))
        return np.sort(rng.choice(Dr, size=len(Nk), replace=False))
    if mode == "mix":
        assert k == C.MIX_K
        rng = np.random.default_rng(np.random.SeedSequence([k, seed, 3]))
        rest = np.setdiff1d(Dr, Nk)
        M = rng.choice(rest, size=len(Nk), replace=False)
        return np.sort(np.concatenate([Nk, M]))
    if mode == "rand2":
        assert k == C.MIX_K
        rng = np.random.default_rng(np.random.SeedSequence([k, seed, 2]))
        return np.sort(rng.choice(Dr, size=2 * len(Nk), replace=False))
    raise ValueError(mode)


def train_ids_for(spec, split, Ns):
    """(ids, labels) của một run. Ns: {k: N_k} (None nếu chưa có láng giềng)."""
    if spec.kind == "main":
        ids = split.D_all_ids if C.MAIN_RUNS[spec.run_id][0] == "D'" else split.D_r_ids
    else:
        S = make_set(spec.mode, spec.k, spec.seed, split, Ns)
        ids = np.union1d(S, split.F_ids) if spec.kind == "os" else S
    ids = np.asarray(ids, dtype=np.int64)
    return ids, split.train_label[ids]
