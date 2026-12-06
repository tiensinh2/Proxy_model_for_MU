"""v2: danh sách run, tập S của model phụ, đặc trưng cho `nn` và s_knn (mục 2-4)."""
import os
from dataclasses import dataclass

import numpy as np

from . import config as C
from .neighbors import compute_features  # noqa: F401  (đặc trưng penultimate, L2, không augment)


@dataclass(frozen=True)
class RunSpecV2:
    run_id: str
    kind: str            # 'main' | 'rs'
    mode: str = ""       # rand | nn
    frac: float = 0.0
    seed: int = 0

    @property
    def batch_size(self):
        return C.MAIN["batch_size"] if self.kind == "main" else C.PROXY["batch_size"]

    @property
    def max_lr(self):
        return C.MAIN["max_lr"] if self.kind == "main" else C.PROXY["max_lr"]

    @property
    def epochs(self):
        return C.MAIN["epochs"] if self.kind == "main" else C.PROXY["epochs"]


def rs_run_id(mode, frac, seed):
    return f"Rs_{mode}_f{frac:g}_s{seed}"


def variant_name(mode, frac):
    return f"{mode}_f{frac:g}"


def variant_list():
    """[(mode, frac)]: rand ở 3 mức f và nn ở f = 0.20."""
    return [("rand", f) for f in C.V2_FRACS] + [("nn", C.V2_NN_FRAC)]


def exp_specs():
    """Run của MỘT thí nghiệm: 3 run chính + 12 run phụ."""
    specs = [RunSpecV2(r, "main", seed=s) for r, (_, s) in C.MAIN_RUNS.items()]
    for mode, frac in variant_list():
        for seed in C.V2_SEEDS:
            specs.append(RunSpecV2(rs_run_id(mode, frac, seed), "rs", mode, frac, seed))
    assert len(specs) == 15 and len({s.run_id for s in specs}) == 15
    return specs


# Stage -> (thí nghiệm, bộ lọc run). Stage 6 là đánh giá.
STAGE_INFO = {
    1: ("A", "main"), 2: ("A", "rs_seed0"), 3: ("A", "rs_seed12"),
    4: ("B", "main"), 5: ("B", "rs_all"),
}


def specs_for_stage(stage):
    exp, kind = STAGE_INFO[stage]
    out = []
    for s in exp_specs():
        if kind == "main" and s.kind == "main":
            out.append(s)
        elif kind == "rs_seed0" and s.kind == "rs" and s.seed == 0:
            out.append(s)
        elif kind == "rs_seed12" and s.kind == "rs" and s.seed in (1, 2):
            out.append(s)
        elif kind == "rs_all" and s.kind == "rs":
            out.append(s)
    return exp, out


def subset_size(frac, n_retain):
    return int(round(frac * n_retain))


def make_set_v2(mode, frac, seed, split, nn_order=None):
    """Tập S ⊂ D \\ F gồm round(f·|D \\ F|) mẫu (đã sắp tăng theo ID).
    rand: đều không lặp, rng theo (f, seed). nn: |S| mẫu retain có cosine lớn nhất tới bất kỳ mẫu nào
    trong F (nn_order đã sắp sẵn, hoà thì ID nhỏ hơn); S không phụ thuộc seed."""
    Dr = split.D_r_ids
    m = subset_size(frac, len(Dr))
    if mode == "rand":
        rng = np.random.default_rng(np.random.SeedSequence([int(round(frac * 100)), seed, 11]))
        return np.sort(rng.choice(Dr, size=m, replace=False))
    if mode == "nn":
        assert nn_order is not None, "chưa có nn_retain.npz (chạy stage chính của thí nghiệm trước)"
        return np.sort(nn_order[:m])
    raise ValueError(mode)


def train_ids_for_v2(spec, split, nn_order=None):
    if spec.kind == "main":
        ids = split.D_all_ids if C.MAIN_RUNS[spec.run_id][0] == "D'" else split.D_r_ids
    else:
        ids = make_set_v2(spec.mode, spec.frac, spec.seed, split, nn_order)
    ids = np.asarray(ids, dtype=np.int64)
    return ids, split.train_label[ids]          # B: nhãn nhiễu cho mọi mẫu


# ============================================================================
# Đặc trưng của O: thứ tự `nn` và s_knn
# ============================================================================
def nn_retain_order(feat_F, feat_Dr, Dr_ids):
    """Với mỗi mẫu retain: cosine lớn nhất tới bất kỳ mẫu nào trong F. Trả (ids theo thứ tự giảm dần
    của giá trị đó, hoà thì ID nhỏ hơn; maxsim cùng thứ tự)."""
    assert (np.diff(Dr_ids) > 0).all()
    maxsim = (feat_Dr @ feat_F.T).max(axis=1)
    order = np.lexsort((Dr_ids, -maxsim))
    return Dr_ids[order], maxsim[order]


def knn_label_agreement_nbrs(feat_F, feat_Dr, Dr_ids, k):
    """Top-k láng giềng (cosine) trong D \\ F của mỗi mẫu F; hoà thì ID nhỏ hơn. -> (|F|, k) ID."""
    sims = feat_F @ feat_Dr.T
    out = np.empty((sims.shape[0], k), np.int64)
    for i in range(sims.shape[0]):
        out[i] = Dr_ids[np.argsort(-sims[i], kind="stable")[:k]]
    return out


def save_features_v2(exp_dir, feat_F, feat_Dr, split):
    order, maxsim = nn_retain_order(feat_F, feat_Dr, split.D_r_ids)
    np.savez(os.path.join(exp_dir, "nn_retain.npz"), order=order, maxsim=maxsim)
    nbr = knn_label_agreement_nbrs(feat_F, feat_Dr, split.D_r_ids, C.V2_KNN_K)
    np.savez(os.path.join(exp_dir, f"knn{C.V2_KNN_K}.npz"), nbr=nbr)


def load_nn_order(exp_dir):
    p = os.path.join(exp_dir, "nn_retain.npz")
    return np.load(p)["order"] if os.path.exists(p) else None
