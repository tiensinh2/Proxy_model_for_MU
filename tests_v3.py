"""Kiểm tra bắt buộc của v3 (mục 8 của docs/SETUP_v3.md).

    python tests_v3.py --no-gpu     # phần không cần torch/GPU (chạy trước khi push)
    python tests_v3.py              # thêm kiểm tra các phương pháp unlearn trên dữ liệu nhỏ
"""
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config as C                                                       # noqa: E402
from src.evaluate_v3 import at_delta, boot_diff, boot_idx, cell_criteria          # noqa: E402
from src.metrics_v3 import binary_kl, leak_overforget, membership_auc            # noqa: E402
from src.select_v3 import (balanced_accuracy_threshold, family_of, make_selection,  # noqa: E402
                           strategy_ids)


def _df(n=500, seed=0):
    import pandas as pd
    rng = np.random.default_rng(seed)
    sm = np.exp(rng.normal(-1.0, 1.5, n))
    d = dict(s_main=sm, s_conf_O=rng.uniform(0, 1, n),
             split=np.where(np.arange(n) % 2 == 0, "cal", "test"))
    for k in C.V3_SEEDS:
        d[f"kl_RsO__{C.V3_RS_VARIANT}__s{k}"] = sm * np.exp(rng.normal(0, 0.7, n))
        d[f"om_p_Rs__{C.V3_RS_VARIANT}__s{k}"] = rng.uniform(0, 1, n)
    return pd.DataFrame(d)


def test_strategies():
    p1, p2, ex = strategy_ids()
    ids = p1 + p2
    assert len(ids) == 15 and len(set(ids)) == 15 and ex == []
    assert strategy_ids(True)[2] and len(strategy_ids(True)[2]) == 12
    assert family_of("ALL") == "ALL" and family_of("conf_O") == "conf_O"
    assert family_of("s_rs_k2") == "s_rs" and family_of("RAND_s_hybrid_k1") == "RAND_s_hybrid"
    assert family_of("s_hybrid_top100_k0") == "s_hybrid_top100"


def test_selection():
    df = _df()
    masks, info = make_selection(df)
    assert set(masks) == set(strategy_ids()[0] + strategy_ids()[1])
    assert masks["ALL"].all() and len(masks["ALL"]) == 500
    assert (masks["ORACLE"] == (df.s_main.to_numpy() >= 0.5)).all()
    for S in ("s_rs", "s_hybrid"):
        for k in C.V3_SEEDS:
            assert masks[f"RAND_{S}_k{k}"].sum() == masks[f"{S}_k{k}"].sum(), "RAND cùng cỡ với U"
    assert not np.array_equal(masks["RAND_s_rs_k0"], masks["RAND_s_rs_k1"])
    m2, _ = make_selection(df)
    assert all(np.array_equal(masks[k], m2[k]) for k in masks), "chọn phải tất định"
    # θ chỉ phụ thuộc F_cal: đổi điểm trên F_test không được đổi θ
    df2 = df.copy()
    te = df2.split == "test"
    df2.loc[te, "s_conf_O"] = 1 - df2.loc[te, "s_conf_O"]
    _, info2 = make_selection(df2)
    assert info["conf_O"]["theta"] == info2["conf_O"]["theta"]
    # θ cực đại balanced accuracy trên cal
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.95])
    y = np.array([0, 0, 0, 1, 1, 1], bool)
    th, ba = balanced_accuracy_threshold(s, y, np.ones(6, bool))
    assert ba == 1.0 and 0.3 < th <= 0.8
    # hai chiến lược dùng đúng điểm của seed k
    assert np.array_equal(masks["s_hybrid_k1"], df[f"kl_RsO__{C.V3_RS_VARIANT}__s1"].to_numpy() >= info["s_hybrid_k1"]["theta"])


def test_metrics():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 3, (300, 100)), rng.normal(0, 3, (300, 100))
    y = rng.integers(0, 100, 300)
    assert np.abs(binary_kl(a, a, y)).max() == 0.0 and (binary_kl(a, b, y) >= 0).all()
    # U = R + tăng logit nhãn -> p_U(y) > p_R(y) -> chỉ có Leak
    U = a.copy()
    U[np.arange(300), y] += 3.0
    need = rng.random(300) < 0.5
    leak, over = leak_overforget(a, U, y, need)
    assert leak > 0 and over == 0.0
    U2 = a.copy()
    U2[np.arange(300), y] -= 3.0                         # p_U(y) < p_R(y) -> chỉ có OverForget
    leak2, over2 = leak_overforget(a, U2, y, need)
    assert leak2 == 0.0 and over2 > 0
    # chính xác khi p gần 1
    z = np.zeros((2, 100)); z[:, 3] = 80.0
    z2 = z.copy(); z2[:, 3] = 90.0
    assert np.isfinite(binary_kl(z, z2, np.array([3, 3]))).all() and (binary_kl(z, z2, np.array([3, 3])) > 0).all()
    assert np.isnan(membership_auc(np.zeros(3), np.ones(10)))          # < 5 mẫu: NaN
    assert membership_auc(np.zeros(20), np.ones(20)) == 1.0           # thành viên loss thấp hơn hẳn
    assert abs(membership_auc(rng.random(300), rng.random(300)) - 0.5) < 0.1


def _ex(n=250, seed=2):
    rng = np.random.default_rng(seed)
    R = rng.normal(0, 3, (500, 100))
    return SimpleNamespace(R=R, y=rng.integers(0, 100, 500), need=rng.random(500) < 0.5,
                           test=np.arange(500) % 2 == 1, nT=250)


def test_at_delta():
    ex = _ex()
    rng = np.random.default_rng(3)
    run = dict(test_acc=np.array([0.70, 0.699, 0.693, 0.680]), retain_acc=np.array([0.9, 0.9, 0.89, 0.85]),
               steps=np.array([0, 50, 100, 150]), mia_unsel=np.full(4, 0.5), mia_sel=np.full(4, 0.5),
               logits_F=rng.normal(0, 3, (4, 500, 100)).astype(np.float32))
    assert at_delta(run, ex, 0.5)["step"] == 100
    assert at_delta(run, ex, 1.0)["step"] == 150
    assert at_delta(run, ex, 2.0)["step"] == 150
    assert at_delta(run, ex, 2.5) is None, "chưa đạt thì 'không đạt'"
    a = at_delta(run, ex, 1.0)
    assert a["kl_ps"].shape == (250,) and abs(a["test_drop"] - 2.0) < 1e-9 and abs(a["retain_drop"] - 5.0) < 1e-9


def test_criteria():
    rng = np.random.default_rng(4)
    ex = SimpleNamespace(kl0=np.full(250, 3.0), floor=np.full(250, 0.5), nT=250)
    idx = boot_idx(250, 300)
    noise = lambda m: m + rng.normal(0, 0.05, 250)                                # noqa: E731
    stats = {"ALL": dict(kl_ps=noise(1.0)), "ORACLE": dict(kl_ps=noise(0.8)), "conf_O": dict(kl_ps=noise(2.0)),
             "s_rs": dict(kl_ps=noise(1.2)), "RAND_s_rs": dict(kl_ps=noise(2.0)),
             "s_hybrid": dict(kl_ps=noise(1.9)), "RAND_s_hybrid": dict(kl_ps=noise(2.0))}
    cr = cell_criteria(stats, ex, idx, 0.10)
    r = cr["per_S"]["s_rs"]
    # KL_S = 1.2 <= KL_ALL + 0.10 x (3.0 - 0.5) = 1.25: P2 đạt; P1 và P3 đạt
    assert r["p1"] and r["p2"] and r["p3"] and r["passed"]
    assert np.isclose(r["improve"], (2.0 - 1.2) / (2.0 - 0.8), atol=0.05)
    assert cr["cell_pass"] == (r["passed"] or cr["per_S"]["s_hybrid"]["passed"])
    assert not cr["per_S"]["s_hybrid"]["p3"], "s_hybrid chỉ cải thiện ~0.08 < 0.5"
    stats["conf_O"] = dict(kl_ps=noise(1.0))                    # conf_O tốt ngang: P1 phải rớt
    assert not cell_criteria(stats, ex, idx, 0.10)["per_S"]["s_rs"]["p1"]
    stats["ORACLE"] = dict(kl_ps=noise(2.5))                    # ORACLE kém RAND: P3 không xác định
    cr = cell_criteria(stats, ex, idx, 0.10)
    assert not cr["per_S"]["s_rs"]["p3"] and cr["oracle_not_better"]
    miss = cell_criteria({"ALL": stats["ALL"]}, ex, idx, 0.10)
    assert not miss["evaluable"] and not miss["cell_pass"]
    d, lo, hi = boot_diff(np.zeros(250), np.ones(250), idx)
    assert d == -1.0 and hi < 0


NO_GPU_TESTS = [test_strategies, test_selection, test_metrics, test_at_delta, test_criteria]


def test_unlearn_methods(device):
    import torch
    from src.data import GPUData
    from src.model import ResNet18
    from src.unlearn import eval_model, run_unlearn, salun_mask, load_model
    rng = np.random.default_rng(0)
    n = 1200
    imgs = rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8)
    labels = rng.integers(0, 100, n)
    F_ids = np.arange(0, 40)
    split = SimpleNamespace(train_label=labels, F_ids=F_ids, split=(np.arange(40) % 2).astype(np.int8),
                            group=np.zeros(40, np.int8), D_r_ids=np.arange(40, n))
    data = GPUData(imgs, imgs[:300], rng.integers(0, 100, 300), split, device, mean=C.V2_MEAN, std=C.V2_STD,
                   num_classes=100)
    tmp = tempfile.mkdtemp()
    O_path = os.path.join(tmp, "O.pt")
    torch.manual_seed(0)
    torch.save(ResNet18(num_classes=100, width=C.MODEL_WIDTH).state_dict(), O_path)
    ctx = SimpleNamespace(data=data, split=split, device=device, smoke=True, O_path=O_path, eval_n_test=300,
                          retain_ids_t=torch.as_tensor(split.D_r_ids, device=device),
                          retain_eval_ids_t=torch.as_tensor(np.arange(40, 240), device=device))
    mask = np.zeros(40, bool)
    mask[:12] = True
    ref = eval_model(load_model(O_path, device), ctx)
    for method in C.V3_METHODS:
        hp = dict(C.V3_HP_DEFAULTS[method])
        r = run_unlearn(method, hp, ctx, mask, 0, steps=3, every=1)
        assert r["logits_F"].shape == (4, 40, 100) and len(r["steps"]) == 4 and r["steps"][0] == 0
        assert np.allclose(r["logits_F"][0], ref["logits_F"], atol=1e-4), "checkpoint 0 phải là O"
        assert np.isfinite(r["logits_F"]).all()
        assert not np.allclose(r["logits_F"][-1], r["logits_F"][0]), f"{method}: model phải thay đổi"
        if method == "salun":
            assert r["extra"]["unmasked_params_changed"] == 0, "chỉ trọng số trong mặt nạ được đổi"
            assert abs(r["extra"]["mask_kept_fraction"] - hp["ratio"]) < 0.01
    # NegGrad dừng khi retain acc giảm quá 5 điểm
    r = run_unlearn("neggrad", {**C.V3_HP_DEFAULTS["neggrad"], "lr": 5.0}, ctx, mask, 0, steps=40, every=1)
    assert r["stop_reason"] in ("retain_drop", "nan", "max_steps")
    m = load_model(O_path, device)
    mk, kept = salun_mask(m, ctx, torch.as_tensor(F_ids[:12], device=device),
                          torch.as_tensor(labels[:12], device=device), 0.3)
    assert abs(kept - 0.3) < 0.01


def run_all(device=None):
    for fn in NO_GPU_TESTS:
        fn()
        print(f"  PASS {fn.__name__}")
    if device is not None:
        test_unlearn_methods(device)
        print("  PASS test_unlearn_methods")
    print("tests v3: tất cả pass")


def check_outputs(root):
    """Sau smoke: đủ 90 run, file kết quả."""
    from src.evaluate_v3 import run_done
    for exp in ("A", "B"):
        d = os.path.join(root, exp)
        for f in ("selection.npz", "selection.json", "reference.npz", "retain_eval.npy", "scores.csv"):
            assert os.path.exists(os.path.join(d, f)), f"[{exp}] thiếu {f}"
        for method in C.V3_METHODS:
            for sid in sum(strategy_ids(), []):
                assert run_done(root, exp, method, sid), f"[{exp}/{method}] thiếu {sid}"
                z = np.load(os.path.join(d, method, sid, "ckpts.npz"))
                assert z["logits_F"].shape[1:] == (500, 100) and len(z["steps"]) == len(z["test_acc"])
    for f in ("results_v3.csv", "criteria_v3.csv", "summary_v3.md"):
        assert os.path.getsize(os.path.join(root, f)) > 0, f
    for m in C.V3_METHODS:
        assert os.path.exists(os.path.join(root, "figures", f"pareto_{m}.png")), m
    print("check_outputs v3: pass")


if __name__ == "__main__":
    dev = None
    if "--no-gpu" not in sys.argv:
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_all(device=dev)
