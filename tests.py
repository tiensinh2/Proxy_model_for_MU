"""Kiểm tra bắt buộc trước khi chạy dài (mục 10).

    python tests.py --no-gpu     # phần không cần GPU (chạy trước khi push)
    python tests.py              # thêm kiểm tra model/augment trên thiết bị hiện có
Stage 0 của run.py gọi run_all() rồi chạy smoke và check_outputs().
"""
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config as C                                         # noqa: E402
from src.data import make_split                                     # noqa: E402
from src.evaluate import (conf_metrics, metrics_batch, n_top, threshold_rows,  # noqa: E402
                          top_mask)
from src.neighbors import knn_topk, run_specs                       # noqa: E402
from src.scores import kl_full, one_minus_p                         # noqa: E402

_CACHE = {}


def _split():
    if "s" not in _CACHE:
        rng = np.random.default_rng(0)
        y = rng.integers(0, 10, C.N_ORIG)
        x = np.zeros((C.N_ORIG, 32, 32, 3), np.uint8)
        x[:, ::2] = 120                                          # để augment có nội dung
        _CACHE["s"] = SimpleNamespace(**make_split(x, y))
        _CACHE["y"] = y
    return _CACHE["s"]


def check_split(sp):
    F = sp.F_ids
    assert len(F) == 250 and len(np.unique(F)) == 250 and (np.diff(F) > 0).all()
    cnt = np.bincount(sp.group, minlength=3)
    assert tuple(cnt) == (84, 83, 83), cnt
    assert len(sp.D_r_ids) == 49833, len(sp.D_r_ids)
    assert len(sp.D_all_ids) == 50083, len(sp.D_all_ids)
    assert np.intersect1d(F, sp.D_r_ids).size == 0, "F giao D_r' phải rỗng theo ID"
    assert np.array_equal(sp.D_all_ids, np.union1d(sp.D_r_ids, F))
    flip = F[sp.group == 1]
    assert (sp.train_label[flip] != sp.y_orig[flip]).all(), "mẫu flip phải có y_train != y_orig"
    nonflip = F[sp.group != 1]
    assert (sp.train_label[nonflip] == sp.y_orig[nonflip]).all()
    assert np.array_equal(sp.dup_ids, np.arange(50000, 50083))
    assert np.isin(sp.dup_ids, sp.D_r_ids).all()
    assert np.isin(sp.dup_orig_ids, F[sp.group == 2]).all() and len(sp.dup_orig_ids) == 83
    assert (sp.y_orig[sp.dup_ids] == sp.y_orig[sp.dup_orig_ids]).all()
    assert sp.dup_imgs.shape == (83, 32, 32, 3) and sp.dup_imgs.dtype == np.uint8
    assert tuple(np.bincount(sp.split, minlength=2)) == (125, 125)
    for g, nc in enumerate(C.F_CAL_PER_GROUP):
        assert ((sp.group == g) & (sp.split == 0)).sum() == nc


def test_split():
    check_split(_split())
    sp2 = make_split(np.zeros((C.N_ORIG, 32, 32, 3), np.uint8), _CACHE["y"])
    assert np.array_equal(sp2["F_ids"], _split().F_ids) and np.array_equal(sp2["train_label"], _split().train_label)


def test_flip_label_uniform():
    sp = _split()
    F = sp.F_ids[sp.group == 1]
    d = (sp.train_label[F] - sp.y_orig[F]) % 10
    assert d.min() >= 1 and d.max() <= 9


def test_kl():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 3, (500, 10)), rng.normal(0, 3, (500, 10))
    assert np.abs(kl_full(a, a)).max() == 0.0
    assert (kl_full(a, b) >= 0).all() and kl_full(a, b).max() > 0
    # đối chiếu công thức trực tiếp
    p = np.exp(a - a.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    q = np.exp(b - b.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
    assert np.allclose(kl_full(a, b), (p * np.log(p / q)).sum(1))


def test_one_minus_p_saturation():
    z = np.array([[120.0, 0, 0, 0], [0, 0, 0, 0.0]])
    v = one_minus_p(z, np.array([0, 0]))
    assert v[0] > 0 and np.isclose(v[0], 3 * np.exp(-120), rtol=1e-6), v[0]
    assert np.isclose(v[1], 0.75)


def test_knn():
    rng = np.random.default_rng(2)
    nDr = 600
    Dr = np.sort(rng.choice(np.arange(1000), nDr, replace=False))
    fD = rng.normal(size=(nDr, 16)); fD /= np.linalg.norm(fD, axis=1, keepdims=True)
    fF = rng.normal(size=(250, 16)); fF /= np.linalg.norm(fF, axis=1, keepdims=True)
    # hai vector giống hệt nhau ở vị trí 7 < 400: truy vấn trùng chúng thì ID nhỏ hơn đứng trước
    fD[400] = fD[7]
    fF[0] = fD[7]
    top = knn_topk(fF, fD, Dr, 50)
    assert top[0, 0] == Dr[7] and top[0, 1] == Dr[400], "hoà phải lấy ID nhỏ hơn"
    for k in (10, 30, 50):
        N = np.unique(top[:, :k])
        assert np.isin(N, Dr).all() and len(N) <= 250 * k
    assert np.array_equal(top[:, :10], knn_topk(fF, fD, Dr, 10)), "top-k phải là tiền tố của top-kmax"


def test_run_specs():
    s = run_specs()
    assert len(s) == 53 and len({x.run_id for x in s}) == 53
    by = {}
    for x in s:
        by[x.stage] = by.get(x.stage, 0) + 1
    assert by == {1: 3, 2: 6, 3: 12, 4: 32}, by
    ids = {x.run_id for x in s}
    for must in ("O", "R", "R2", "Rs_nn_k10_s0", "Os_rand_k50_s2", "Rs_mix_k10_s1", "Os_rand2_k10_s2",
                 "Rs_nn_k10_s0_e200", "Os_nn_k10_s0_e200"):
        assert must in ids, must


def test_n_top():
    assert n_top(20, 250) == 50 and n_top(5, 250) == 13 and n_top(5, 125) == 6 and n_top(50, 125) == 63
    m = top_mask(np.array([1.0, 3.0, 3.0, 2.0]), 2)
    assert m.tolist() == [False, True, True, False]
    m = top_mask(np.array([3.0, 3.0, 3.0, 2.0]), 2)
    assert m.tolist() == [True, True, False, False], "hoà thì theo ID (vị trí) nhỏ hơn"


def _synthetic(n=250, seed=3):
    rng = np.random.default_rng(seed)
    grp = np.repeat(np.arange(3), [84, 83, 83]).astype(np.int8)
    main = np.exp(rng.normal(0, 1.5, n)) * np.array([0.3, 2.0, 0.2])[grp]
    split = np.zeros(n, np.int8)
    for g in range(3):
        pos = np.where(grp == g)[0]
        split[pos[len(pos) // 2:]] = 1
    return main, grp, split


def test_proxy_equals_main():
    main, grp, split = _synthetic()
    n = len(main)
    # metric không phụ thuộc ngưỡng
    X, M, G = main[None, :], main[None, :], grp[None, :]
    res = metrics_batch(X, M, G)
    for g in ("all", "clean", "flip", "dup"):
        assert np.isclose(res[f"spearman_{g}"][0], 1.0), g
    assert res["p_at_25"][0] == 1.0 and res["p_at_50"][0] == 1.0
    assert all(res[f"prec_q{q}"][0] == 1.0 and res[f"auroc_q{q}"][0] == 1.0 for q in C.QS)
    # F1 = 1 ở cùng ngưỡng
    masks = {"all": np.ones(n, bool), "cal": split == 0, "test": split == 1}
    rows = threshold_rows(dict(score_name="x"), main, main, masks, grp, True)
    import pandas as pd
    df = pd.DataFrame(rows)
    ok_abs = df[(df.scheme == "abs") & (df.tau_main == df.tau_proxy) & (df.flagged == 0)]
    assert len(ok_abs) > 0 and (ok_abs.F1 == 1.0).all()
    q = df[(df.scheme == "quantile") & (df.flagged == 0)]
    assert len(q) > 0 and (q.F1 == 1.0).all()
    cal = df[(df.scheme == "calibrated") & (df.eval_split == "cal") & (df.flagged == 0)]
    assert len(cal) > 0 and (cal.F1 == 1.0).all(), "calibrate trên F_cal với điểm = s_main phải cho F1 = 1"
    # lưới 9x9 đầy đủ
    full = df[(df.scheme == "abs") & (df.eval_split == "all")]
    assert len(full) == 81
    # cờ NaN khi quá ít dương
    r = conf_metrics(np.array([True] * 3 + [False] * 97), np.array([True] * 3 + [False] * 97), np.zeros(100))
    assert r["flagged"] == 1 and np.isnan(r["F1"]) and r["TP"] == 3


def test_calibrated_uses_only_cal():
    """tau_proxy phải chỉ phụ thuộc F_cal: đổi điểm trên F_test không được đổi tau_proxy."""
    main, grp, split = _synthetic()
    rng = np.random.default_rng(5)
    s1 = main * np.exp(rng.normal(0, 0.5, len(main)))
    s2 = s1.copy()
    s2[split == 1] = rng.permutation(s2[split == 1])
    masks = {"all": np.ones(len(main), bool), "cal": split == 0, "test": split == 1}
    import pandas as pd
    a = pd.DataFrame(threshold_rows(dict(score_name="x"), main, s1, masks, grp, True))
    b = pd.DataFrame(threshold_rows(dict(score_name="x"), main, s2, masks, grp, True))
    ca = a[(a.scheme == "calibrated") & (a.eval_split == "test")].tau_proxy.to_numpy()
    cb = b[(b.scheme == "calibrated") & (b.eval_split == "test")].tau_proxy.to_numpy()
    assert np.array_equal(ca, cb, equal_nan=True)


def test_model_and_aug(device):
    import torch
    from src.data import GPUData
    from src.model import ResNet18
    assert ResNet18(width=64).feat_dim == 512
    m = ResNet18(width=C.MODEL_WIDTH).to(device)
    x = torch.randn(4, 3, 32, 32, device=device)
    lg, ft = m(x, return_features=True)
    assert lg.shape == (4, 10) and ft.shape == (4, 8 * C.MODEL_WIDTH)
    assert m(x).shape == (4, 10)
    imgs = np.random.default_rng(0).integers(0, 256, (64, 32, 32, 3), dtype=np.uint8)
    sp_small = SimpleNamespace(train_label=np.zeros(64, np.int64), F_ids=np.arange(5))
    d = GPUData(imgs, imgs[:8], np.zeros(8, np.int64), sp_small, device)
    gen = torch.Generator(device=device); gen.manual_seed(0)
    xb = d.train_input(torch.arange(16, device=device), gen)
    assert xb.shape == (16, 3, 32, 32) and xb.dtype == torch.float32 and torch.isfinite(xb).all()
    z = d.eval_input(torch.zeros(1, 32, 32, 3, dtype=torch.uint8, device=device))
    assert torch.allclose(z[0, 0, 0, 0].cpu(), torch.tensor((0 - C.MEAN[0]) / C.STD[0]), atol=1e-5)


def test_flip_memorized_auroc():
    """auroc_flip_dup chỉ tính trên flip_memorized; flip_not_memorized có điểm thấp không làm hỏng nó."""
    rng = np.random.default_rng(7)
    G = np.repeat(np.array([0, 1, 2]), [84, 83, 83])[None, :]
    MEM = np.ones((1, 250), bool)
    flip_idx = np.where(G[0] == 1)[0]
    MEM[0, flip_idx[:20]] = False                      # 20 flip không được nhớ
    X = rng.uniform(0, 1, (1, 250))
    X[0, flip_idx[20:]] += 5.0                         # flip_memorized có điểm cao
    X[0, flip_idx[:20]] = -1.0                         # flip_not_memorized có điểm thấp nhất
    res = metrics_batch(X, X.copy(), G, MEM)
    assert res["auroc_flip_dup"][0] == 1.0, "chỉ flip_memorized so với dup"
    assert res["auroc_flipnm_dup"][0] == 0.0
    assert 0.5 < res["auroc_flip_dup_allflip"][0] < 1.0
    assert np.isnan(metrics_batch(X, X.copy(), G, np.zeros((1, 250), bool))["auroc_flip_dup"][0])


NO_GPU_TESTS = [test_flip_memorized_auroc, test_split, test_flip_label_uniform, test_kl, test_one_minus_p_saturation, test_knn,
                test_run_specs, test_n_top, test_proxy_equals_main, test_calibrated_uses_only_cal]


def run_all(device=None):
    for t in NO_GPU_TESTS:
        t()
        print(f"  PASS {t.__name__}")
    if device is not None:
        test_model_and_aug(device)
        print("  PASS test_model_and_aug")
    print("tests: tất cả pass")


def check_outputs(out):
    """Kiểm tra output thật của pipeline (dùng sau smoke): split, láng giềng, đủ 53 run, file kết quả."""
    from src.data import load_split
    sp = load_split(os.path.join(out, "split.npz"))
    check_split(sp)
    for k in C.KS:
        z = np.load(os.path.join(out, f"neighbors_k{k}.npz"))
        assert z["nbr"].shape == (250, k)
        assert np.isin(z["N"], sp.D_r_ids).all(), f"N_{k} phải nằm trong D_r'"
        assert len(z["N"]) <= 250 * k
    missing = [s.run_id for s in run_specs() if not os.path.exists(os.path.join(out, "runs", s.run_id, "DONE"))]
    assert not missing, f"thiếu run: {missing}"
    for rid in ("O", "R", "R2"):
        assert os.path.exists(os.path.join(out, "runs", rid, "model.pt"))
    assert not os.path.exists(os.path.join(out, "runs", "Rs_nn_k10_s0", "model.pt")), "chỉ lưu trọng số O, R, R2"
    for f in ("scores.csv", "results_thresholds.csv", "results_ranking.csv", "runs_summary.csv", "summary.md"):
        assert os.path.getsize(os.path.join(out, f)) > 0, f
    for f in ("fig1_hist_s_main.png", "fig2_scatter.png", "fig3_heatmap_f1.png",
              "fig4_precision_recall_q.png", "fig5_quality_vs_cost.png"):
        assert os.path.exists(os.path.join(out, "figures", f)), f
    import pandas as pd
    df = pd.read_csv(os.path.join(out, "scores.csv"))
    assert len(df) == 250 and (df["s_main"] >= 0).all()
    print("check_outputs: pass")


if __name__ == "__main__":
    dev = None
    if "--no-gpu" not in sys.argv:
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_all(device=dev)
