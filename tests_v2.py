"""Kiểm tra bắt buộc của v2 (mục 8 của docs/SETUP_v2.md, cộng các kiểm tra của v1).

    python tests_v2.py --no-gpu     # phần không cần GPU (chạy trước khi push)
    python tests_v2.py              # thêm kiểm tra model 100 lớp và augment
"""
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tests as t1                                                        # noqa: E402
from src import config as C                                               # noqa: E402
from src.data_v2 import check_cifar100n, make_split_v2                    # noqa: E402
from src.evaluate import threshold_rows                                   # noqa: E402
from src.evaluate_v2 import (h3_positives, make_masks, metrics_batch_v2,  # noqa: E402
                             recoverable_defs)
from src.runs_v2 import (exp_specs, make_set_v2, nn_retain_order, specs_for_stage,  # noqa: E402
                         subset_size)
from src.scores_v2 import entropy, p_of_label                             # noqa: E402

_CACHE = {}


def _labels():
    if "y" not in _CACHE:
        rng = np.random.default_rng(0)
        y = rng.integers(0, 100, 50000)
        noisy = y.copy()
        fl = rng.random(50000) < 0.40
        noisy[fl] = (y[fl] + rng.integers(1, 100, fl.sum())) % 100
        _CACHE.update(y=y, noisy=noisy)
    return _CACHE["y"], _CACHE["noisy"]


def _splits():
    if "A" not in _CACHE:
        y, noisy = _labels()
        _CACHE["A"] = SimpleNamespace(**make_split_v2("A", y))
        _CACHE["B"] = SimpleNamespace(**make_split_v2("B", y, noisy))
    return _CACHE["A"], _CACHE["B"]


def check_split_v2(sp, exp):
    F = sp.F_ids
    assert len(F) == 500 and len(np.unique(F)) == 500 and (np.diff(F) > 0).all(), "|F| = 500"
    assert np.intersect1d(F, sp.D_r_ids).size == 0, "F giao (D \\ F) phải rỗng"
    assert len(sp.D_r_ids) == 49500 and len(sp.D_all_ids) == 50000
    assert np.array_equal(np.union1d(sp.D_r_ids, F), sp.D_all_ids)
    assert tuple(np.bincount(sp.split, minlength=2)) == (250, 250), "F_cal/F_test 250/250"
    if exp == "A":
        assert (sp.train_label == sp.y_clean).all(), "A dùng nhãn gốc"
    else:
        cnt = np.bincount(sp.group, minlength=2)
        assert tuple(cnt) == (250, 250), "B: đúng 250 clean và 250 noisy"
        noisy_ids = F[sp.group == 1]
        clean_ids = F[sp.group == 0]
        assert (sp.train_label[noisy_ids] != sp.y_clean[noisy_ids]).all(), "nhóm noisy: noisy != clean"
        assert (sp.train_label[clean_ids] == sp.y_clean[clean_ids]).all(), "nhóm clean: noisy = clean"
        assert ((sp.group == 0) & (sp.split == 0)).sum() == 125 and ((sp.group == 1) & (sp.split == 0)).sum() == 125


def test_split_v2():
    a, b = _splits()
    check_split_v2(a, "A")
    check_split_v2(b, "B")
    y, noisy = _labels()
    assert (b.train_label == noisy).all(), "B: noisy_label cho MỌI mẫu (kể cả retain)"
    again = make_split_v2("B", y, noisy)
    assert np.array_equal(again["F_ids"], b.F_ids) and np.array_equal(again["split"], b.split)


def test_cifar100n_check():
    y, noisy = _labels()
    check_cifar100n(y, noisy, y)                                     # khớp: không lỗi
    bad = y.copy()
    bad[0] = (bad[0] + 1) % 100
    for fn, args in ((check_cifar100n, (bad, noisy, y)),
                     (check_cifar100n, (y, y.copy(), y))):           # lệch nhãn sạch; tỉ lệ nhiễu 0
        try:
            fn(*args)
        except SystemExit:
            continue
        raise AssertionError("phải dừng và báo")


def test_subsets():
    a, _ = _splits()
    sizes = [subset_size(f, len(a.D_r_ids)) for f in C.V2_FRACS]
    assert sizes == [4950, 9900, 19800], sizes
    for seed in (0, 1):
        S = make_set_v2("rand", 0.2, seed, a)
        assert len(S) == 9900 and len(np.unique(S)) == 9900 and np.isin(S, a.D_r_ids).all()
        assert np.intersect1d(S, a.F_ids).size == 0
    assert not np.array_equal(make_set_v2("rand", 0.2, 0, a), make_set_v2("rand", 0.2, 1, a))
    assert np.array_equal(make_set_v2("rand", 0.2, 0, a), make_set_v2("rand", 0.2, 0, a))
    # nn: cosine lớn nhất tới F, hoà thì ID nhỏ hơn
    rng = np.random.default_rng(1)
    Dr = np.arange(1000, 1600)
    fD = rng.normal(size=(600, 16)); fD /= np.linalg.norm(fD, axis=1, keepdims=True)
    fF = rng.normal(size=(20, 16)); fF /= np.linalg.norm(fF, axis=1, keepdims=True)
    fD[500] = fD[3]                                                  # hai mẫu y hệt: ID nhỏ hơn trước
    order, maxsim = nn_retain_order(fF, fD, Dr)
    assert (np.diff(maxsim) <= 1e-15).all()
    assert list(order).index(Dr[3]) < list(order).index(Dr[500])
    ref = (fD @ fF.T).max(1)
    assert np.isclose(maxsim[0], ref.max())
    an = SimpleNamespace(D_r_ids=Dr)
    S = make_set_v2("nn", 0.2, 0, an, nn_order=order)
    assert len(S) == 120 and np.isin(S, order[:120]).all()


def test_run_specs_v2():
    s = exp_specs()
    assert len(s) == 15 and len({x.run_id for x in s}) == 15
    assert sum(x.kind == "rs" and x.mode == "rand" for x in s) == 9
    assert sum(x.kind == "rs" and x.mode == "nn" for x in s) == 3
    assert {x.frac for x in s if x.mode == "nn"} == {0.2}
    counts = {st: len(specs_for_stage(st)[1]) for st in (1, 2, 3, 4, 5)}
    assert counts == {1: 3, 2: 4, 3: 8, 4: 3, 5: 12}, counts
    assert [specs_for_stage(st)[0] for st in (1, 2, 3, 4, 5)] == ["A", "A", "A", "B", "B"]
    for must in ("O", "R", "R2", "Rs_rand_f0.1_s0", "Rs_rand_f0.4_s2", "Rs_nn_f0.2_s1"):
        assert must in {x.run_id for x in s}, must


def test_scores_v2():
    z = np.zeros((3, 100))
    assert np.allclose(entropy(z), np.log(100))
    lg = np.zeros((2, 100)); lg[0, 5] = 50
    p = p_of_label(lg, np.array([5, 7]))
    assert p[0] > 0.999 and np.isclose(p[1], 0.01)


def _fake_df(n=500, seed=4):
    import pandas as pd
    rng = np.random.default_rng(seed)
    sm = np.exp(rng.normal(-1.0, 1.5, n))
    pR = rng.uniform(0, 1, n)
    return pd.DataFrame(dict(
        s_main=sm, p_R=pR, om_p_R=1 - pR, memorized=rng.integers(0, 2, n),
        group=np.where(rng.random(n) < 0.5, "noisy", "clean")))


def test_proxy_equals_main_v2():
    """Điểm = s_main: Spearman = 1 và F1 = 1 ở cùng ngưỡng; mọi nhóm; precision@100 = 1."""
    df = _fake_df()
    n = len(df)
    main = df["s_main"].to_numpy()
    grp = np.where(df.group == "noisy", 1, 0).astype(np.int8)
    split = np.zeros(n, np.int8)
    split[np.random.default_rng(1).permutation(n)[:n // 2]] = 1
    masks = {"all": np.ones(n, bool), "cal": split == 0, "test": split == 1}
    import pandas as pd
    rows = pd.DataFrame(threshold_rows(dict(score_name="x"), main, main, masks, grp, True, ("clean", "noisy")))
    ok = rows[(rows.scheme == "abs") & (rows.tau_main == rows.tau_proxy) & (rows.flagged == 0)]
    assert len(ok) > 0 and (ok.F1 == 1.0).all()
    q = rows[(rows.scheme == "quantile") & (rows.flagged == 0)]
    assert len(q) > 0 and (q.F1 == 1.0).all()
    assert "main_pos_noisy" in rows.columns
    cal = rows[(rows.scheme == "calibrated") & (rows.eval_split == "cal") & (rows.flagged == 0)]
    assert len(cal) > 0 and (cal.F1 == 1.0).all()
    X = main[None, :]
    res = metrics_batch_v2(X, X.copy(), {k: v[None, :] for k, v in make_masks(df, "B").items()},
                           {k: v[None, :] for k, v in h3_positives(df).items()},
                           df["om_p_R"].to_numpy()[None, :])
    for k, v in res.items():
        if k.startswith("spearman_"):
            assert np.isnan(v[0]) or np.isclose(v[0], 1.0), k
    assert res["p_at_100"][0] == 1.0 and res["p_at_50"][0] == 1.0 and res["auroc_q20"][0] == 1.0
    assert len(res["spearman_noisy_memorized"]) == 1


def test_h3_metrics():
    """Điểm = 1 - p_R phải dự đoán nonrec hoàn hảo; điểm ngẫu nhiên thì gần 0.5."""
    df = _fake_df()
    n = len(df)
    om = df["om_p_R"].to_numpy()
    h3 = {k: v[None, :] for k, v in h3_positives(df).items()}
    res = metrics_batch_v2(om[None, :], om[None, :], {}, h3, om[None, :])
    for k in h3:
        assert res[f"h3_auroc_{k}"][0] == 1.0, k
    assert np.isclose(res["h3_spearman_pR"][0], 1.0)
    rnd = np.random.default_rng(9).random(n)
    res = metrics_batch_v2(rnd[None, :], rnd[None, :], {}, h3, om[None, :])
    assert abs(res["h3_auroc_nonrec_p0.5"][0] - 0.5) < 0.1
    rec = recoverable_defs(df)
    assert set(rec) == {"p_R>=0.5", "p_R>=0.1", "p_R>=0.3", "p_R bottom20%=nonrec"}
    assert (~rec["p_R bottom20%=nonrec"]).sum() == 100


NO_GPU_TESTS = [test_split_v2, test_cifar100n_check, test_subsets, test_run_specs_v2, test_scores_v2,
                test_proxy_equals_main_v2, test_h3_metrics]


def test_model_100(device):
    import torch
    from src.model import ResNet18
    m = ResNet18(num_classes=C.V2_NUM_CLASSES, width=C.MODEL_WIDTH).to(device)
    x = torch.randn(4, 3, 32, 32, device=device)
    lg, ft = m(x, return_features=True)
    assert lg.shape == (4, 100) and ft.shape == (4, 8 * C.MODEL_WIDTH)
    assert ResNet18(num_classes=100, width=64).feat_dim == 512


def run_all(device=None):
    for fn in t1.NO_GPU_TESTS:                    # các kiểm tra v1 dùng chung (KL, 1-p, hoà ID, ...)
        if fn.__name__ in ("test_kl", "test_one_minus_p_saturation", "test_n_top", "test_knn"):
            fn()
            print(f"  PASS (v1) {fn.__name__}")
    for fn in NO_GPU_TESTS:
        fn()
        print(f"  PASS {fn.__name__}")
    if device is not None:
        test_model_100(device)
        print("  PASS test_model_100")
    print("tests v2: tất cả pass")


def check_outputs(root):
    """Sau smoke: đủ run, file kết quả, và smoke không lẫn vào kết quả thật."""
    import pandas as pd
    from src.data import load_split
    for exp in ("A", "B"):
        d = os.path.join(root, exp)
        sp = load_split(os.path.join(d, f"split_{exp}.npz"))
        check_split_v2(sp, exp)
        for s in exp_specs():
            assert os.path.exists(os.path.join(d, "runs", s.run_id, "DONE")), f"[{exp}] thiếu {s.run_id}"
        for rid in ("O", "R", "R2"):
            assert os.path.exists(os.path.join(d, "runs", rid, "model.pt"))
        assert not os.path.exists(os.path.join(d, "runs", "Rs_rand_f0.1_s0", "model.pt"))
        assert os.path.exists(os.path.join(d, "nn_retain.npz")) and os.path.exists(os.path.join(d, "knn20.npz"))
        for f in ("scores.csv", "results_thresholds.csv", "results_ranking.csv", "runs_summary.csv",
                  "table_2x2.csv", "table_groups.csv", "cost.csv", "summary.md"):
            assert os.path.getsize(os.path.join(d, f)) > 0, f"[{exp}] {f}"
        for f in ("fig1_hist_s_main.png", "fig2_scatter.png", "fig3_heatmap_f1.png",
                  "fig4_precision_recall_q.png", "fig5_quality_vs_cost.png", "fig6_h3_pRs_vs_pR.png"):
            assert os.path.exists(os.path.join(d, "figures", f)), f"[{exp}] {f}"
        df = pd.read_csv(os.path.join(d, "scores.csv"))
        assert len(df) == 500 and (df["s_main"] >= 0).all()
        rs = pd.read_csv(os.path.join(d, "runs_summary.csv"))
        assert rs.smoke.all(), "smoke phải được đánh dấu trong runs_summary.csv"
        assert (rs.epochs == C.SMOKE_EPOCHS).all()
    assert os.path.getsize(os.path.join(root, "summary_v2.md")) > 0
    print("check_outputs v2: pass")


if __name__ == "__main__":
    dev = None
    if "--no-gpu" not in sys.argv:
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_all(device=dev)
