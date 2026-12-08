"""Kiểm tra bắt buộc của v3 (docs/SETUP_v3.md). run_v3.py gọi run_all() ở đầu mỗi lần chạy.

    python tests_v3.py --no-gpu     # phần không cần torch/GPU (chạy trước khi push)
    python tests_v3.py              # thêm kiểm tra các phương pháp unlearn trên dữ liệu nhỏ
"""
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config as C                                                           # noqa: E402
from src.evaluate_v3 import (ExpData, at_delta, boot_diff, boot_idx, cell_criteria, t_select)  # noqa: E402
from src.metrics_v3 import (activation_distance, binary_kl, js_divergence, leak_overforget,   # noqa: E402
                            membership_auc, mia_efficacy)
from src.select_v3 import balanced_accuracy_threshold, family_of, make_selection, strategy_ids  # noqa: E402


def _df(n=500, seed=0):
    import pandas as pd
    rng = np.random.default_rng(seed)
    sm = np.exp(rng.normal(-1.0, 1.5, n))
    d = dict(s_main=sm, s_conf_O=rng.uniform(0, 1, n), split=np.where(np.arange(n) % 2 == 0, "cal", "test"))
    for k in C.V3_SEEDS:
        d[f"kl_RsO__{C.V3_RS_VARIANT}__s{k}"] = sm * np.exp(rng.normal(0, 0.7, n))
        d[f"om_p_Rs__{C.V3_RS_VARIANT}__s{k}"] = rng.uniform(0, 1, n)
    return pd.DataFrame(d)


def test_strategies():
    p1, p2, ex = strategy_ids()
    ids = p1 + p2
    assert len(ids) == 15 and len(set(ids)) == 15 and ex == []
    assert len(strategy_ids(True)[2]) == 12
    assert family_of("ALL") == "ALL" and family_of("conf_O") == "conf_O"
    assert family_of("s_rs_k2") == "s_rs" and family_of("RAND_s_hybrid_k1") == "RAND_s_hybrid"
    assert family_of("s_hybrid_top100_k0") == "s_hybrid_top100"
    assert len(C.V3_METHODS) * 15 * 2 == 90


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
    df2 = df.copy()
    te = df2.split == "test"
    df2.loc[te, "s_conf_O"] = 1 - df2.loc[te, "s_conf_O"]
    _, info2 = make_selection(df2)
    assert info["conf_O"]["theta"] == info2["conf_O"]["theta"], "θ chỉ phụ thuộc F_cal"
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.95])
    th, ba = balanced_accuracy_threshold(s, np.array([0, 0, 0, 1, 1, 1], bool), np.ones(6, bool))
    assert ba == 1.0 and 0.3 < th <= 0.8
    assert np.array_equal(masks["s_hybrid_k1"], df[f"kl_RsO__{C.V3_RS_VARIANT}__s1"].to_numpy() >= info["s_hybrid_k1"]["theta"])


def test_metrics():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 3, (300, 100)), rng.normal(0, 3, (300, 100))
    y = rng.integers(0, 100, 300)
    assert np.abs(binary_kl(a, a, y)).max() == 0.0 and (binary_kl(a, b, y) >= 0).all()
    U = a.copy()
    U[np.arange(300), y] += 3.0
    need = rng.random(300) < 0.5
    leak, over = leak_overforget(a, U, y, need)
    assert leak > 0 and over == 0.0
    U2 = a.copy()
    U2[np.arange(300), y] -= 3.0
    leak2, over2 = leak_overforget(a, U2, y, need)
    assert leak2 == 0.0 and over2 > 0
    z = np.zeros((2, 100)); z[:, 3] = 80.0
    z2 = z.copy(); z2[:, 3] = 90.0
    assert (binary_kl(z, z2, np.array([3, 3])) > 0).all()
    assert np.isnan(membership_auc(np.zeros(3), np.ones(10)))
    assert membership_auc(np.zeros(20), np.ones(20)) == 1.0
    assert abs(membership_auc(rng.random(300), rng.random(300)) - 0.5) < 0.1
    # JS và activation distance
    assert js_divergence(a, a).max() == 0.0 and (js_divergence(a, b) > 0).all()
    assert (js_divergence(a, b) <= np.log(2) + 1e-9).all(), "JS <= ln 2"
    assert np.allclose(js_divergence(a, b), js_divergence(b, a))
    assert activation_distance(a, a).max() == 0.0 and (activation_distance(a, b) > 0).all()


def test_mia_efficacy():
    rng = np.random.default_rng(2)
    mem = rng.normal(0, 1, (500, 100)); mem[np.arange(500), rng.integers(0, 100, 500)] += 8     # entropy thấp
    non = rng.normal(0, 1, (500, 100)); non[np.arange(500), rng.integers(0, 100, 500)] += 3     # entropy cao hơn
    assert mia_efficacy(mem, non, mem[:100]) < 0.1, "mẫu giống thành viên: hiếm khi bị phân loại 'không thuộc train'"
    assert mia_efficacy(mem, non, non[:100]) > 0.9, "mẫu giống không thành viên: bị phân loại 'không thuộc train'"
    assert mia_efficacy(mem, non, non[:100]) == mia_efficacy(mem, non, non[:100]), "tất định"


def _fake_ex(seed=2):
    rng = np.random.default_rng(seed)
    ex = object.__new__(ExpData)
    n = 500
    ex.exp = "B"
    ex.R, ex.O, ex.R2 = (rng.normal(0, 3, (n, 100)) for _ in range(3))
    ex.y, ex.y_clean = rng.integers(0, 100, n), rng.integers(0, 100, n)
    ex.need = rng.random(n) < 0.5
    ex.test = np.arange(n) % 2 == 1
    ex.nT = 250
    ex.mia_y = rng.integers(0, 100, 500)
    ex.R_ref = None
    mem = rng.normal(0, 1, (500, 100)); mem[np.arange(500), rng.integers(0, 100, 500)] += 8
    non = rng.normal(0, 1, (500, 100)); non[np.arange(500), rng.integers(0, 100, 500)] += 3
    ex.mem, ex.non = mem, non
    none = np.zeros(n, bool)
    ex.R_ref = ex.metrics(ex.R, non, mem, 0.7, 0.9, none, ref=None)[0]
    ex.timing = dict(train_R=1000.0, train_rs={"0": 200.0, "1": 220.0, "2": 210.0}, infer_O=0.5, infer_Rs=0.5)
    return ex


def test_at_delta():
    ex = _fake_ex()
    rng = np.random.default_rng(3)
    L = rng.normal(0, 3, (4, 500, 100)).astype(np.float32)
    run = dict(test_acc=np.array([0.70, 0.699, 0.693, 0.680]), retain_acc=np.array([0.9, 0.9, 0.89, 0.85]),
               steps=np.array([0, 50, 100, 150]), train_seconds_cum=np.array([0.0, 10.0, 20.0, 30.0]),
               logits_F=L, logits_mia_test=np.stack([ex.non] * 4).astype(np.float32),
               logits_mia_retain=np.stack([ex.mem] * 4).astype(np.float32))
    sel = np.zeros(500, bool)
    sel[:100] = True
    assert at_delta(run, ex, 0.5, sel)["step"] == 100
    assert at_delta(run, ex, 1.0, sel)["step"] == 150
    assert at_delta(run, ex, 2.0, sel)["step"] == 150
    assert at_delta(run, ex, 2.5, sel) is None, "chưa đạt thì 'không đạt', không ngoại suy"
    a = at_delta(run, ex, 1.0, sel)
    assert a["kl_ps"].shape == (250,) and abs(a["test_drop"] - 2.0) < 1e-9 and abs(a["retain_drop"] - 5.0) < 1e-9
    assert a["t_unlearn"] == 30.0, "thời gian unlearn lấy tại checkpoint đạt δ"
    for k in ("ua", "ra", "ta", "mia", "avg_gap", "kl", "leak", "over", "js", "act_dist", "ua_selected", "ua_unselected",
              "ua_need", "ua_noneed", "gap_ua", "gap_ra", "gap_ta", "gap_mia", "forget_acc_clean"):
        assert k in a, k
    assert np.isclose(a["avg_gap"], np.mean([a["gap_ua"], a["gap_ra"], a["gap_ta"], a["gap_mia"]]))
    assert np.isclose(a["ua"], 1 - a["forget_acc"])
    # U = R: mọi khoảng cách tới R bằng 0 (UA, KL, JS, activation distance)
    m = ex.metrics(ex.R, ex.non, ex.mem, 0.7, 0.9, np.zeros(500, bool))[0]
    assert m["kl"] == 0 and m["js"] == 0 and m["act_dist"] == 0 and m["avg_gap"] == 0 and m["gap_ua"] == 0


def test_cost():
    ex = _fake_ex()
    assert t_select("ALL", ex) == (0.0, 0.0) and t_select("RAND_s_rs_k1", ex) == (0.0, 0.0)
    assert t_select("ORACLE", ex) == (None, None), "ORACLE không có chi phí hợp lệ"
    assert t_select("conf_O", ex) == (0.5, 0.5)
    one, three = t_select("s_rs_k1", ex)
    assert one == 220.0 + 0.5 and three == 630.0 + 3 * 0.5, (one, three)
    one, three = t_select("s_hybrid_k0", ex)
    assert one == 200.0 + 0.5 + 0.5 and three == 630.0 + 3 * 0.5 + 0.5, (one, three)


def test_criteria():
    rng = np.random.default_rng(4)
    ex = SimpleNamespace(kl0=np.full(250, 3.0), floor=np.full(250, 0.5), nT=250)
    idx = boot_idx(250, 300)
    nz = lambda m: m + rng.normal(0, 0.05, 250)                                           # noqa: E731
    stats = {"ALL": dict(kl_ps=nz(1.0), tunl_med=0.4), "ORACLE": dict(kl_ps=nz(0.8)), "conf_O": dict(kl_ps=nz(2.0)),
             "s_rs": dict(kl_ps=nz(1.2), cost1_med=0.25, tsel1_med=0.2, tunl_med=0.05),
             "RAND_s_rs": dict(kl_ps=nz(2.0)), "s_hybrid": dict(kl_ps=nz(1.9)), "RAND_s_hybrid": dict(kl_ps=nz(2.0))}
    cr = cell_criteria(stats, ex, idx, 0.10)
    r = cr["per_S"]["s_rs"]
    assert r["p1"] and r["p2"] and r["p3"] and r["passed"]        # 1.2 <= 1.0 + 0.1 x 2.5; cải thiện (2.0-1.2)/(2.0-0.8)
    assert np.isclose(r["improve"], (2.0 - 1.2) / (2.0 - 0.8), atol=0.05)
    assert r["cost_ok"] and r["beneficial"] and r["cheaper_than_all"] and cr["cell_beneficial"]
    assert not cr["per_S"]["s_hybrid"]["p3"]
    stats["s_rs"]["cost1_med"] = 0.31                              # vượt trần 0.30: P1-P3 đạt nhưng không có lợi chi phí
    r = cell_criteria(stats, ex, idx, 0.10)["per_S"]["s_rs"]
    assert r["passed"] and not r["cost_ok"] and not r["beneficial"]
    stats["s_rs"]["cost1_med"] = 0.25
    stats["conf_O"] = dict(kl_ps=nz(1.0))
    assert not cell_criteria(stats, ex, idx, 0.10)["per_S"]["s_rs"]["p1"]
    stats["ORACLE"] = dict(kl_ps=nz(2.5))
    cr = cell_criteria(stats, ex, idx, 0.10)
    assert not cr["per_S"]["s_rs"]["p3"] and cr["oracle_not_better"]
    miss = cell_criteria({"ALL": stats["ALL"]}, ex, idx, 0.10)
    assert not miss["evaluable"] and not miss["cell_pass"]
    d, lo, hi = boot_diff(np.zeros(250), np.ones(250), idx)
    assert d == -1.0 and hi < 0
    ex2 = SimpleNamespace(kl0=np.full(250, 0.4), floor=np.full(250, 0.5), nT=250)         # KL(R||O) < sàn nhiễu
    assert cell_criteria(stats, ex2, idx, 0.10)["notes"]


def test_fixed_indices():
    import run_v3
    sp = SimpleNamespace(D_r_ids=np.arange(500, 50000), F_ids=np.arange(500))
    d = tempfile.mkdtemp()
    ix = run_v3.fixed_indices(d, sp, 10000)
    assert len(ix["mia_test_idx"]) == 500 and len(ix["ta_idx"]) == 9500 and len(ix["retain_eval"]) == C.V3_RETAIN_EVAL_N
    assert np.intersect1d(ix["mia_test_idx"], ix["ta_idx"]).size == 0, "MIA-test không giao với test dùng cho TA"
    assert len(np.union1d(ix["mia_test_idx"], ix["ta_idx"])) == 10000
    assert np.isin(ix["retain_eval"], sp.D_r_ids).all() and np.isin(ix["mia_retain_idx"], sp.D_r_ids).all()
    assert np.intersect1d(ix["mia_retain_idx"], ix["retain_eval"]).size == 0
    ix2 = run_v3.fixed_indices(d, sp, 10000)
    assert all(np.array_equal(ix[k], ix2[k]) for k in ix), "cố định giữa các lần chạy"


def test_budget():
    import time
    import run_v3
    b = run_v3.Budget(None)
    b.before("x")                                            # không giới hạn: không bao giờ dừng
    b = run_v3.Budget(1.0 / 3600)                            # ngân sách 1 giây
    b.after("train_main", 10.0)
    try:
        b.before("train_main")
    except run_v3.OutOfTime:
        pass
    else:
        raise AssertionError("phải dừng khi ước tính vượt ngân sách")
    b.before("never_seen")                                   # loại run chưa từng đo: chưa có ước tính
    time.sleep(0)


NO_GPU_TESTS = [test_strategies, test_selection, test_metrics, test_mia_efficacy, test_at_delta, test_cost,
                test_criteria, test_fixed_indices, test_budget]


def test_unlearn_methods(device):
    import torch
    from src.data import GPUData
    from src.model import ResNet18
    from src.unlearn import eval_model, load_model, run_unlearn, salun_mask
    rng = np.random.default_rng(0)
    n = 1500
    imgs = rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8)
    labels = rng.integers(0, 100, n)
    split = SimpleNamespace(train_label=labels, F_ids=np.arange(0, 40), split=(np.arange(40) % 2).astype(np.int8),
                            group=np.zeros(40, np.int8), D_r_ids=np.arange(40, n))
    data = GPUData(imgs, imgs[:400], rng.integers(0, 100, 400), split, device, mean=C.V2_MEAN, std=C.V2_STD, num_classes=100)
    tmp = tempfile.mkdtemp()
    O_path = os.path.join(tmp, "O.pt")
    torch.manual_seed(0)
    torch.save(ResNet18(num_classes=100, width=C.MODEL_WIDTH).state_dict(), O_path)
    T = lambda a: torch.as_tensor(a, device=device)                                       # noqa: E731
    ctx = SimpleNamespace(data=data, split=split, device=device, smoke=False, O_path=O_path,
                          retain_ids_t=T(split.D_r_ids), retain_eval_ids_t=T(np.arange(40, 240)),
                          ta_idx_t=T(np.arange(0, 300)), mia_test_idx_t=T(np.arange(300, 400)),
                          mia_retain_idx_t=T(np.arange(240, 340)))
    mask = np.zeros(40, bool)
    mask[:12] = True
    ref = eval_model(load_model(O_path, device), ctx)
    assert ref["logits_mia_test"].shape == (100, 100) and ref["logits_mia_retain"].shape == (100, 100)
    for method in C.V3_METHODS:
        hp = dict(C.V3_HPARAMS[method])
        r = run_unlearn(method, hp, ctx, mask, 0, steps=3, every=1)
        assert r["logits_F"].shape == (4, 40, 100) and len(r["steps"]) == 4 and r["steps"][0] == 0
        assert r["logits_mia_test"].shape == (4, 100, 100) and r["logits_mia_retain"].shape == (4, 100, 100)
        assert np.allclose(r["logits_F"][0], ref["logits_F"], atol=1e-4), "checkpoint 0 phải là O"
        assert np.isfinite(r["logits_F"]).all()
        assert not np.allclose(r["logits_F"][-1], r["logits_F"][0]), f"{method}: model phải thay đổi"
        tc = r["train_seconds_cum"]
        assert len(tc) == 4 and (np.diff(tc) >= 0).all() and tc[-1] > 0, "thời gian train tích lũy không giảm"
        assert tc[-1] <= r["seconds"] + 1e-6
        if method == "salun":
            assert r["extra"]["unmasked_params_changed"] == 0, "chỉ trọng số trong mặt nạ được đổi"
            assert abs(r["extra"]["mask_kept_fraction"] - hp["ratio"]) < 0.01
    r = run_unlearn("neggrad", {**C.V3_HPARAMS["neggrad"], "lr": 5.0}, ctx, mask, 0, steps=40, every=1)
    assert r["stop_reason"] in ("retain_drop", "nan", "max_steps")
    m = load_model(O_path, device)
    _, kept = salun_mask(m, ctx, T(np.arange(12)), T(labels[:12]), 0.3)
    assert abs(kept - 0.3) < 0.01


def run_all(device=None):
    for fn in NO_GPU_TESTS:
        fn()
        print(f"  PASS {fn.__name__}")
    if device is not None:
        test_unlearn_methods(device)
        print("  PASS test_unlearn_methods")
    print("tests v3: tất cả pass")


def check_outputs(root, datasets=("A", "B")):
    """Sau một lần chạy: đủ file và đủ 90 run (15 chiến lược x 3 phương pháp x 2 dataset)."""
    from src.evaluate_v3 import run_done
    for ds in datasets:
        d = os.path.join(root, ds)
        for f in ("selection.npz", "selection.json", "reference.npz", "retain_eval.npy", "mia_test_idx.npy",
                  "mia_retain_idx.npy", "scores.csv", "timing_ref.json", f"split_{ds}.npz"):
            assert os.path.exists(os.path.join(d, f)), f"[{ds}] thiếu {f}"
        for step in ("split", "main", "rs", "scores", "unlearn_neggrad", "unlearn_scrub", "unlearn_salun"):
            assert os.path.exists(os.path.join(d, f"DONE_{step}")), f"[{ds}] thiếu DONE_{step}"
        for method in C.V3_METHODS:
            for sid in sum(strategy_ids(), []):
                assert run_done(root, ds, method, sid), f"[{ds}/{method}] thiếu {sid}"
                z = np.load(os.path.join(d, "unlearn", method, sid, "ckpts.npz"))
                assert z["logits_F"].shape[1:] == (500, 100) and z["logits_mia_test"].shape[1:] == (500, 100)
                assert len(z["steps"]) == len(z["test_acc"]) == len(z["train_seconds_cum"])
    for f in ("summary.md", "report.md", "report_table.csv", "criteria_v3.csv", "timing.csv", "hparams.json"):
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
