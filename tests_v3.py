"""Kiểm tra bắt buộc của v3 (docs/SETUP_v3.md). run_v3.py gọi run_all() ở đầu mỗi lần chạy.

    python tests_v3.py --no-gpu     # phần không cần torch/GPU (chạy trước khi push)
    python tests_v3.py              # thêm kiểm tra các phương pháp unlearn trên dữ liệu nhỏ
"""
import json
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config as C                                                           # noqa: E402
from src.evaluate_v3 import (Boot, ExpData, at_milestone, best_le, boot_diff, cell_criteria, ckpt_index, family_stats,  # noqa: E402
                             gap_series, interp_value, invalid_runs, paired_diffs, run_series, t_select, tune_drop)
from src.schedule_v3 import ckpt_schedule, frac_key, milestone_steps, round_up, t_max_steps  # noqa: E402
from src.metrics_v3 import (activation_distance, binary_kl, js_divergence, leak_overforget,   # noqa: E402
                            membership_auc, mia_efficacy)
from src.select_v3 import balanced_accuracy_threshold, family_of, make_selection, seed_of, strategy_ids  # noqa: E402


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
    import inspect
    from src import select_v3
    p1, p2, p3 = strategy_ids()
    ids = p1 + p2
    fams = {family_of(x) for x in ids}
    # ORACLE và RAND đang tắt bằng ### : mỗi ô 12 run (ALL, s_rs, s_hybrid, conf_O x 3 seed), 72 run tổng
    assert fams == {"ALL", "s_rs", "s_hybrid", "conf_O"} and len(ids) == 12 and len(set(ids)) == 12, fams
    assert p1 == [f"ALL_k{k}" for k in C.V3_SEEDS] and p3 == [], "không còn pha seed phụ: mọi chiến lược chạy 3 seed ngay từ đầu (mục 5)"
    assert len(C.V3_METHODS) * len(ids) * 2 == 72
    # bỏ ### thì ORACLE và RAND quay lại: 21 run mỗi ô, 126 run tổng
    src = inspect.getsource(select_v3.strategy_ids)
    assert src.count("###") == 2 and "ORACLE" in src and "RAND_" in src
    ns = dict(C=C, parse_extras=select_v3.parse_extras)
    exec(src.replace("### ", ""), ns)
    full = sum(ns["strategy_ids"](), [])
    assert len(full) == 21 and len(set(full)) == 21 and {f"{f}_k{k}" for f in ("ALL", "ORACLE", "conf_O") for k in C.V3_SEEDS} <= set(full)
    assert len(C.V3_METHODS) * len(full) * 2 == 126, "126 run của bước 2 khi bật lại ORACLE và RAND"
    assert len(strategy_ids(True)[2]) == 12 and len(strategy_ids(("same_epoch",))[2]) == 3
    assert len(strategy_ids(("topm", "same_epoch"))[2]) == 15
    assert family_of("ALL_k1") == "ALL" and family_of("conf_O_k2") == "conf_O" and family_of("ORACLE_k0") == "ORACLE"
    assert family_of("s_rs_k2") == "s_rs" and family_of("RAND_s_hybrid_k1") == "RAND_s_hybrid"
    assert family_of("s_hybrid_top100_k0") == "s_hybrid_top100" and family_of("ALL_ep_k1") == "ALL_ep"
    assert seed_of("ALL_k0") == 0 and seed_of("ALL_k2") == 2 and seed_of("s_rs_k1") == 1 and seed_of("ALL_ep_k2") == 2


def test_selection():
    df = _df()
    masks, info = make_selection(df)
    assert set(strategy_ids()[0] + strategy_ids()[1] + strategy_ids()[2]) <= set(masks)
    assert all(f"ORACLE_k{k}" in masks and f"RAND_{S}_k{k}" in masks for k in C.V3_SEEDS for S in ("s_rs", "s_hybrid")), \
        "tập của ORACLE và RAND vẫn được tính sẵn để bật lại không cần tính lại"
    assert np.array_equal(masks["ALL_k1"], masks["ALL_k0"]) and np.array_equal(masks["conf_O_k2"], masks["conf_O_k0"])
    assert np.array_equal(masks["ORACLE_k2"], masks["ORACLE_k0"]), "tập chọn giống nhau giữa các seed unlearn"
    assert masks["ALL_k0"].all() and len(masks["ALL_k0"]) == 500
    assert (masks["ORACLE_k0"] == (df.s_main.to_numpy() >= 0.5)).all()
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
    assert info["conf_O_k0"]["theta"] == info2["conf_O_k0"]["theta"], "θ chỉ phụ thuộc F_cal"
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.95])
    th, ba = balanced_accuracy_threshold(s, np.array([0, 0, 0, 1, 1, 1], bool), np.ones(6, bool))
    assert ba == 1.0 and 0.3 < th <= 0.8
    assert np.array_equal(masks["s_hybrid_k1"], df[f"kl_RsO__{C.V3_RS_VARIANT}__s1"].to_numpy() >= info["s_hybrid_k1"]["theta"])
    # biến thể cùng số epoch: ALL với số bước nhân |F| / |U(s_hybrid)|
    m3, i3 = make_selection(df, ("same_epoch",))
    for k in C.V3_SEEDS:
        n_u = int(m3[f"s_hybrid_k{k}"].sum())
        assert m3[f"ALL_ep_k{k}"].all() and abs(i3[f"ALL_ep_k{k}"]["step_scale"] - 500 / n_u) < 1e-12
    assert all(np.array_equal(masks[k], m3[k]) for k in masks), "thêm biến thể phụ không đổi các tập khác"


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
    ex.ua_ps_R, ex.mia_ps_R = ex.per_sample(ex.R, non, mem)
    ex.timing = dict(train_R=1000.0, train_rs={"0": 200.0, "1": 220.0, "2": 210.0}, infer_O=0.5, infer_Rs=0.5)
    return ex


def _fake_run(ex, T=10, stop_early=False, with_tune=True, seed=3):
    """Run giả với các mốc của T* = T: bước 0, 5, 10, 15 (0.25 T* = 5 ... 1.5 T* = 15)."""
    rng = np.random.default_rng(seed)
    steps = np.array([0, 5, 10] if stop_early else [0, 5, 10, 15])
    k = len(steps)
    run = dict(test_acc=np.array([0.70, 0.699, 0.693, 0.680])[:k], retain_acc=np.array([0.9, 0.9, 0.89, 0.85])[:k],
               steps=steps, train_seconds_cum=np.array([0.0, 10.0, 20.0, 30.0])[:k],
               logits_F=rng.normal(0, 3, (k, 500, 100)).astype(np.float32),
               logits_mia_test=np.stack([ex.non] * k).astype(np.float32),
               logits_mia_retain=np.stack([ex.mem] * k).astype(np.float32),
               log=dict(milestones=milestone_steps(T), t_star=T, hp=dict(lr=1e-4, momentum=0.9, weight_decay=5e-4, clip_norm=1.0,
                                                                       bn_mode="eval", ratio=0.5), stop_reason="max_steps"))
    if with_tune:
        run["tune_test_acc"] = np.array([0.60, 0.598, 0.585, 0.560])[:k]
    return run


def test_milestones():
    ex = _fake_ex()
    run = _fake_run(ex)
    sel = np.zeros(500, bool)
    sel[:100] = True
    assert [ckpt_index(run, frac_key(f)) for f in C.V3_MILESTONES] == [1, 1, 2, 2, 3], "0.25 và 0.5 T* cùng làm tròn lên 5"
    a = at_milestone(run, ex, "1.0", sel)
    assert a["step"] == 10 and a["kl_ps"].shape == (250,) and a["ua_ps"].shape == (250,) and a["mia_ps"].shape == (250,)
    assert at_milestone(run, ex, "1.5", sel)["step"] == 15
    assert abs(a["test_drop"] - 0.7 * 100 + 0.693 * 100) < 1e-9 and abs(a["retain_drop"] - 1.0) < 1e-9
    assert abs(a["ta_drop_tune"] - (0.60 - 0.585) * 100) < 1e-9, "TA drop đo trên tune_test_idx"
    assert a["t_unlearn"] == 20.0, "thời gian unlearn lấy tại checkpoint của mốc"
    short = _fake_run(ex, stop_early=True)
    assert at_milestone(short, ex, "1.5", sel) is None, "run dừng trước mốc: không đạt, không ngoại suy"
    assert at_milestone(short, ex, "1.0", sel)["step"] == 10
    old = _fake_run(ex)
    old["log"].pop("milestones")
    assert at_milestone(old, ex, "1.0", sel) is None, "run cũ không có mốc: không đánh giá"
    for k in ("ua", "ra", "ta", "mia", "avg_gap", "kl", "leak", "over", "js", "act_dist", "ua_selected", "ua_unselected",
              "ua_need", "ua_noneed", "gap_ua", "gap_ra", "gap_ta", "gap_mia", "forget_acc_clean"):
        assert k in a, k
    assert np.isclose(a["avg_gap"], np.mean([a["gap_ua"], a["gap_ra"], a["gap_ta"], a["gap_mia"]]))
    assert np.isclose(a["ua"], 1 - a["forget_acc"])
    # U = R: mọi khoảng cách tới R bằng 0 (UA, KL, JS, activation distance)
    m = ex.metrics(ex.R, ex.non, ex.mem, 0.7, 0.9, np.zeros(500, bool))[0]
    assert m["kl"] == 0 and m["js"] == 0 and m["act_dist"] == 0 and m["avg_gap"] == 0 and m["gap_ua"] == 0
    # không có TA trên tune_test: dùng TA báo cáo
    nt = _fake_run(ex, with_tune=False)
    assert np.allclose(tune_drop(nt), (nt["test_acc"][0] - nt["test_acc"]) * 100)


def test_family_stats_and_series():
    ex = _fake_ex()
    sel = np.zeros(500, bool)
    sel[:100] = True
    ex.masks = {f"s_rs_k{k}": sel for k in range(3)}
    ex.logits, ex.mia_test, ex.mia_ret = {"R": ex.R}, {"R": ex.non}, {"R": ex.mem}
    ex.masks.update({f"s_rs_k{k}": sel for k in range(3)})
    runs = {f"s_rs_k{k}": dict(log=_fake_run(ex, seed=10 + k)["log"], ms={}, series=None) for k in range(3)}
    for k in range(3):
        r = _fake_run(ex, seed=10 + k)
        runs[f"s_rs_k{k}"]["ms"] = {key: at_milestone(r, ex, key, sel) for key in ("0.25", "0.5", "0.75", "1.0", "1.5")}
        runs[f"s_rs_k{k}"]["series"] = run_series(r, ex, sel)
    st = family_stats(runs, "s_rs", "1.0", ex, "salun")
    assert st["n_reached"] == 3 and st["seeds"] == [0, 1, 2] and st["kl_ps"].shape == (3, 250)
    assert st["cfg"]["seed_rs"] == "0,1,2" and st["cfg"]["seed_unlearn"] == "0,1,2" and st["cfg"]["t_star"] == 10
    assert st["cfg"]["steps"] == 10 and st["cfg"]["ratio_or_alpha"] == 0.5 and st["cfg"]["lr"] == 1e-4
    assert "kl_std" in st and "avg_gap_std" in st and st["kl_min"] <= st["kl"] <= st["kl_max"]
    assert np.isclose(st["kl"], st["kl_ps"].mean())
    # Avg Gap bootstrap ở dòng 0 phải trùng Avg Gap tính trực tiếp (trung bình qua seed)
    boot = Boot(250, 50)
    g = gap_series(dict(ua_ps=st["ua_ps"], mia_ps=st["mia_ps"], gap_ra_seeds=st["gap_ra_seeds"], gap_ta_seeds=st["gap_ta_seeds"]), ex, boot)
    assert g.shape == (51,) and np.isclose(g[0], st["avg_gap"]), (g[0], st["avg_gap"])
    # nội suy theo TA drop và 'best <= delta'
    S = runs["s_rs_k0"]["series"]
    assert S["drop"][0] == 0 and S["step"][-1] == 15 and np.isfinite(S["kl"]).all()
    S2 = dict(drop=np.array([0.0, 1.0, 3.0]), kl=np.array([10.0, 6.0, 2.0]))
    assert interp_value(S2, "kl", 2.0) == 4.0 and interp_value(S2, "kl", 1.0) == 6.0
    assert np.isnan(interp_value(S2, "kl", 3.5)), "chưa tới delta: NaN, không ngoại suy"
    assert best_le(S2, "kl", 2.0) == 6.0 and best_le(S2, "kl", 0.5) == 10.0
    assert paired_diffs(st, st, ex, boot)[0][0] == 0.0


def test_cost():
    ex = _fake_ex()
    assert t_select("ALL_k0", ex) == (0.0, 0.0) and t_select("RAND_s_rs_k1", ex) == (0.0, 0.0)
    assert t_select("ORACLE_k1", ex) == (None, None), "ORACLE không có chi phí hợp lệ"
    assert t_select("conf_O_k0", ex) == (0.5, 0.5) and t_select("conf_O_k2", ex) == (0.5, 0.5)
    assert t_select("ALL_ep_k1", ex) == (0.0, 0.0)
    one, three = t_select("s_rs_k1", ex)
    assert one == 220.0 + 0.5 and three == 630.0 + 3 * 0.5, (one, three)
    one, three = t_select("s_hybrid_k0", ex)
    assert one == 200.0 + 0.5 + 0.5 and three == 630.0 + 3 * 0.5 + 0.5, (one, three)


def _fstat(rng, kl, ua, mia, gap_ra=0.02, gap_ta=0.02, seeds=(0, 1, 2), n=250, **extra):
    """Thống kê họ chiến lược giả: mảng theo seed (K, n) với trung bình cho trước."""
    K = len(seeds)
    nz = lambda m: np.clip(m + rng.normal(0, 0.05, (K, n)), 0, None)                      # noqa: E731
    st = dict(family="x", seeds=list(seeds), kl_ps=nz(kl), ua_ps=np.clip(nz(ua), 0, 1), mia_ps=np.clip(nz(mia), 0, 1),
              gap_ra_seeds=np.full(K, gap_ra), gap_ta_seeds=np.full(K, gap_ta))
    st["kl"] = float(st["kl_ps"].mean())
    st.update(extra)
    return st


def test_criteria():
    rng = np.random.default_rng(4)
    ex = SimpleNamespace(kl0=np.full(250, 3.0), floor=np.full(250, 0.5), nT=250,
                         ua_ps_R=(rng.random(250) < 0.6).astype(float), mia_ps_R=(rng.random(250) < 0.6).astype(float))
    boot = Boot(250, 300)
    stats = {"ALL": _fstat(rng, 1.5, 0.2, 0.2, gap_ra=0.06, gap_ta=0.06, tunl_med=0.4),
             "ORACLE": _fstat(rng, 0.8, 0.5, 0.5),
             "conf_O": _fstat(rng, 2.0, 0.15, 0.15, gap_ra=0.05, gap_ta=0.05),
             "s_rs": _fstat(rng, 1.2, 0.5, 0.5, cost1_med=0.25, cost3_med=0.6, tsel1_med=0.2, tunl_med=0.05),
             "RAND_s_rs": _fstat(rng, 2.0, 0.2, 0.2, gap_ra=0.05, gap_ta=0.05),
             "s_hybrid": _fstat(rng, 1.9, 0.2, 0.2, gap_ra=0.06, gap_ta=0.06, cost1_med=0.25),
             "RAND_s_hybrid": _fstat(rng, 2.0, 0.2, 0.2, gap_ra=0.05, gap_ta=0.05)}
    cr = cell_criteria(stats, ex, boot)
    r = cr["per_S"]["s_rs"]
    assert r["p1"] and r["p2"] and r["p3"] and r["passed"] and r["n_seeds"] == 3     # KL và Avg Gap đều hơn ALL và RAND
    assert r["g_all"][2] < 0 and r["d_all"][2] < 0, "CI của cả KL lẫn Avg Gap không chứa 0"
    assert np.isclose(r["improve"], (2.0 - 1.2) / (2.0 - 0.8), atol=0.05)
    assert r["cost_ok"] and r["beneficial"] and cr["cell_beneficial"] and r["p4_better_than_conf"]
    assert not cr["per_S"]["s_hybrid"]["p1"]
    # KL hơn ALL nhưng Avg Gap kém ALL: P1 không đạt (phải cả hai)
    st2 = dict(stats)
    st2["s_rs"] = _fstat(rng, 1.2, 0.2, 0.2, gap_ra=0.2, gap_ta=0.2, cost1_med=0.25, tsel1_med=0.2, tunl_med=0.05)
    r2 = cell_criteria(st2, ex, boot)["per_S"]["s_rs"]
    assert r2["d_all"][2] < 0 and not r2["g_all"][2] < 0 and not r2["p1"], "KL thấp hơn nhưng Avg Gap không thấp hơn ALL"
    stats["s_rs"]["cost1_med"] = 0.31                              # vượt trần 0.30: P3 không đạt
    r = cell_criteria(stats, ex, boot)["per_S"]["s_rs"]
    assert not r["p3"] and not r["passed"] and not r["beneficial"]
    stats["s_rs"]["cost1_med"] = 0.25
    stats["ALL"] = _fstat(rng, 1.0, 0.45, 0.45, tunl_med=0.4)
    assert not cell_criteria(stats, ex, boot)["per_S"]["s_rs"]["p1"], "ALL tốt hơn S: P1 không đạt"
    stats["ORACLE"] = _fstat(rng, 2.5, 0.5, 0.5)
    cr = cell_criteria(stats, ex, boot)
    assert cr["oracle_not_better"]
    miss = cell_criteria({"ALL": stats["ALL"]}, ex, boot)
    assert not miss["evaluable"] and not miss["cell_pass"]
    # ghép cặp theo seed: chỉ dùng seed chung
    sub = dict(stats)
    sub["ALL"] = _fstat(rng, 3.0, 0.2, 0.2, seeds=(0, 1))
    r = cell_criteria(sub, ex, boot)["per_S"]["s_rs"]
    assert r["n_seeds"] == 2
    d, lo, hi = boot_diff(np.zeros((3, 250)), np.ones((3, 250)), boot)
    assert d == -1.0 and hi < 0
    assert boot_diff(np.zeros(250), np.ones(250), boot)[0] == -1.0, "mảng 1 chiều = một seed"
    # RAND và ORACLE đang tắt: P2 không đánh giá, ô đạt chỉ cần P1 và P3
    nr = {k: v for k, v in stats.items() if k not in ("ORACLE", "RAND_s_rs", "RAND_s_hybrid")}
    stats["s_rs"]["cost1_med"] = 0.25
    stats["ALL"] = _fstat(rng, 1.5, 0.2, 0.2, gap_ra=0.06, gap_ta=0.06, tunl_med=0.4)
    nr["ALL"] = stats["ALL"]
    cr = cell_criteria(nr, ex, boot)
    r = cr["per_S"]["s_rs"]
    assert r["evaluable"] and r["p2"] is None and r["p1"] and r["p3"] and r["passed"] and cr["cell_pass"]
    assert cr["p2_not_evaluated"] and not cr["oracle_not_better"] and np.isnan(r["improve"]) and "d_rand" not in r
    assert not cr["per_S"]["s_hybrid"]["passed"], "s_hybrid không hơn ALL nên không đạt dù P2 không đánh giá"
    nr["ALL"] = _fstat(rng, 1.0, 0.45, 0.45, tunl_med=0.4)
    assert not cell_criteria(nr, ex, boot)["per_S"]["s_rs"]["passed"], "thiếu RAND không làm P1 dễ hơn"
    ex2 = SimpleNamespace(kl0=np.full(250, 0.4), floor=np.full(250, 0.5), nT=250, ua_ps_R=ex.ua_ps_R, mia_ps_R=ex.mia_ps_R)   # KL(R||O) < sàn nhiễu
    assert cell_criteria(stats, ex2, boot)["notes"]


def test_fixed_indices():
    import run_v3
    sp = SimpleNamespace(D_r_ids=np.arange(500, 50000), F_ids=np.arange(500))
    d = tempfile.mkdtemp()
    ix = run_v3.fixed_indices(d, sp, 10000)
    assert len(ix["mia_test_idx"]) == 500 and len(ix["ta_idx"]) == 7500 and len(ix["tune_test_idx"]) == 2000
    assert len(ix["retain_eval"]) == C.V3_RETAIN_EVAL_N and len(ix["tune_retain_idx"]) == C.V3_TUNE_RETAIN_N
    assert len(ix["mia_retain_idx"]) == C.V3_MIA_N
    assert np.intersect1d(ix["mia_test_idx"], ix["ta_idx"]).size == 0, "MIA-test không giao với test dùng cho TA"
    assert np.intersect1d(ix["tune_test_idx"], ix["ta_idx"]).size == 0, "tune_test không giao với test dùng cho TA"
    assert np.intersect1d(ix["tune_test_idx"], ix["mia_test_idx"]).size == 0
    assert len(np.union1d(ix["tune_test_idx"], np.union1d(ix["mia_test_idx"], ix["ta_idx"]))) == 10000
    assert np.isin(ix["retain_eval"], sp.D_r_ids).all() and np.isin(ix["mia_retain_idx"], sp.D_r_ids).all()
    assert np.isin(ix["tune_retain_idx"], sp.D_r_ids).all()
    assert np.intersect1d(ix["mia_retain_idx"], ix["retain_eval"]).size == 0
    assert np.intersect1d(ix["tune_retain_idx"], ix["retain_eval"]).size == 0
    assert np.intersect1d(ix["tune_retain_idx"], ix["mia_retain_idx"]).size == 0
    ix2 = run_v3.fixed_indices(d, sp, 10000)
    assert all(np.array_equal(ix[k], ix2[k]) for k in ix), "cố định giữa các lần chạy"


def test_budget():
    import run_v3
    b = run_v3.Budget(None)
    b.before("x")                                            # không giới hạn: không bao giờ dừng
    assert b.remaining() == float("inf")
    b = run_v3.Budget(0.4)                                   # còn 24 phút < 30 phút: không bắt đầu bước mới
    try:
        b.before("train_main")
    except run_v3.OutOfTime:
        pass
    else:
        raise AssertionError("còn dưới 30 phút phải dừng")
    b = run_v3.Budget(12.0)
    b.before("never_seen")                                   # còn nhiều, chưa có ước tính: chạy
    b.after("train_main", 12 * 3600)
    try:
        b.before("train_main")
    except run_v3.OutOfTime:
        pass
    else:
        raise AssertionError("ước tính vượt phần còn lại phải dừng")


def test_schedule_and_steps():
    from src.unlearn import ckpt_schedule as cs_unlearn, distill_kl, total_steps_of
    assert cs_unlearn is ckpt_schedule
    s = ckpt_schedule(10000)
    assert len(s) == C.V3_MAX_CKPT == 60
    assert s[:10] == list(range(1, 11)), "mỗi 1 bước trong 10 bước đầu"
    assert s[10:12] == [15, 20] and 100 in s and s[s.index(100) + 1] == 125, "mỗi 5 bước tới 100, sau đó mỗi 25"
    assert all(b > a for a, b in zip(s, s[1:])) and s[-1] == 100 + 25 * (60 - 28)
    assert ckpt_schedule(12) == list(range(1, 11)), "không vượt tổng số bước"
    assert ckpt_schedule(100)[-1] == 100 and len(ckpt_schedule(100)) == 28
    assert total_steps_of("neggrad", dict(max_steps=300)) == 300 and total_steps_of("salun", dict(max_steps=100)) == 100
    assert total_steps_of("scrub", dict(max_iters=300)) == 600
    # mục 5: mốc theo T*, làm tròn lên bội của 5, bắt buộc nằm trong lịch
    assert round_up(18.75) == 20 and round_up(75.0000000001) == 75 and round_up(112.5) == 115 and round_up(76) == 80
    assert milestone_steps(75) == {"0.25": 20, "0.5": 40, "0.75": 60, "1.0": 75, "1.5": 115}
    assert milestone_steps(350)["1.5"] == 525 and milestone_steps(95)["1.0"] == 95 and t_max_steps(75) == 115
    assert milestone_steps(75, 2.0)["1.0"] == 150, "biến thể cùng số epoch nhân số bước"
    for T in (3, 75, 95, 350, 900):
        ms = milestone_steps(T)
        tot = max(ms.values())
        sc = ckpt_schedule(tot, must_include=ms.values())
        assert set(ms.values()) <= set(sc) and sc[-1] == tot and sc == sorted(set(sc)), T
        assert len(sc) <= C.V3_MAX_CKPT, (T, len(sc))
    assert ckpt_schedule(525, must_include=[525])[-1] == 525 and len(ckpt_schedule(525, must_include=[525])) == len(ckpt_schedule(525))
    import torch
    t = torch.zeros(4, 100)
    t[:, 0] = 1000.0                                          # xác suất teacher gần như one-hot: có phần tử 0 chính xác
    st = torch.randn(4, 100)
    v = distill_kl(st, t, 4.0)
    assert torch.isfinite(v) and v >= 0, "KL qua log_softmax, không log(0)"


def test_tune_helpers():
    from src.tune_v3 import SPACE, boundary_hits, build_hp, extend_bounds, sample_params

    class Fake:                                               # trial giả: lấy giá trị giữa/đầu danh sách
        def suggest_float(self, name, lo, hi, log=False):
            assert log and lo < hi
            return (lo * hi) ** 0.5
        def suggest_categorical(self, name, choices):          # noqa: E301
            return choices[-1]
    for m, keys in (("neggrad", {"bn_mode", "lr", "momentum", "weight_decay", "clip_norm", "forget_bs", "max_steps"}),
                    ("scrub", {"bn_mode", "lr", "momentum", "weight_decay", "T", "alpha", "gamma", "clip_norm", "max_iters", "forget_bs", "retain_bs"}),
                    ("salun", {"bn_mode", "lr", "momentum", "weight_decay", "ratio", "clip_norm", "forget_bs", "retain_bs", "max_steps"})):
        hp = build_hp(m, sample_params(m, Fake(), SPACE))
        assert set(hp) == keys, (m, set(hp) ^ keys)
    assert SPACE["neggrad"]["lr"] == (1e-6, 1e-3) and SPACE["scrub"]["lr"] == (1e-5, 1e-3) and SPACE["salun"]["lr"] == (1e-6, 1e-3)
    assert SPACE["neggrad"]["clip_norm"] == (0.05, 5.0) and SPACE["salun"]["clip_norm"] == (0.1, 10.0)
    assert boundary_hits("neggrad", dict(lr=1.0001e-6, clip_norm=1.0), SPACE) == {"lr": "low"}
    assert boundary_hits("neggrad", dict(lr=9.9e-4, clip_norm=4.95), SPACE) == {"lr": "high", "clip_norm": "high"}
    assert boundary_hits("salun", dict(lr=1e-4, clip_norm=1.0), SPACE) == {}
    nb = extend_bounds(SPACE, "neggrad", {"lr": "low", "clip_norm": "high"})
    assert nb["neggrad"]["lr"] == (1e-7, 1e-3) and nb["neggrad"]["clip_norm"] == (0.05, 50.0)
    assert SPACE["neggrad"]["lr"] == (1e-6, 1e-3), "không sửa tại chỗ"
    assert C.V3_OPTUNA == dict(neggrad=dict(n=300, minutes=60), scrub=dict(n=200, minutes=90), salun=dict(n=300, minutes=90))


def test_invalid_runs():
    import json
    root = tempfile.mkdtemp()

    def mk(sid, stop, n_ckpt):
        d = os.path.join(root, "A", "unlearn", "neggrad", sid)
        os.makedirs(d)
        open(os.path.join(d, "DONE"), "w").close()
        json.dump(dict(stop_reason=stop, n_ckpt=n_ckpt), open(os.path.join(d, "log.json"), "w"))
    mk("ALL_k0", "max_steps", 20)
    mk("conf_O_k0", "nan", 12)                                # NaN nhưng có checkpoint hữu hạn: vẫn INVALID
    mk("s_rs_k0", "max_steps", 0)                             # 0 checkpoint: INVALID
    mk("s_rs_k1", "max_steps", 30)
    assert invalid_runs(root, "A", "neggrad") == (2, 4)
    assert invalid_runs(root, "B", "neggrad") == (0, 0)


def test_t_star():
    import json
    import run_v3
    from src.tune_v3 import derive_t_star, t_star_of
    assert t_star_of([70, 75, 95]) == 75 and t_star_of([0, 0, 5]) == 0, "T* = trung vị best_step trên 3 seed"
    r = dict(hp=dict(a=1), rerun_table=[dict(hp=dict(a=2), best_steps=[1, 1, 1]), dict(hp=dict(a=1), best_steps=[300, 350, 400])])
    assert derive_t_star(r) == 350 and derive_t_star(dict(t_star=95)) == 95 and derive_t_star(dict(hp={}, rerun_table=[])) is None
    d = tempfile.mkdtemp()
    hp = {m: {} for m in C.V3_METHODS}
    json.dump(dict(hp=hp, frozen=True, p2_margin=0.1, deltas=[1]), open(os.path.join(d, "hparams.json"), "w"))
    for m, st in zip(C.V3_METHODS, ([70, 75, 80], [300, 350, 400], [90, 95, 100])):
        json.dump(dict(hp=hp[m], best_steps=st), open(os.path.join(d, f"tune_result_{m}.json"), "w"))
    _, ts = run_v3.load_frozen(d, os.path.join(d, "hparams.json"))
    assert ts == dict(neggrad=75, scrub=350, salun=95), ts
    j = json.load(open(os.path.join(d, "hparams.json")))
    assert j["t_star"] == ts and "p2_margin" not in j and "deltas" not in j, "T* được ghi vào hparams.json trước khi chạy chiến lược nào"
    assert run_v3.load_frozen(d, os.path.join(d, "hparams.json"))[1] == ts, "lần sau đọc thẳng từ hparams.json"
    os.remove(os.path.join(d, "tune_result_salun.json"))
    j2 = dict(hp=hp, frozen=True)
    json.dump(j2, open(os.path.join(d, "hparams.json"), "w"))
    try:
        run_v3.load_frozen(d, os.path.join(d, "hparams.json"))
    except SystemExit:
        pass
    else:
        raise AssertionError("không suy được T* thì phải dừng")
    # kế hoạch bước của một run
    json.dump({"ALL_ep_k0": dict(step_scale=2.0), "ALL_k0": {}}, open(os.path.join(d, "selection.json"), "w"))
    env, ctx = SimpleNamespace(t_star=dict(neggrad=75, scrub=350, salun=95), dev_steps=None), SimpleNamespace(dir=d)
    hp_run, t, ms, total, sched, scale = run_v3.run_plan(env, ctx, "scrub", "ALL_k0", dict(max_iters=300))
    assert t == 350 and total == 525 == ms["1.5"] and scale == 1.0 and hp_run["max_iters"] == 300 and set(ms.values()) <= set(sched)
    hp_run, t, ms, total, sched, scale = run_v3.run_plan(env, ctx, "scrub", "ALL_ep_k0", dict(max_iters=300))
    assert scale == 2.0 and hp_run["max_iters"] == 600 and ms["1.0"] == 700 and total == 1050 and set(ms.values()) <= set(sched)
    hp_run, *_ = run_v3.run_plan(env, ctx, "neggrad", "ALL_ep_k0", dict(max_steps=100))
    assert hp_run == dict(max_steps=100)
    env.dev_steps = 20
    assert run_v3.run_plan(env, ctx, "salun", "ALL_k0", dict(max_steps=100))[3] == 20, "DEV giới hạn số bước"
    # spec 3d: hparams_v3_frozen.json (hp + T_star) được nạp, không chạy Optuna
    d2 = tempfile.mkdtemp()
    fz = os.path.join(d2, "hparams_v3_frozen.json")
    json.dump(dict(hp={"neggrad": {"lr": 1e-4}, "scrub": {"max_iters": 400}, "salun": {"ratio": 0.5}},
                   T_star=dict(neggrad=75, scrub=750, salun=95)), open(fz, "w"))
    out2 = os.path.join(d2, "out")
    run_v3.install_frozen_file(fz, out2)
    _, ts2 = run_v3.load_frozen(out2, os.path.join(out2, "hparams.json"))
    assert ts2 == dict(neggrad=75, scrub=750, salun=95)
    json.dump(dict(hp={"neggrad": {}}, T_star=dict(neggrad=75)), open(fz, "w"))
    try:
        run_v3.install_frozen_file(fz, os.path.join(d2, "out_bad"))
    except SystemExit:
        pass
    else:
        raise AssertionError("file thiếu phương pháp thì phải dừng")
    # SCRUB: nâng max_iters để chạm được 1.5 T* (T* = 750 -> 1125 bước, max_iters 400 chỉ cho 800)
    env3 = SimpleNamespace(t_star=dict(neggrad=75, scrub=750, salun=95), dev_steps=None)
    hp_run, _, ms3, total3, sched3, _ = run_v3.run_plan(env3, ctx, "scrub", "ALL_k0", dict(max_iters=400))
    assert total3 == 1125 and hp_run["max_iters"] == 563 and 2 * hp_run["max_iters"] >= total3 and set(ms3.values()) <= set(sched3)
    assert run_v3.run_plan(env3, ctx, "scrub", "ALL_k0", dict(max_iters=600))[0]["max_iters"] == 600


NO_GPU_TESTS = [test_strategies, test_selection, test_metrics, test_mia_efficacy, test_milestones, test_family_stats_and_series,
                test_cost, test_criteria, test_fixed_indices, test_budget, test_invalid_runs, test_tune_helpers,
                test_t_star]
TORCH_TESTS = [test_schedule_and_steps]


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
                          ta_idx_t=T(np.arange(0, 300)), mia_test_idx_t=T(np.arange(300, 400)), tune_test_idx_t=T(np.arange(0, 200)),
                          mia_retain_idx_t=T(np.arange(240, 340)))
    mask = np.zeros(40, bool)
    mask[:12] = True
    ref = eval_model(load_model(O_path, device), ctx)
    assert ref["logits_mia_test"].shape == (100, 100) and ref["logits_mia_retain"].shape == (100, 100) and ref["finite"]
    for method in C.V3_METHODS:
        hp = dict(C.V3_HPARAMS[method])
        r = run_unlearn(method, hp, ctx, mask, 0, total_steps=3)
        assert list(r["steps"]) == [0, 1, 2, 3], "lịch dày: mỗi bước trong 10 bước đầu"
        assert r["logits_F"].shape == (4, 40, 100) and r["logits_mia_test"].shape == (4, 100, 100)
        assert np.allclose(r["logits_F"][0], ref["logits_F"], atol=1e-4), "checkpoint 0 phải là O"
        assert np.isfinite(r["logits_F"]).all() and r["stop_reason"] == "max_steps"
        assert r["tune_test_acc"].shape == (4,) and np.isfinite(r["tune_test_acc"]).all(), "TA trên tune_test_idx cho mọi checkpoint"
        tc = r["train_seconds_cum"]
        assert len(tc) == 4 and (np.diff(tc) >= 0).all() and tc[-1] > 0, "thời gian train tích lũy không giảm"
        assert tc[-1] <= r["seconds"] + 1e-6
        if method == "salun":
            assert r["extra"]["unmasked_params_changed"] == 0, "chỉ trọng số trong mặt nạ được đổi"
            assert abs(r["extra"]["mask_kept_fraction"] - hp["ratio"]) < 0.01
    # lr đủ lớn thì model phải đổi (không bị kẹt do clip hay AMP)
    big = {**C.V3_HPARAMS["neggrad"], "lr": 1e-2}
    r = run_unlearn("neggrad", big, ctx, mask, 0, total_steps=3)
    assert not np.allclose(r["logits_F"][-1], r["logits_F"][0]), "model phải thay đổi"
    # bảo vệ NaN: dừng, GIỮ checkpoint hữu hạn gần nhất
    calls = {"n": 0}

    def bad_eval(model):
        ev = eval_model(model, ctx)
        calls["n"] += 1
        if calls["n"] == 3:                                   # lần 1 = bước 0, lần 2 = bước 1, lần 3 = bước 2 -> NaN
            ev["finite"] = False
        return ev
    r = run_unlearn("neggrad", C.V3_HPARAMS["neggrad"], ctx, mask, 0, total_steps=5, eval_fn=bad_eval)
    assert r["stop_reason"] == "nan" and list(r["steps"]) == [0, 1] and np.isfinite(r["logits_F"]).all()
    # hook cho Optuna: dừng sớm
    r = run_unlearn("neggrad", C.V3_HPARAMS["neggrad"], ctx, mask, 0, total_steps=5,
                    on_ckpt=lambda step, ev, cks: "pruned_test" if step == 2 else None)
    assert r["stop_reason"] == "pruned_test" and list(r["steps"]) == [0, 1, 2]
    # mục 5: không có điều kiện dừng theo retain acc hay TA; lr rất lớn chỉ dừng khi NaN, còn không thì chạy đủ số bước
    r = run_unlearn("neggrad", {**C.V3_HPARAMS["neggrad"], "lr": 5.0, "clip_norm": 1000.0}, ctx, mask, 0, total_steps=40)
    assert r["stop_reason"] in ("nan", "max_steps"), r["stop_reason"]
    if r["stop_reason"] == "max_steps":
        assert r["steps"][-1] == 40
    # lịch checkpoint tường minh (các mốc theo T*) được tôn trọng
    r = run_unlearn("neggrad", C.V3_HPARAMS["neggrad"], ctx, mask, 0, total_steps=5, ckpt_steps=[2, 5])
    assert list(r["steps"]) == [0, 2, 5] and r["stop_reason"] == "max_steps"
    r = run_unlearn("neggrad", C.V3_HPARAMS["neggrad"], ctx, mask, 0, total_steps=5, ckpt_steps=[2, 5])
    r2 = run_unlearn("neggrad", C.V3_HPARAMS["neggrad"], ctx, mask, 0, total_steps=5, ckpt_steps=[1, 2, 3, 4, 5])
    assert np.allclose(r["logits_F"][-1], r2["logits_F"][-1], atol=1e-3), "cùng seed: lịch checkpoint không đổi quỹ đạo"
    m = load_model(O_path, device)
    _, kept = salun_mask(m, ctx, T(np.arange(12)), T(labels[:12]), 0.3)
    assert abs(kept - 0.3) < 0.01


def run_all(device=None):
    for fn in NO_GPU_TESTS:
        fn()
        print(f"  PASS {fn.__name__}")
    try:
        import torch  # noqa: F401
        have_torch = True
    except ImportError:
        have_torch = False
    if have_torch:
        for fn in TORCH_TESTS:
            fn()
            print(f"  PASS {fn.__name__}")
    if device is not None:
        test_unlearn_methods(device)
        print("  PASS test_unlearn_methods")
    print("tests v3: ALL PASS")


def check_outputs(out, datasets=("A", "B"), forget_sets=(0,)):
    """Sau một lần chạy: đủ file và đủ run (21 run x 3 phương pháp x dataset x forget set) và đủ mốc theo T*."""
    from src.evaluate_v3 import run_done
    for fs in forget_sets:
        root = os.path.join(out, f"fs{fs}")
        for ds in datasets:
            d = os.path.join(root, ds)
            for f in ("selection.npz", "selection.json", "reference.npz", "retain_eval.npy", "mia_test_idx.npy",
                      "mia_retain_idx.npy", "scores.csv", "timing_ref.json", f"split_{ds}.npz"):
                assert os.path.exists(os.path.join(d, f)), f"[fs{fs}/{ds}] thiếu {f}"
            for step in ("split", "scores", "unlearn_neggrad", "unlearn_scrub", "unlearn_salun"):
                assert os.path.exists(os.path.join(d, f"DONE_{step}")), f"[fs{fs}/{ds}] thiếu DONE_{step}"
            for method in C.V3_METHODS:
                for sid in sum(strategy_ids(), []):
                    assert run_done(root, ds, method, sid), f"[fs{fs}/{ds}/{method}] thiếu {sid}"
                    z = np.load(os.path.join(d, "unlearn", method, sid, "ckpts.npz"))
                    assert z["logits_F"].shape[1:] == (500, 100) and z["logits_mia_test"].shape[1:] == (500, 100)
                    assert len(z["steps"]) == len(z["test_acc"]) == len(z["train_seconds_cum"]) == len(z["tune_test_acc"])
                    lg = json.load(open(os.path.join(d, "unlearn", method, sid, "log.json")))
                    assert lg["stop_reason"] in ("max_steps", "nan") and set(lg["milestones"]) == {frac_key(f) for f in C.V3_MILESTONES}
                    if lg["stop_reason"] == "max_steps":
                        assert set(lg["milestones"].values()) <= set(int(x) for x in z["steps"]), "đủ mọi mốc theo T*"
    hp = json.load(open(os.path.join(out, "hparams.json")))
    assert hp.get("frozen") and set(hp["t_star"]) == set(C.V3_METHODS), "T* phải nằm trong hparams.json"
    for f in ("summary.md", "criteria_v3.csv", "timing.csv", "runs.csv", "hparams.json"):
        assert os.path.getsize(os.path.join(out, f)) > 0, f
    for fs in forget_sets:
        for f in (f"report_fs{fs}.md", f"report_table_fs{fs}.csv", f"report_interp_fs{fs}.csv"):
            assert os.path.getsize(os.path.join(out, f)) > 0, f
        for m in C.V3_METHODS:
            for ds in datasets:
                assert os.path.exists(os.path.join(out, f"figures_fs{fs}", f"curves_{m}_{ds}.png")), (m, ds)
    print("check_outputs v3: pass")


if __name__ == "__main__":
    dev = None
    if "--no-gpu" not in sys.argv:
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_all(device=dev)
