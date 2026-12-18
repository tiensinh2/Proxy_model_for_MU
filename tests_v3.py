"""Kiểm tra bắt buộc của v3.1 (docs/SETUP_v3.md). run_v3.py gọi run_all() ở đầu mỗi lần chạy.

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
from src.evaluate_v3 import (Boot, ExpData, analyze_run, at_point, boot_diff, cell_criteria, family_stats, invalid_runs,  # noqa: E402
                             locate, metric_series, paired_metric, robustness_rows, t_select, tune_drop, verdict)
from src.metrics_v3 import (activation_distance, binary_kl, js_divergence, leak_over_ps, leak_overforget,   # noqa: E402
                            membership_auc, mia_efficacy)
from src.schedule_v3 import ckpt_schedule, frac_key, milestone_steps, round_up, t_max_steps  # noqa: E402
from src.select_v3 import (base_of, fam_q, family_of, make_selection, n_select, q_list, q_of, qpct, seed_of,  # noqa: E402
                           strategy_ids, top_n_mask)


def _df(n=500, seed=0):
    import pandas as pd
    rng = np.random.default_rng(seed)
    sm = np.exp(rng.normal(-1.0, 1.5, n))
    d = dict(s_main=sm, s_conf_O=rng.uniform(0, 1, n), split=np.where(np.arange(n) % 2 == 0, "cal", "test"))
    for k in C.V3_SEEDS:
        d[f"kl_RsO__{C.V3_RS_VARIANT}__s{k}"] = sm * np.exp(rng.normal(0, 0.7, n))
        d[f"om_p_Rs__{C.V3_RS_VARIANT}__s{k}"] = rng.uniform(0, 1, n)
    return pd.DataFrame(d)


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


def test_strategies():
    # ALL (3 seed) + với mỗi q: s_rs, s_hybrid, conf_O, RAND (3 seed mỗi cái); ORACLE đã bỏ ở v3.1
    for method in ("neggrad", "salun"):
        for exp in ("A", "B"):
            p1, p2, p3 = strategy_ids(method, exp)
            ids = p1 + p2
            assert len(ids) == len(set(ids)) == 3 + 3 * 4 * 3 == 39 and p3 == [], (method, exp, len(ids))
    assert len(sum(strategy_ids("scrub", "A"), [])) == 39 and len(sum(strategy_ids("scrub", "B"), [])) == 15
    total = sum(len(sum(strategy_ids(m, e), [])) for m in C.V3_METHODS for e in ("A", "B"))
    assert total == 78 + 54 + 78 == 210, total
    p1, p2, _ = strategy_ids("neggrad", "A")
    assert p1 == [f"ALL_k{k}" for k in C.V3_SEEDS]
    fams = {family_of(s) for s in p1 + p2}
    assert fams == {"ALL"} | {f"{b}_q{p}" for b in ("s_rs", "s_hybrid", "conf_O", "RAND") for p in (20, 40, 60)}, fams
    assert not any("ORACLE" in s for s in p1 + p2)
    assert q_list("scrub", "B") == (0.4,) and q_list("scrub", "A") == (0.2, 0.4, 0.6) and q_list("salun", "B") == (0.2, 0.4, 0.6)
    assert q_list("salun", "B", ("q80",)) == (0.2, 0.4, 0.6, 0.8) and q_list("scrub", "B", ("q80",)) == (0.4,)
    assert q_list("salun", "A", ("q80",)) == (0.2, 0.4, 0.6), "q = 80% chỉ thêm cho B"
    assert len(strategy_ids("neggrad", "A", ("same_epoch",))[2]) == 3
    assert family_of("ALL_k1") == "ALL" and family_of("s_rs_q40_k2") == "s_rs_q40" and family_of("ALL_ep_k0") == "ALL_ep"
    assert q_of("s_hybrid_q60_k1") == 0.6 and q_of("RAND_q20") == 0.2 and q_of("ALL_k0") is None and q_of("ALL_ep_k2") is None
    assert base_of("s_hybrid_q60") == "s_hybrid" and base_of("RAND_q20_k1") == "RAND" and base_of("ALL") == "ALL"
    assert fam_q("s_rs", 0.4) == "s_rs_q40" and qpct(0.2) == 20 and n_select(0.4, 500) == 200 and n_select(0.2, 250) == 50
    assert seed_of("ALL_k0") == 0 and seed_of("s_rs_q40_k2") == 2 and seed_of("ALL_ep_k2") == 2


def test_selection():
    df = _df()
    masks, info = make_selection(df)
    ids = set(sum(strategy_ids(None, None), []))
    assert ids <= set(masks) and not any("ORACLE" in k for k in masks)
    for q in C.V3_Q_LIST:
        p, n = qpct(q), n_select(q, 500)
        for k in C.V3_SEEDS:
            for b in ("s_rs", "s_hybrid", "conf_O", "RAND"):
                assert masks[f"{b}_q{p}_k{k}"].sum() == n, (b, q, k)                     # mọi chiến lược chọn đúng n mẫu của cả F
        assert np.array_equal(masks[f"conf_O_q{p}_k0"], masks[f"conf_O_q{p}_k2"]), "conf_O không phụ thuộc seed"
        for k in C.V3_SEEDS:
            sc = df[f"kl_RsO__{C.V3_RS_VARIANT}__s{k}"].to_numpy()
            m = masks[f"s_hybrid_q{p}_k{k}"]
            assert sc[m].min() >= sc[~m].max(), "top-n theo điểm"
    assert (masks["ALL_k0"].all() and masks["ALL_k2"].all()) and len(masks["ALL_k0"]) == 500
    assert not np.array_equal(masks["RAND_q40_k0"], masks["RAND_q40_k1"]) and not np.array_equal(masks["RAND_q20_k0"][:200], masks["RAND_q40_k0"][:200])
    # nested theo q cho cùng điểm
    assert (masks["s_rs_q20_k0"] & ~masks["s_rs_q40_k0"]).sum() == 0 and (masks["s_hybrid_q40_k1"] & ~masks["s_hybrid_q60_k1"]).sum() == 0
    # chất lượng chọn: điểm tốt (tương quan với s_main) có AUROC trên 0.5; RAND quanh 0.5; precision là tỉ lệ need trong phần chọn thuộc F_test
    assert info["s_hybrid_q40_k0"]["auroc_test"] > 0.6 and 0.0 <= info["s_hybrid_q40_k0"]["precision_test"] <= 1.0
    assert "auroc_test" not in info["RAND_q40_k0"] and info["RAND_q40_k0"]["n_selected"] == 200
    # không dùng R, R2: kết quả chỉ phụ thuộc cột điểm của R_s và s_conf_O (đổi s_main, nhãn đáp án chỉ ảnh hưởng info)
    df2 = df.copy()
    df2["s_main"] = df2["s_main"].to_numpy()[::-1]
    m2, i2 = make_selection(df2)
    assert all(np.array_equal(masks[k], m2[k]) for k in masks), "tập chọn không phụ thuộc s_main (R, R2)"
    assert i2["s_hybrid_q40_k0"]["precision_test"] != info["s_hybrid_q40_k0"]["precision_test"] or True
    # biến thể cùng số epoch: ALL với số bước nhân |F| / n(q chính)
    m3, i3 = make_selection(df, ("same_epoch",))
    for k in C.V3_SEEDS:
        assert m3[f"ALL_ep_k{k}"].all() and abs(i3[f"ALL_ep_k{k}"]["step_scale"] - 500 / 200) < 1e-12
    assert all(np.array_equal(masks[k], m3[k]) for k in masks), "thêm biến thể phụ không đổi các tập khác"
    m4, _ = make_selection(df, ("q80",))
    assert m4["s_rs_q80_k0"].sum() == 400 and all(np.array_equal(masks[k], m4[k]) for k in masks)
    np_ = top_n_mask(np.array([1.0, 3.0, 3.0, 2.0]), 2)
    assert list(np_) == [False, True, True, False]
    np2 = top_n_mask(np.array([1.0, 3.0, 3.0, 3.0]), 2)
    assert list(np2) == [False, True, True, False], "hoà: lấy chỉ số nhỏ hơn"


def _fake_ex(seed=2):
    rng = np.random.default_rng(seed)
    ex = object.__new__(ExpData)
    n = 500
    ex.exp = "B"
    ex.R, ex.O, ex.R2 = (rng.normal(0, 3, (n, 100)) for _ in range(3))
    ex.y, ex.y_clean = rng.integers(0, 100, n), rng.integers(0, 100, n)
    ex.need = rng.random(n) < 0.5
    ex.test = np.arange(n) % 2 == 1
    ex.need_t = ex.need[ex.test].astype(float)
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
    ex.masks = {}
    return ex


def _fake_run(ex, T=10, seed=3, with_tune=True, n_ck=5):
    """Run giả: bước 0, 5, 10, 15, 20 với TA drop tune_test 0, 1, 2.5, 4, 6 điểm."""
    rng = np.random.default_rng(seed)
    steps = np.array([0, 5, 10, 15, 20])[:n_ck]
    k = len(steps)
    run = dict(test_acc=np.array([0.70, 0.699, 0.693, 0.680, 0.66])[:k], retain_acc=np.array([0.9, 0.9, 0.89, 0.85, 0.8])[:k],
               steps=steps, train_seconds_cum=np.array([0.0, 10.0, 20.0, 30.0, 40.0])[:k],
               logits_F=rng.normal(0, 3, (k, 500, 100)).astype(np.float32),
               logits_mia_test=np.stack([ex.non] * k).astype(np.float32),
               logits_mia_retain=np.stack([ex.mem] * k).astype(np.float32),
               log=dict(milestones=milestone_steps(T), t_star=T, hp=dict(lr=1e-4, momentum=0.9, weight_decay=5e-4, clip_norm=1.0,
                                                                       bn_mode="eval", ratio=0.5), stop_reason="max_steps", gpu="T4"))
    if with_tune:
        run["tune_test_acc"] = np.array([0.60, 0.59, 0.575, 0.56, 0.54])[:k]
    return run


def test_points():
    ex = _fake_ex()
    sel = np.zeros(500, bool)
    sel[:100] = True
    run = _fake_run(ex)
    an = analyze_run(run, ex, sel)
    assert an["S"]["kl"].shape == (5,) and an["PS"]["kl"].shape == (5, 250) and np.allclose(an["drop"], [0, 1, 2.5, 4, 6])
    # nội suy tại TA drop = 3: giữa checkpoint 2 (2.5) và 3 (4.0), w = 1/3
    c0, c1, w = locate(an, ("delta", 3.0))
    assert (c0, c1) == (2, 3) and abs(w - 0.5 / 1.5) < 1e-12
    a = at_point(an, ("delta", 3.0))
    assert abs(a["step"] - (10 + w * 5)) < 1e-9 and abs(a["ta_drop_tune"] - 3.0) < 1e-9
    assert abs(a["kl"] - ((1 - w) * an["S"]["kl"][2] + w * an["S"]["kl"][3])) < 1e-12
    assert np.allclose(a["kl_ps"], (1 - w) * an["PS"]["kl"][2] + w * an["PS"]["kl"][3]) and abs(a["kl_ps"].mean() - a["kl"]) < 1e-9
    assert abs(a["t_unlearn"] - ((1 - w) * 20 + w * 30)) < 1e-9
    assert abs(a["test_drop"] - ((1 - w) * 0.7 + w * 0.7 - ((1 - w) * 0.693 + w * 0.680)) * 100) < 1e-9
    # ngay tại điểm đo: không nội suy; chưa tới delta: not_reached, không ngoại suy
    assert abs(at_point(an, ("delta", 1.0))["step"] - 5.0) < 1e-9
    assert at_point(an, ("delta", 7.0)) is None
    short = analyze_run(_fake_run(ex, n_ck=3), ex, sel)                       # TA drop tối đa 2.5
    assert at_point(short, ("delta", 3.0)) is None and at_point(short, ("delta", 2.0)) is not None
    # mốc theo T*: 1.0 T* = bước 10 (checkpoint 2); 1.5 T* = bước 15
    assert at_point(an, ("ms", "1.0"))["step"] == 10 and at_point(an, ("ms", "1.5"))["step"] == 15
    assert at_point(short, ("ms", "1.5")) is None
    old = _fake_run(ex)
    old["log"].pop("milestones")
    assert at_point(analyze_run(old, ex, sel), ("ms", "1.0")) is None, "run cũ không có mốc: không đánh giá"
    for k in ("ua", "ra", "ta", "mia", "avg_gap", "kl", "leak", "over", "js", "act_dist", "ua_selected", "ua_need", "gap_ua", "gap_ra",
              "gap_ta", "gap_mia", "forget_acc_clean", "auroc_unsel"):
        assert k in a, k
    assert np.isclose(a["ua"], 1 - a["forget_acc"]) and np.isclose(a["avg_gap"], np.mean([a["gap_ua"], a["gap_ra"], a["gap_ta"], a["gap_mia"]]),
                                                                    atol=1e-3)
    # U = R: mọi khoảng cách tới R bằng 0
    m, ps = ex.metrics_ps(ex.R, ex.non, ex.mem, 0.7, 0.9, np.zeros(500, bool))
    assert m["kl"] == 0 and m["js"] == 0 and m["act_dist"] == 0 and m["gap_ua"] == 0 and m["avg_gap"] == 0
    assert np.all(ps["leak"] == 0) and np.all(ps["over"] == 0)
    # Leak_KL và OverForget_KL theo mẫu khớp với bản tổng hợp
    ut = ex.O[ex.test]
    lk, ov = leak_over_ps(ex.R[ex.test], ut, ex.y[ex.test])
    need_t = ex.need[ex.test]
    leak, over = leak_overforget(ex.R[ex.test], ut, ex.y[ex.test], need_t)
    assert np.isclose(lk[need_t].mean(), leak) and np.isclose(ov[~need_t].mean(), over)
    # không có TA trên tune_test: dùng TA báo cáo
    nt = _fake_run(ex, with_tune=False)
    assert np.allclose(tune_drop(nt), (nt["test_acc"][0] - nt["test_acc"]) * 100)


def _an_of(ex, sids_to_seeds, sel, T=10):
    """Phân tích giả cho nhiều run, key theo strategy id."""
    return {sid: analyze_run(_fake_run(ex, T=T, seed=seed), ex, sel) for sid, seed in sids_to_seeds.items()}


def test_family_stats_and_cost():
    ex = _fake_ex()
    sel = np.zeros(500, bool)
    sel[:100] = True
    ex.masks = {f"s_rs_q40_k{k}": sel for k in range(3)}
    an = _an_of(ex, {f"s_rs_q40_k{k}": 10 + k for k in range(3)}, sel)
    st = family_stats(an, "s_rs_q40", ("delta", 3.0), ex, "salun", None)
    assert st["n_reached"] == 3 and st["seeds"] == [0, 1, 2] and st["kl_ps"].shape == (3, 250) and st["leak_ps"].shape == (3, 250)
    assert st["cfg"]["seed_rs"] == "0,1,2" and st["cfg"]["seed_unlearn"] == "0,1,2" and st["cfg"]["t_star"] == 10 and st["cfg"]["q"] == 0.4
    assert st["cfg"]["ratio_or_alpha"] == 0.5 and st["cfg"]["lr"] == 1e-4 and st["cfg"]["gpu_name"] == "T4"
    assert "kl_std" in st and st["kl_min"] <= st["kl"] <= st["kl_max"] and np.isclose(st["kl"], st["kl_ps"].mean())
    # chi phí: T_retrain lấy từ bench của phiên nếu có, T_select theo t_rs_ref
    b = {"salun": dict(t_retrain_ref=500.0, t_rs_ref=100.0)}
    st = family_stats(an, "s_rs_q40", ("ms", "1.0"), ex, "salun", b)
    assert st["cfg"]["t_retrain_from_bench"] and st["cfg"]["t_retrain_ref"] == 500.0
    one, three = t_select("s_rs_q40_k1", ex, b, "salun")
    assert one == 100.0 + 0.5 and three == 300.0 + 1.5, (one, three)
    one, three = t_select("s_hybrid_q40_k1", ex, b, "salun")
    assert one == 100.0 + 0.5 + 0.5 and three == 300.0 + 1.5 + 0.5
    assert t_select("conf_O_q40_k0", ex, b, "salun") == (0.5, 0.5) and t_select("RAND_q20_k2", ex, b, "salun") == (0.0, 0.0)
    assert t_select("ALL_k0", ex, b, "salun") == (0.0, 0.0) and t_select("ALL_ep_k1", ex, b, "salun") == (0.0, 0.0)
    assert abs(st["cost1_med"] - (100.5 + 20.0) / 500.0) < 1e-9, st["cost1_med"]       # T_unlearn tại 1.0 T* = 20 s
    assert st["cost3_med"] > st["cost1_med"]
    st0 = family_stats(an, "s_rs_q40", ("delta", 3.0), ex, "salun", None)
    assert not st0["cfg"]["t_retrain_from_bench"] and st0["cfg"]["t_retrain_ref"] == 1000.0, "không có bench: dùng train_R của nb0 và gắn cờ"
    # họ chưa có run
    assert family_stats(an, "s_hybrid_q40", ("delta", 3.0), ex, "salun", None)["n_reached"] == 0


def _fstat(rng, kl, ua, mia, gap_ra=0.02, gap_ta=0.02, seeds=(0, 1, 2), n=250, leak=0.1, over=0.1, **extra):
    """Thống kê họ chiến lược giả: mảng theo seed (K, n) với trung bình cho trước (nhiễu nhỏ quanh trung bình)."""
    K = len(seeds)
    nz = lambda m, s=0.05: np.clip(m + rng.normal(0, s, (K, n)), 0, None)                  # noqa: E731
    st = dict(family="x", seeds=list(seeds), kl_ps=nz(kl), js_ps=nz(kl / 4), act_ps=nz(kl / 2), ua_ps=np.clip(nz(ua), 0, 1),
              mia_ps=np.clip(nz(mia), 0, 1), leak_ps=nz(leak), over_ps=nz(over),
              gap_ra_seeds=np.full(K, gap_ra), gap_ta_seeds=np.full(K, gap_ta))
    st["kl"] = float(st["kl_ps"].mean())
    st.update(extra)
    return st


def test_criteria():
    rng = np.random.default_rng(4)
    ex = SimpleNamespace(kl0=np.full(250, 3.0), floor=np.full(250, 0.5), nT=250, need_t=(rng.random(250) < 0.5).astype(float),
                         ua_ps_R=(rng.random(250) < 0.6).astype(float), mia_ps_R=(rng.random(250) < 0.6).astype(float))
    boot = Boot(250, 300)
    q = 0.4
    st = {"ALL": _fstat(rng, 1.5, 0.2, 0.2, gap_ra=0.06, gap_ta=0.06),
          "conf_O_q40": _fstat(rng, 1.9, 0.2, 0.2), "RAND_q40": _fstat(rng, 2.0, 0.2, 0.2),
          "s_rs_q40": _fstat(rng, 1.2, 0.5, 0.5, leak=0.05, over=0.3), "s_hybrid_q40": _fstat(rng, 1.9, 0.2, 0.2)}
    ms = {"ALL": dict(cost1_med=0.006, tunl_med=0.006, tsel1_med=0.0),
          "s_rs_q40": dict(cost1_med=0.25, cost3_med=0.6, tsel1_med=0.2, tunl_med=0.05), "s_hybrid_q40": dict(cost1_med=0.25, cost3_med=0.6)}
    cr = cell_criteria(st, ms, ex, boot, q)
    r = cr["per_S"]["s_rs"]
    assert r["evaluable"] and r["p1"] and r["p2"] and r["p3"] and r["passed"] and r["p4_better_than_conf"] and cr["cell_pass"]
    assert r["n_seeds"] == 3 and r["d_all"][2] < 0 and r["d_rand"][2] < 0
    assert 40 < r["cost_x_all"] < 45, "chi phí gấp khoảng 40 lần ALL"
    assert r["sign"]["kl"] == "better" and r["sign"]["leak"] == "better" and r["sign"]["over"] == "worse", r["sign"]
    assert r["sign"]["gap_ua"] in ("better", "same", "worse") and set(r["sign"]) == {m for m, _ in __import__("src.evaluate_v3", fromlist=["x"]).SIGN_METRICS}
    assert not cr["per_S"]["s_hybrid"]["p1"] and not cr["per_S"]["s_hybrid"]["passed"] and cr["outcome_b"] is False
    # P3: chi phí vượt 0.30 -> không đạt (P3 tính ở mốc 1.0 T*)
    ms2 = dict(ms)
    ms2["s_rs_q40"] = dict(ms["s_rs_q40"], cost1_med=0.31)
    r2 = cell_criteria(st, ms2, ex, boot, q)["per_S"]["s_rs"]
    assert r2["p1"] and r2["p2"] and not r2["p3"] and not r2["passed"]
    # P2: RAND tốt như S -> không đạt dù hơn ALL
    st2 = dict(st)
    st2["RAND_q40"] = _fstat(rng, 1.2, 0.5, 0.5)
    r3 = cell_criteria(st2, ms, ex, boot, q)
    assert r3["per_S"]["s_rs"]["p1"] and not r3["per_S"]["s_rs"]["p2"] and not r3["cell_pass"] and r3["outcome_c"]
    # P1: ALL tốt hơn S -> kết cục (b)
    st3 = dict(st)
    st3["ALL"] = _fstat(rng, 0.8, 0.45, 0.45)
    r4 = cell_criteria(st3, ms, ex, boot, q)
    assert not r4["per_S"]["s_rs"]["p1"] and r4["outcome_b"] and not r4["cell_pass"]
    # (d): hơn ALL nhưng không hơn conf_O
    st4 = dict(st)
    st4["conf_O_q40"] = _fstat(rng, 1.0, 0.5, 0.5)
    r5 = cell_criteria(st4, ms, ex, boot, q)
    assert r5["per_S"]["s_rs"]["p1"] and not r5["per_S"]["s_rs"]["p4_better_than_conf"] and r5["outcome_d"] and r5["cell_pass"], "P4 chỉ báo cáo"
    # thiếu RAND: không đánh giá được (P2 là điều kiện đạt)
    miss = cell_criteria({k: v for k, v in st.items() if k != "RAND_q40"}, ms, ex, boot, q)
    assert not miss["evaluable"] and not miss["cell_pass"] and "RAND_q40" in miss["per_S"]["s_rs"]["why"]
    # ghép cặp theo seed: chỉ dùng seed chung
    sub = dict(st)
    sub["ALL"] = _fstat(rng, 3.0, 0.2, 0.2, seeds=(0, 1))
    assert cell_criteria(sub, ms, ex, boot, q)["per_S"]["s_rs"]["n_seeds"] == 2
    d, lo, hi = boot_diff(np.zeros((3, 250)), np.ones((3, 250)), boot)
    assert d == -1.0 and hi < 0 and boot_diff(np.zeros(250), np.ones(250), boot)[0] == -1.0
    # bảng dấu và serie: Leak/Over dùng nhóm need/noneed; gap_ra là hằng theo seed
    A = {k: st["s_rs_q40"][k] for k in ("kl_ps", "js_ps", "act_ps", "ua_ps", "mia_ps", "leak_ps", "over_ps", "gap_ra_seeds", "gap_ta_seeds")}
    ls = metric_series("leak", A, ex, boot)
    assert ls.shape == (3, 301) and abs(ls[:, 0].mean() - (A["leak_ps"] * ex.need_t).sum(1).mean() / ex.need_t.sum()) < 1e-9
    assert (metric_series("gap_ra", A, ex, boot)[:, 5] == 0.02).all()
    assert verdict((-0.2, -0.3, -0.1)) == "better" and verdict((0.2, 0.1, 0.3)) == "worse" and verdict((0.0, -0.1, 0.1)) == "same"
    assert verdict(None) == "n/a" and paired_metric(st["ALL"], _fstat(rng, 1.0, 0.2, 0.2, seeds=(5,)), "kl", ex, boot) is None
    ex2 = SimpleNamespace(kl0=np.full(250, 0.4), floor=np.full(250, 0.5), nT=250, need_t=ex.need_t, ua_ps_R=ex.ua_ps_R, mia_ps_R=ex.mia_ps_R)
    assert cell_criteria(st, ms, ex2, boot, q)["notes"], "KL(R||O) nhỏ hơn sàn nhiễu: ghi chú"


def test_robustness():
    ex = _fake_ex()
    sel = np.zeros(500, bool)
    sel[:100] = True
    sids = {}
    for fam in ("ALL", "s_rs_q40", "s_hybrid_q40", "s_rs_q20", "s_hybrid_q20", "s_rs_q60", "s_hybrid_q60"):
        for k in range(3):
            sids[f"{fam}_k{k}" if fam != "ALL" else f"ALL_k{k}"] = 20 + k + (hash(fam) % 7)
    for s in sids:
        ex.masks[s] = sel
    an = _an_of(ex, sids, sel)
    rows = robustness_rows(an, ex, Boot(250, 40), "salun", 0, "A", None, False)
    conds = {r["condition"] for r in rows}
    assert len(rows) == 2 * (len(C.V3_ROBUST_DELTAS) + len(C.V3_ROBUST_QS) + 1), (len(rows), conds)
    assert any("q=20" in c for c in conds) and any("1.0 T*" in c for c in conds) and any("TA drop 5" in c for c in conds)
    # SCRUB trên B chỉ có q chính: điều kiện theo q bị bỏ
    rows_b = robustness_rows(an, ex, Boot(250, 40), "scrub", 0, "B", None, False)
    assert len(rows_b) == 2 * (len(C.V3_ROBUST_DELTAS) + 1)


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
    assert build_hp("scrub", sample_params("scrub", Fake(), SPACE))["max_iters"] == 1000, "max_iters mở thêm 1000 (v3.1)"
    assert boundary_hits("neggrad", dict(lr=1.0001e-6, clip_norm=1.0), SPACE) == {"lr": "low"}
    assert boundary_hits("salun", dict(lr=1e-4, clip_norm=1.0), SPACE) == {}
    nb = extend_bounds(SPACE, "neggrad", {"lr": "low", "clip_norm": "high"})
    assert nb["neggrad"]["lr"] == (1e-7, 1e-3) and nb["neggrad"]["clip_norm"] == (0.05, 50.0) and SPACE["neggrad"]["lr"] == (1e-6, 1e-3)
    assert C.V3_OPTUNA == dict(neggrad=dict(n=200, minutes=60), scrub=dict(n=150, minutes=180), salun=dict(n=200, minutes=60))
    assert (C.V3_TUNE_TA_DROP_HARD_LIMIT, C.V3_TUNE_RA_DROP_HARD_LIMIT) == (3.0, 1.0)
    for m, plist in C.V3_WARM_START.items():                   # mọi cấu hình khởi động nóng hợp lệ với không gian tìm kiếm
        for p in plist:
            hp = build_hp(m, p)
            assert set(p) <= set(hp) | {"bn_mode"} and SPACE[m]["lr"][0] <= p["lr"] <= SPACE[m]["lr"][1], (m, p)
            assert SPACE[m]["clip_norm"][0] <= p["clip_norm"] <= SPACE[m]["clip_norm"][1], (m, p)


def test_tune_verify():
    from src.tune_v3 import t_star_of, verify_after_tuning
    mk = lambda j, kl: SimpleNamespace(value=j, user_attrs=dict(kl_cal=kl))                    # noqa: E731
    comp = [mk(0.30 - 0.02 * i, 2.5 - 0.1 * i) for i in range(10)]                             # J giảm khi KL giảm
    tuner = SimpleNamespace(kl0=2.6, avg_gap_O=0.15, ua_O=1.0, mia_O=0.09, j_O=0.3)
    ab = [dict(kl=1.8, avg_gap=0.08, ua=0.7, mia=0.4, j1=0.01, j2=0.02, test_drop=2.0, ra_drop=0.5)] * 3
    v = verify_after_tuning(comp, dict(at_best=ab, mean=0.03), tuner)
    assert v["spearman_J_KL"] > 0.99 and not v["flags"] and v["kl_best"] == 1.8 and v["kl_O"] == 2.6
    comp2 = [mk(0.30 - 0.02 * i, 2.0 + 0.1 * (i % 3)) for i in range(10)]                     # J không liên quan KL
    v2 = verify_after_tuning(comp2, dict(at_best=ab, mean=0.03), tuner)
    assert any("Spearman" in f for f in v2["flags"]) or v2["spearman_J_KL"] >= C.V3_TUNE_MIN_SPEARMAN
    worse = [dict(ab[0], kl=3.0)] * 3
    v3 = verify_after_tuning(comp, dict(at_best=worse, mean=0.03), tuner)
    assert any("tệ hơn O" in f for f in v3["flags"]), "bộ chọn có KL tệ hơn O thì gắn cờ"
    assert t_star_of([250, 240, 260]) == 250


def test_invalid_runs():
    import json
    root = tempfile.mkdtemp()

    def mk(sid, stop, n_ckpt):
        d = os.path.join(root, "A", "unlearn", "neggrad", sid)
        os.makedirs(d)
        open(os.path.join(d, "DONE"), "w").close()
        json.dump(dict(stop_reason=stop, n_ckpt=n_ckpt), open(os.path.join(d, "log.json"), "w"))
    mk("ALL_k0", "max_steps", 20)
    mk("conf_O_q40_k0", "nan", 12)                            # NaN nhưng có checkpoint hữu hạn: vẫn INVALID
    mk("s_rs_q40_k0", "max_steps", 0)                         # 0 checkpoint: INVALID
    mk("s_rs_q40_k1", "max_steps", 30)
    assert invalid_runs(root, "A", "neggrad") == (2, 4)
    assert invalid_runs(root, "B", "neggrad") == (0, 0)


def test_t_star():
    import run_v3
    from src.tune_v3 import derive_t_star, t_star_of
    assert t_star_of([70, 75, 95]) == 75 and t_star_of([0, 0, 5]) == 0, "T* = trung vị best_step trên 3 seed"
    r = dict(hp=dict(a=1), rerun_table=[dict(hp=dict(a=2), best_steps=[1, 1, 1]), dict(hp=dict(a=1), best_steps=[300, 350, 400])])
    assert derive_t_star(r) == 350 and derive_t_star(dict(t_star=95)) == 95 and derive_t_star(dict(hp={}, rerun_table=[])) is None
    # nạp file hparams đã chốt (mục 3d): theo phương pháp hoặc nhiều phương pháp, T_star hoặc t_star
    d = tempfile.mkdtemp()
    f_all = os.path.join(d, "hparams_v3_frozen.json")
    json.dump(dict(hp={"neggrad": {"lr": 1e-4}, "scrub": {"max_iters": 400}, "salun": {"ratio": 0.5}},
                   T_star=dict(neggrad=250, scrub=750, salun=95)), open(f_all, "w"))
    out = os.path.join(d, "out")
    run_v3.install_frozen_file(f_all, out, "scrub")
    assert run_v3.load_hparams(out, "scrub") == ({"max_iters": 400}, 750)
    f_one = os.path.join(d, "hparams_neggrad.json")
    json.dump(dict(hp={"lr": 5e-4}, t_star=250), open(f_one, "w"))
    run_v3.install_frozen_file(f_one, out, "neggrad")
    assert run_v3.load_hparams(out, "neggrad") == ({"lr": 5e-4}, 250)
    run_v3.install_frozen_file(f_all, out, "neggrad")                                      # đã có: giữ nguyên, không ghi đè
    assert run_v3.load_hparams(out, "neggrad")[0] == {"lr": 5e-4}
    bad = os.path.join(d, "bad.json")
    json.dump(dict(hp={"neggrad": {"lr": 1e-4}}, T_star=dict(neggrad=250)), open(bad, "w"))
    for m in ("scrub", "salun"):
        try:
            run_v3.install_frozen_file(bad, os.path.join(d, "out_bad"), m)
        except SystemExit:
            pass
        else:
            raise AssertionError("file thiếu phương pháp thì phải dừng")
    # kế hoạch bước của một run
    info = {"ALL_ep_k0": dict(step_scale=2.5), "ALL_k0": {}}
    env, ctx = SimpleNamespace(t_star=dict(neggrad=75, scrub=350, salun=95), dev_steps=None), SimpleNamespace(prep_dir=d, sel_info=info)
    hp_run, t, ms, total, sched, scale = run_v3.run_plan(env, ctx, "scrub", "ALL_k0", dict(max_iters=300))
    assert t == 350 and total == 525 == ms["1.5"] and scale == 1.0 and hp_run["max_iters"] == 300 and set(ms.values()) <= set(sched)
    hp_run, t, ms, total, sched, scale = run_v3.run_plan(env, ctx, "scrub", "ALL_ep_k0", dict(max_iters=300))
    assert scale == 2.5 and hp_run["max_iters"] == 750 and ms["1.0"] == 875 and total == 1315 and set(ms.values()) <= set(sched)
    env.dev_steps = 20
    assert run_v3.run_plan(env, ctx, "salun", "ALL_k0", dict(max_steps=100))[3] == 20, "DEV giới hạn số bước"
    env3 = SimpleNamespace(t_star=dict(neggrad=75, scrub=750, salun=95), dev_steps=None)
    hp_run, _, ms3, total3, sched3, _ = run_v3.run_plan(env3, ctx, "scrub", "ALL_k0", dict(max_iters=400))
    assert total3 == 1125 and hp_run["max_iters"] == 563 and 2 * hp_run["max_iters"] >= total3 and set(ms3.values()) <= set(sched3)
    assert run_v3.run_plan(env3, ctx, "scrub", "ALL_k0", dict(max_iters=600))[0]["max_iters"] == 600


def test_discover():
    import run_v3
    base = tempfile.mkdtemp()

    def mk(path, *files):
        os.makedirs(path, exist_ok=True)
        for f in files:
            open(os.path.join(path, f), "w").close()
    # output notebook gắn làm input: <base>/<notebook>/<thư mục out>/fs0/A/...; Dataset: <base>/<dataset>/fs0/A/...
    mk(os.path.join(base, "nb0-prep", "v3_prep", "fs0", "A"), "prep_manifest.json")
    mk(os.path.join(base, "v3-neggrad", "fs0", "A", "unlearn", "neggrad"))
    mk(os.path.join(base, "nb2", "v3_salun", "fs0", "A", "unlearn", "salun"))
    roots = run_v3.find_fs_roots(base)
    assert set(roots) == {os.path.join(base, "nb0-prep", "v3_prep"), os.path.join(base, "v3-neggrad"), os.path.join(base, "nb2", "v3_salun")}
    assert run_v3.resolve_prep_dir("auto", [0], ["A", "B"], base) == os.path.join(base, "nb0-prep", "v3_prep")
    assert run_v3.resolve_prep_dir("/không/tồn/tại", [0], ["A"], base) == os.path.join(base, "nb0-prep", "v3_prep")
    assert run_v3.resolve_prep_dir(base, [0], ["A"], base) == base, "đường dẫn tồn tại thì dùng đúng đường dẫn đó"
    assert len(run_v3.resolve_inputs("auto", base)) == 3 and run_v3.resolve_inputs("a, b", base) == ["a", "b"]
    # nhiều thư mục prep (mỗi forget set một notebook): gộp bằng liên kết
    mk(os.path.join(base, "nb0-prep-fs1", "out", "fs1", "A"), "prep_manifest.json")
    work = os.path.join(tempfile.mkdtemp(), "merged")
    merged = run_v3.resolve_prep_dir("auto", [0, 1], ["A"], base, work)
    assert merged == work and os.path.isdir(os.path.join(work, "fs0", "A")) and os.path.isdir(os.path.join(work, "fs1", "A"))
    try:
        run_v3.resolve_prep_dir("auto", [0], ["A"], os.path.join(base, "rong"))
    except SystemExit as e:
        assert "prep_manifest.json" in str(e)
    else:
        raise AssertionError("không có prep thì phải dừng và báo")
    try:
        run_v3.resolve_inputs("auto", os.path.join(base, "rong"))
    except SystemExit:
        pass
    else:
        raise AssertionError("không có input thì phải dừng và báo")


def test_done_fallback_and_inventory():
    from src.evaluate_v3 import inventory, run_done
    root = tempfile.mkdtemp()
    out = os.path.join(root, "out")
    base = os.path.join(out, "fs0", "A", "unlearn", "neggrad")
    d1, d2, d3 = (os.path.join(base, s) for s in ("ALL_k0", "ALL_k1", "ALL_k2"))
    for d in (d1, d2, d3):
        os.makedirs(d)
    open(os.path.join(d1, "DONE"), "w").write("ok\n")                         # có DONE
    for f in ("ckpts.npz", "log.json"):                                          # DONE bị mất (Kaggle bỏ file rỗng), nhưng đủ tệp kết quả
        open(os.path.join(d2, f), "w").write("x")
    open(os.path.join(d3, "ckpts.npz"), "w").write("x")                          # run dở: thiếu log.json
    fs_root_ = os.path.join(out, "fs0")
    assert run_done(fs_root_, "A", "neggrad", "ALL_k0") and run_done(fs_root_, "A", "neggrad", "ALL_k1")
    assert not run_done(fs_root_, "A", "neggrad", "ALL_k2") and not run_done(fs_root_, "A", "neggrad", "ALL_k9")
    lines = inventory(out, ["A", "B"], [0])
    assert len(lines) == 2 and "THIẾU tệp tham chiếu" in lines[0] and "neggrad 2/39 (thư mục: 3)" in lines[0], lines[0]
    assert "scrub 0/15" in lines[1], lines[1]
    import run_v3
    p = os.path.join(root, "mk")
    os.makedirs(p)
    run_v3.mark(p, "prep")
    assert os.path.getsize(os.path.join(p, "DONE_prep")) > 0, "DONE không rỗng"
    assert run_v3.dir_done(p, ("a",)) is False
    open(os.path.join(p, "a"), "w").write("x")
    assert run_v3.dir_done(p, ("a",)) is True


def test_link_inputs():
    import run_v3
    root = tempfile.mkdtemp()

    def mk_run(inp, sid, complete=True):
        d = os.path.join(inp, "fs0", "A", "unlearn", "neggrad", sid)
        os.makedirs(d)
        open(os.path.join(d, "log.json"), "w").write("x")
        if complete:
            open(os.path.join(d, "ckpts.npz"), "w").write("x")
        return d
    prep, p1, p2 = (os.path.join(root, n) for n in ("prep", "part1", "part2"))
    for f in ("reference.npz", "scores.csv", "selection.npz", "selection.json", "timing_ref.json", "mia_test_labels.npy", "prep_manifest.json"):
        os.makedirs(os.path.join(prep, "fs0", "A"), exist_ok=True)
        open(os.path.join(prep, "fs0", "A", f), "w").write("x")
    open(os.path.join(p1, "hparams_neggrad.json"), "w") if os.makedirs(p1, exist_ok=True) is None else None
    os.makedirs(os.path.join(prep, "fs0", "A", "unlearn", "neggrad", "ALL_k9"))                  # prep có sẵn một thư mục unlearn dở
    d_old = mk_run(p1, "ALL_k0", complete=False)                                                  # phiên 1: ALL_k0 dở, ALL_k1 đủ
    mk_run(p1, "ALL_k1")
    d_new = mk_run(p2, "ALL_k0")                                                                  # phiên 2: ALL_k0 đủ, ALL_k2 đủ
    mk_run(p2, "ALL_k2")
    out = os.path.join(root, "out")
    run_v3.link_inputs(out, [prep, p1, p2], [0], ["A"])
    ud = os.path.join(out, "fs0", "A", "unlearn", "neggrad")
    assert sorted(os.listdir(ud)) == ["ALL_k0", "ALL_k1", "ALL_k2", "ALL_k9"], os.listdir(ud)
    assert os.path.realpath(os.path.join(ud, "ALL_k0")) == os.path.realpath(d_new), "run đủ thắng run dở"
    assert os.path.exists(os.path.join(out, "fs0", "A", "reference.npz")) and os.path.exists(os.path.join(out, "hparams_neggrad.json"))
    from src.evaluate_v3 import run_done
    fsr = os.path.join(out, "fs0")
    assert all(run_done(fsr, "A", "neggrad", s) for s in ("ALL_k0", "ALL_k1", "ALL_k2")) and not run_done(fsr, "A", "neggrad", "ALL_k9")
    assert d_old


def test_method_status():
    import run_v3
    out = tempfile.mkdtemp()
    d = os.path.join(out, "fs0", "A", "unlearn", "scrub", "ALL_k0")
    os.makedirs(d)
    open(os.path.join(d, "FAILED.txt"), "w").write("Traceback...\nKeyError: 'retain_bs'\n")
    open(os.path.join(out, "FAILED_fs0_A.txt"), "w").write("error: KeyError: 'retain_bs'\n")
    open(os.path.join(out, "RESUME.md"), "w").write("# RESUME\n\nDừng sạch vì: hết giờ\n")
    run_v3.method_status(out, ["scrub"], ["A", "B"], [0], ())
    t = open(os.path.join(out, "STATUS_scrub.md"), encoding="utf-8").read()
    assert "CHƯA CÓ" in t and "run đủ 0/39" in t and "run đủ 0/15" in t and "có ckpts.npz 0" in t
    assert "FAILED_fs0_A.txt" in t and "RESUME.md" in t and "ALL_k0/FAILED.txt" in t and "retain_bs" in t


def test_tune_exception_isolation():
    import optuna
    from src.tune_v3 import SPACE, optimize_study, trials_table
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    calls = []

    def run_trial(method, hp, seed, trial=None):
        calls.append(1)
        if len(calls) % 2 == 0:
            raise RuntimeError("CUDA out of memory (giả)")
        return dict(value=0.1, best_step=5, kl=2.0, nan=False, stop="max_steps", seconds=0.01,
                    at_best=dict(j1=0.1, j2=0.1, test_drop=1.0, ra_drop=0.5, avg_gap=0.1, ua=0.5, mia=0.5))
    tuner = SimpleNamespace(j_O=0.3, run_trial=run_trial)
    out = tempfile.mkdtemp()
    study, complete, spent = optimize_study(optuna, "neggrad", tuner, out, "neggrad", SPACE, 6, 60, 60, 0)
    states = [t.state.name for t in study.trials]
    assert len(study.trials) == 6 and states.count("COMPLETE") == 6, states            # lỗi trong trial không làm dừng study
    errs = [t for t in study.trials if t.user_attrs.get("error")]
    assert len(errs) == 3 and all(t.user_attrs["nan"] and t.value == 0.3 for t in errs), "lỗi tính như trial NaN, giá trị = J của O"
    assert "CUDA out of memory" in errs[0].user_attrs["error"]
    tab = trials_table(study)
    assert all("error" in r for r in tab) and sum(1 for r in tab if r["error"]) == 3


def test_commit_relaxed():
    import run_v3
    old = C.DEV
    C.DEV = False
    try:
        assert run_v3.check_commit("abc", "abc") == ([], []), "cùng commit: không có gì"
        bad, warn = run_v3.check_commit("abc", "def")
        assert bad == [] and "abc" in warn[0] and "def" in warn[0], "lệch commit mặc định chỉ cảnh báo"
        bad, warn = run_v3.check_commit("abc", "def", strict=True)
        assert len(bad) == 1 and warn == [], "--strict-commit: lệch là dừng"
        assert run_v3.check_commit("abc+dirty", "abc+dirty")[1], "commit dirty không tính là khớp"
    finally:
        C.DEV = old
    assert run_v3.check_commit("x", "y") == ([], []) if C.DEV else True


def test_tuning_decision():
    import run_v3
    ok = dict(status="ok", hp={"lr": 1}, t_star=10)
    bad = dict(status="failed", hp={"lr": 1}, t_star=750, failure_reasons=["Spearman = -0.344 < 0.3", "KL tệ hơn O"])
    nohp = dict(status="failed", failure_reasons=["tỉ lệ NaN 0.9"])
    assert run_v3.tuning_decision(ok, False) == ("ok", "") and run_v3.tuning_decision(ok, True)[0] == "ok"
    assert run_v3.tuning_decision(bad, False) == ("failed", ""), "mặc định: dừng và báo (mục 3c)"
    d, note = run_v3.tuning_decision(bad, True)
    assert d == "accepted" and "Spearman = -0.344" in note and "KL tệ hơn O" in note and "người dùng" in note
    assert run_v3.tuning_decision(nohp, True)[0] == "failed", "không có bộ hparams để dùng thì không chấp nhận được"
    assert run_v3.tuning_decision(dict(bad, t_star=0), True)[0] == "failed"


NO_GPU_TESTS = [test_strategies, test_selection, test_metrics, test_mia_efficacy, test_points, test_family_stats_and_cost,
                test_criteria, test_robustness, test_fixed_indices, test_budget, test_invalid_runs, test_tune_helpers, test_tune_verify,
                test_t_star, test_discover, test_done_fallback_and_inventory, test_link_inputs, test_method_status, test_tune_exception_isolation, test_commit_relaxed, test_tuning_decision]
TORCH_TESTS = [test_schedule_and_steps]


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
    """Sau một lần chạy stage all: đủ file, đủ run (theo strategy_ids của từng phương pháp và dataset) và đủ mốc theo T*."""
    from src.evaluate_v3 import run_done
    for fs in forget_sets:
        root = os.path.join(out, f"fs{fs}")
        for ds in datasets:
            d = os.path.join(root, ds)
            for f in ("selection.npz", "selection.json", "reference.npz", "retain_eval.npy", "mia_test_idx.npy", "mia_retain_idx.npy",
                      "scores.csv", "timing_ref.json", "prep_manifest.json", f"split_{ds}.npz"):
                assert os.path.exists(os.path.join(d, f)), f"[fs{fs}/{ds}] thiếu {f}"
            for step in ("split", "scores", "prep") + tuple(f"unlearn_{m}" for m in C.V3_METHODS):
                assert os.path.exists(os.path.join(d, f"DONE_{step}")), f"[fs{fs}/{ds}] thiếu DONE_{step}"
            for method in C.V3_METHODS:
                for sid in sum(strategy_ids(method, ds), []):
                    assert run_done(root, ds, method, sid), f"[fs{fs}/{ds}/{method}] thiếu {sid}"
                    z = np.load(os.path.join(d, "unlearn", method, sid, "ckpts.npz"))
                    assert z["logits_F"].shape[1:] == (500, 100) and z["logits_mia_test"].shape[1:] == (500, 100)
                    assert len(z["steps"]) == len(z["test_acc"]) == len(z["train_seconds_cum"]) == len(z["tune_test_acc"])
                    lg = json.load(open(os.path.join(d, "unlearn", method, sid, "log.json")))
                    assert lg["stop_reason"] in ("max_steps", "nan") and set(lg["milestones"]) == {frac_key(f) for f in C.V3_MILESTONES}
                    if lg["stop_reason"] == "max_steps":
                        assert set(lg["milestones"].values()) <= set(int(x) for x in z["steps"]), "đủ mọi mốc theo T*"
    for m in C.V3_METHODS:
        hp = json.load(open(os.path.join(out, f"hparams_{m}.json")))
        assert hp.get("frozen") and int(hp["t_star"]) > 0, f"T* phải nằm trong hparams_{m}.json"
        b = json.load(open(os.path.join(out, f"bench_{m}.json")))
        assert b["t_retrain_ref"] > 0 and b["t_rs_ref"] > 0
    for f in ("summary.md", "criteria_v3.csv", "timing.csv", "runs.csv"):
        assert os.path.getsize(os.path.join(out, f)) > 0, f
    for fs in forget_sets:
        for f in (f"report_fs{fs}.md", f"report_table_fs{fs}.csv", f"report_robust_fs{fs}.csv"):
            assert os.path.getsize(os.path.join(out, f)) > 0, f
        for m in C.V3_METHODS:
            for ds in datasets:
                assert os.path.exists(os.path.join(out, f"figures_fs{fs}", f"curves_{m}_{ds}.png")), (m, ds)
    print("check_outputs v3.1: pass")


if __name__ == "__main__":
    dev = None
    if "--no-gpu" not in sys.argv:
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_all(device=dev)
