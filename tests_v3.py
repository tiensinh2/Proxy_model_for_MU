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
from src.evaluate_v3 import (ExpData, at_delta, boot_diff, boot_idx, cell_criteria, invalid_runs, t_select)  # noqa: E402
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
    p1, p2, p3 = strategy_ids()
    ids = p1 + p2
    assert len(ids) == 15 and len(set(ids)) == 15
    assert p3 == ["ALL_k1", "ALL_k2", "conf_O_k1", "conf_O_k2"], "ALL và conf_O thêm seed 1, 2 (mục 8)"
    assert len(strategy_ids(True)[2]) == 4 + 12
    assert family_of("ALL") == "ALL" and family_of("ALL_k1") == "ALL" and family_of("conf_O") == "conf_O"
    assert family_of("conf_O_k2") == "conf_O" and family_of("ORACLE") == "ORACLE"
    assert family_of("s_rs_k2") == "s_rs" and family_of("RAND_s_hybrid_k1") == "RAND_s_hybrid"
    assert family_of("s_hybrid_top100_k0") == "s_hybrid_top100"
    assert seed_of("ALL") == 0 and seed_of("ALL_k2") == 2 and seed_of("s_rs_k1") == 1
    assert len(C.V3_METHODS) * len(ids) * 2 == 90, "90 run của bước 2"
    assert len(C.V3_METHODS) * (len(ids) + len(p3)) * 2 == 114, "114 run sau bước 3"


def test_selection():
    df = _df()
    masks, info = make_selection(df)
    assert set(masks) == set(strategy_ids()[0] + strategy_ids()[1] + strategy_ids()[2])
    assert np.array_equal(masks["ALL_k1"], masks["ALL"]) and np.array_equal(masks["conf_O_k2"], masks["conf_O"])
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
    assert t_select("conf_O", ex) == (0.5, 0.5) and t_select("conf_O_k2", ex) == (0.5, 0.5)
    assert t_select("ALL_k1", ex) == (0.0, 0.0)
    one, three = t_select("s_rs_k1", ex)
    assert one == 220.0 + 0.5 and three == 630.0 + 3 * 0.5, (one, three)
    one, three = t_select("s_hybrid_k0", ex)
    assert one == 200.0 + 0.5 + 0.5 and three == 630.0 + 3 * 0.5 + 0.5, (one, three)


def test_criteria():
    rng = np.random.default_rng(4)
    ex = SimpleNamespace(kl0=np.full(250, 3.0), floor=np.full(250, 0.5), nT=250)
    idx = boot_idx(250, 300)
    nz = lambda m: m + rng.normal(0, 0.05, 250)                                           # noqa: E731
    stats = {"ALL": dict(kl_ps=nz(1.5), avg_gap=0.15, tunl_med=0.4),
             "ORACLE": dict(kl_ps=nz(0.8), avg_gap=0.08),
             "conf_O": dict(kl_ps=nz(2.0), avg_gap=0.20),
             "s_rs": dict(kl_ps=nz(1.2), avg_gap=0.10, cost1_med=0.25, tsel1_med=0.2, tunl_med=0.05),
             "RAND_s_rs": dict(kl_ps=nz(2.0), avg_gap=0.18),
             "s_hybrid": dict(kl_ps=nz(1.9), avg_gap=0.19),
             "RAND_s_hybrid": dict(kl_ps=nz(2.0), avg_gap=0.20)}
    cr = cell_criteria(stats, ex, idx, 0.10)
    r = cr["per_S"]["s_rs"]
    assert r["p1"] and r["p2"] and r["p3"] and r["passed"]        # KL(s_rs) < ALL and KL(s_rs) < RAND
    assert np.isclose(r["improve"], (2.0 - 1.2) / (2.0 - 0.8), atol=0.05)
    assert r["cost_ok"] and r["beneficial"] and cr["cell_beneficial"]
    assert not cr["per_S"]["s_hybrid"]["p1"]
    stats["s_rs"]["cost1_med"] = 0.31                              # vượt trần 0.30: P3 không đạt
    r = cell_criteria(stats, ex, idx, 0.10)["per_S"]["s_rs"]
    assert not r["p3"] and not r["passed"] and not r["beneficial"]
    stats["s_rs"]["cost1_med"] = 0.25
    stats["ALL"] = dict(kl_ps=nz(1.0), avg_gap=0.08, tunl_med=0.4)
    assert not cell_criteria(stats, ex, idx, 0.10)["per_S"]["s_rs"]["p1"]
    stats["ORACLE"] = dict(kl_ps=nz(2.5))
    cr = cell_criteria(stats, ex, idx, 0.10)
    assert cr["oracle_not_better"]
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
    from src.unlearn import ckpt_schedule, distill_kl, total_steps_of
    s = ckpt_schedule(10000)
    assert len(s) == C.V3_MAX_CKPT == 60
    assert s[:10] == list(range(1, 11)), "mỗi 1 bước trong 10 bước đầu"
    assert s[10:12] == [15, 20] and 100 in s and s[s.index(100) + 1] == 125, "mỗi 5 bước tới 100, sau đó mỗi 25"
    assert all(b > a for a, b in zip(s, s[1:])) and s[-1] == 100 + 25 * (60 - 28)
    assert ckpt_schedule(12) == list(range(1, 11)), "không vượt tổng số bước"
    assert ckpt_schedule(100)[-1] == 100 and len(ckpt_schedule(100)) == 28
    assert total_steps_of("neggrad", dict(max_steps=300)) == 300 and total_steps_of("salun", dict(max_steps=100)) == 100
    assert total_steps_of("scrub", dict(max_iters=300)) == 600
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
    mk("ALL", "max_steps", 20)
    mk("ORACLE", "nan", 12)                                   # NaN nhưng có checkpoint hữu hạn: vẫn INVALID
    mk("s_rs_k0", "retain_drop", 0)                           # 0 checkpoint: INVALID
    mk("s_rs_k1", "max_steps", 30)
    assert invalid_runs(root, "A", "neggrad") == (2, 4)
    assert invalid_runs(root, "B", "neggrad") == (0, 0)


NO_GPU_TESTS = [test_strategies, test_selection, test_metrics, test_mia_efficacy, test_at_delta, test_cost,
                test_criteria, test_fixed_indices, test_budget, test_invalid_runs, test_tune_helpers]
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
                          ta_idx_t=T(np.arange(0, 300)), mia_test_idx_t=T(np.arange(300, 400)),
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
    # NegGrad dừng khi retain acc giảm quá 5 điểm (kiểm tra tại mọi checkpoint)
    r = run_unlearn("neggrad", {**C.V3_HPARAMS["neggrad"], "lr": 5.0, "clip_norm": 1000.0}, ctx, mask, 0, total_steps=40)
    assert r["stop_reason"] in ("retain_drop", "nan", "max_steps")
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
    """Sau một lần chạy: đủ file và đủ run (19 chiến lược x 3 phương pháp x dataset x forget set)."""
    from src.evaluate_v3 import run_done
    for fs in forget_sets:
        root = os.path.join(out, f"fs{fs}")
        for ds in datasets:
            d = os.path.join(root, ds)
            for f in ("selection.npz", "selection.json", "reference.npz", "retain_eval.npy", "mia_test_idx.npy",
                      "mia_retain_idx.npy", "scores.csv", "timing_ref.json", f"split_{ds}.npz"):
                assert os.path.exists(os.path.join(d, f)), f"[fs{fs}/{ds}] thiếu {f}"
            for step in ("split", "scores", "unlearn_neggrad", "unlearn_scrub", "unlearn_salun",
                         "extra_neggrad", "extra_scrub", "extra_salun"):
                assert os.path.exists(os.path.join(d, f"DONE_{step}")), f"[fs{fs}/{ds}] thiếu DONE_{step}"
            for method in C.V3_METHODS:
                for sid in sum(strategy_ids(), []):
                    assert run_done(root, ds, method, sid), f"[fs{fs}/{ds}/{method}] thiếu {sid}"
                    z = np.load(os.path.join(d, "unlearn", method, sid, "ckpts.npz"))
                    assert z["logits_F"].shape[1:] == (500, 100) and z["logits_mia_test"].shape[1:] == (500, 100)
                    assert len(z["steps"]) == len(z["test_acc"]) == len(z["train_seconds_cum"])
    for f in ("summary.md", "criteria_v3.csv", "timing.csv", "hparams.json"):
        assert os.path.getsize(os.path.join(out, f)) > 0, f
    for fs in forget_sets:
        for f in (f"report_fs{fs}.md", f"report_table_fs{fs}.csv"):
            assert os.path.getsize(os.path.join(out, f)) > 0, f
        for m in C.V3_METHODS:
            assert os.path.exists(os.path.join(out, f"figures_fs{fs}", f"pareto_{m}.png")), m
    print("check_outputs v3: pass")


if __name__ == "__main__":
    dev = None
    if "--no-gpu" not in sys.argv:
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_all(device=dev)
