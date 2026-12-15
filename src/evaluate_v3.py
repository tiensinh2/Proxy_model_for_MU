"""v3.1: đánh giá. So sánh CHÍNH ở cùng TA drop (nội suy trên đường cong, delta = 3, q = 40%); so sánh phụ ở cùng số bước
(các mốc theo T*). Chỉ số chính KL(R||U); các chỉ số khác báo riêng với bảng dấu; Avg Gap chỉ là cột phụ. Chỉ cần CPU.

Mọi chiến lược trong cùng (dataset, phương pháp) chạy đúng cùng số bước T_max = 1.5 T*; hiệu số ghép cặp theo seed (seed unlearn i của S
ghép với seed i của ALL, conf_O, RAND), bootstrap 2000 lần theo mẫu F_test và theo seed.
"""
import json
import os

import numpy as np
import pandas as pd

from . import config as C
from .metrics_v3 import (activation_distance, js_divergence, leak_over_ps, leak_overforget, membership_auc,
                         mia_nonmember_flags)
from .schedule_v3 import frac_key
from .scores import kl_full, log_softmax
from .select_v3 import base_of, family_of, fam_q, load_selection, q_list, q_of, qpct, seed_of, strategy_ids

METHODS = C.V3_METHODS
MAIN_KEY = frac_key(C.V3_MAIN_MILESTONE)
KEYS = [frac_key(f) for f in C.V3_MILESTONES]
POINT_MAIN = ("delta", float(C.V3_DELTA_MAIN))
POINT_MS = ("ms", MAIN_KEY)
POINTS = [("delta", float(d)) for d in C.V3_INTERP_DELTAS] + [("ms", k) for k in KEYS]
PS_KEYS = ("kl", "js", "act", "ua", "mia", "leak", "over")                      # mảng theo mẫu của mỗi checkpoint
ARRAY_KEYS = tuple(f"{k}_ps" for k in PS_KEYS) + ("seeds", "cfg")
SIGN_METRICS = (("kl", "KL(R||U)"), ("leak", "Leak_KL"), ("over", "OverForget_KL"), ("js", "JS"), ("act", "activation dist"),
                ("gap_ua", "|ΔUA|"), ("gap_mia", "|ΔMIA|"), ("gap_ra", "|ΔRA|"), ("gap_ta", "|ΔTA|"))


def point_label(pt):
    return f"TA drop {pt[1]:g}" if pt[0] == "delta" else f"{pt[1]} T*"


def point_key(pt):
    return f"d{pt[1]:g}" if pt[0] == "delta" else f"m{pt[1]}"


def all_sids(method=None, exp=None, extras=False):
    return sum(strategy_ids(method, exp, extras), [])


def cell_dir(root, exp, method):
    return os.path.join(root, exp, "unlearn", method)


def run_path(root, exp, method, sid):
    return os.path.join(cell_dir(root, exp, method), sid)


def run_done(root, exp, method, sid):
    """Run đã xong: có file DONE, hoặc (khi DONE bị mất, ví dụ Kaggle bỏ qua file rỗng lúc tạo Dataset) có đủ ckpts.npz và log.json,
    vì pipeline ghi hai file này trước DONE."""
    d = run_path(root, exp, method, sid)
    return os.path.exists(os.path.join(d, "DONE")) or (os.path.exists(os.path.join(d, "ckpts.npz")) and os.path.exists(os.path.join(d, "log.json")))


def inventory(out, datasets, forget_sets, extras=False):
    """Kiểm kê dữ liệu sẵn có (stage report): dòng mô tả mỗi (forget set, dataset): có tham chiếu và tập chọn không, mỗi phương pháp có bao nhiêu
    thư mục run và bao nhiêu run đủ. Dùng để biết vì sao một ô không có dữ liệu."""
    lines = []
    for fs in forget_sets:
        root = os.path.join(out, f"fs{fs}")
        for exp in datasets:
            d = os.path.join(root, exp)
            miss = [f for f in ("reference.npz", "selection.npz", "scores.csv", "timing_ref.json", "selection.json", "mia_test_labels.npy")
                    if not os.path.exists(os.path.join(d, f))]
            parts = []
            for m in METHODS:
                sids = all_sids(m, exp, extras)
                cd = cell_dir(root, exp, m)
                n_dir = len(os.listdir(cd)) if os.path.isdir(cd) else 0
                n_ok = sum(run_done(root, exp, m, s) for s in sids)
                parts.append(f"{m} {n_ok}/{len(sids)} (thư mục: {n_dir})")
            lines.append(f"[fs{fs}/{exp}] " + ("THIẾU tệp tham chiếu của prep: " + ", ".join(miss) + "; " if miss else "tham chiếu prep đủ; ")
                         + "run đủ: " + ", ".join(parts))
    return lines


def load_run(root, exp, method, sid):
    if not run_done(root, exp, method, sid):
        return None
    z = np.load(os.path.join(run_path(root, exp, method, sid), "ckpts.npz"))
    r = {k: z[k] for k in z.files}
    with open(os.path.join(run_path(root, exp, method, sid), "log.json")) as fh:
        r["log"] = json.load(fh)
    return r


def _acc(logits, y):
    return (np.asarray(logits).argmax(1) == np.asarray(y)).astype(float)


class ExpData:
    """Tham chiếu của một dataset: O, R, R2 (logits F, logits MIA, TA, RA), nhãn, nhóm need, tập test, bộ chọn, thời gian.
    R và R2 chỉ dùng để ĐÁNH GIÁ."""

    def __init__(self, root, exp):
        d = os.path.join(root, exp)
        self.exp = exp
        z = np.load(os.path.join(d, "reference.npz"))
        names = ("O", "R", "R2")
        self.logits = {k: z["logits_F"][i].astype(np.float64) for i, k in enumerate(names)}
        self.mia_test = {k: z["logits_mia_test"][i].astype(np.float64) for i, k in enumerate(names)}
        self.mia_ret = {k: z["logits_mia_retain"][i].astype(np.float64) for i, k in enumerate(names)}
        self.ta = {k: float(z["test_acc"][i]) for i, k in enumerate(names)}
        self.ra = {k: float(z["retain_acc"][i]) for i, k in enumerate(names)}
        sc = pd.read_csv(os.path.join(d, "scores.csv"))
        self.y = sc["y_train"].to_numpy()
        self.y_clean = sc["y_clean"].to_numpy()
        self.need = sc["s_main"].to_numpy() >= C.V3_NEED_TAU
        self.test = (sc["split"] == "test").to_numpy()
        self.masks = load_selection(d)
        with open(os.path.join(d, "selection.json")) as fh:
            self.sel_info = json.load(fh)
        t = self.test
        self.need_t = self.need[t].astype(float)
        self.R, self.O, self.R2 = self.logits["R"], self.logits["O"], self.logits["R2"]
        self.kl0 = kl_full(self.R, self.O)[t]                     # điểm xuất phát (U = O)
        self.floor = kl_full(self.R, self.R2)[t]                  # sàn nhiễu (R2 coi như U)
        self.nT = int(t.sum())
        self.timing = json.load(open(os.path.join(d, "timing_ref.json")))
        self.mia_y = np.load(os.path.join(d, "mia_test_labels.npy"))
        self.R_ref = None
        none = np.zeros(len(t), bool)
        self.R_ref = self.metrics(self.R, self.mia_test["R"], self.mia_ret["R"], self.ta["R"], self.ra["R"], none, ref=None)[0]
        self.ua_ps_R, self.mia_ps_R = self.per_sample(self.R, self.mia_test["R"], self.mia_ret["R"])
        self.ref_metrics = {}
        for k in names:
            self.ref_metrics[k] = self.metrics(self.logits[k], self.mia_test[k], self.mia_ret[k], self.ta[k], self.ra[k], none)[0]

    # ------------------------------------------------------------------
    def per_sample(self, U, mia_t, mia_r):
        """UA (1 - đúng) và cờ MIA 'không thuộc train' của từng mẫu F_test (để bootstrap theo mẫu)."""
        t = self.test
        ua = 1.0 - _acc(U[t], self.y[t])
        mia = mia_nonmember_flags(mia_r, mia_t, U[t]).astype(float)
        return ua, mia

    def metrics_ps(self, U, mia_t, mia_r, ta, ra, sel, ref="R"):
        """Chỉ số của một model/checkpoint trên TOÀN BỘ F_test (và tách selected/unselected/need/noneed) + mảng theo mẫu."""
        t = self.test
        yt, yc, ut = self.y[t], self.y_clean[t], U[t]
        acc = _acc(ut, yt)
        out = dict(ta=ta, ra=ra)
        out["forget_acc"] = float(acc.mean())
        out["ua"] = 1.0 - out["forget_acc"]                       # UA = 1 - forget acc (quy ước SalUn)
        out["forget_acc_clean"] = float(_acc(ut, yc).mean()) if self.exp == "B" else float("nan")
        sel_t, need_t = sel[t], self.need[t]
        for nm, m in (("selected", sel_t), ("unselected", ~sel_t), ("need", need_t), ("noneed", ~need_t)):
            out[f"forget_acc_{nm}"] = float(acc[m].mean()) if m.any() else float("nan")
            out[f"ua_{nm}"] = 1.0 - out[f"forget_acc_{nm}"] if m.any() else float("nan")
        flags = mia_nonmember_flags(mia_r, mia_t, ut).astype(float)
        out["mia"] = float(flags.mean())                           # tỉ lệ F_test bị phân loại "không thuộc train"
        kl_ps = kl_full(self.R, U)[t]
        out["kl"] = float(kl_ps.mean())
        out["kl_need"] = float(kl_ps[need_t].mean()) if need_t.any() else float("nan")
        out["kl_noneed"] = float(kl_ps[~need_t].mean()) if (~need_t).any() else float("nan")
        out["leak"], out["over"] = leak_overforget(self.R[t], ut, yt, need_t)
        js_ps = js_divergence(self.R[t], ut)
        act_ps = activation_distance(self.R[t], ut)
        out["js"], out["act_dist"] = float(js_ps.mean()), float(act_ps.mean())
        leak_ps, over_ps = leak_over_ps(self.R[t], ut, yt)
        if ref is not None and self.R_ref is not None:
            r = self.R_ref
            out["gap_ua"], out["gap_ra"] = abs(out["ua"] - r["ua"]), abs(out["ra"] - r["ra"])
            out["gap_ta"], out["gap_mia"] = abs(out["ta"] - r["ta"]), abs(out["mia"] - r["mia"])
            out["avg_gap"] = float(np.mean([out["gap_ua"], out["gap_ra"], out["gap_ta"], out["gap_mia"]]))
        ps = dict(kl=kl_ps, js=js_ps, act=act_ps, ua=1.0 - acc, mia=flags, leak=leak_ps, over=over_ps)
        return out, ps

    def metrics(self, U, mia_t, mia_r, ta, ra, sel, ref="R"):
        out, ps = self.metrics_ps(U, mia_t, mia_r, ta, ra, sel, ref)
        return out, ps["kl"]

    def auroc_membership(self, U, mia_t, mask):
        """Membership AUROC (loss) của mẫu F_test KHÔNG được chọn so với 500 mẫu MIA-test (nhãn sạch); 0.5 = không phân biệt."""
        fl = -log_softmax(U, axis=1)[np.arange(len(self.y)), self.y]
        lt = -log_softmax(mia_t, axis=1)[np.arange(len(self.mia_y)), self.mia_y]
        return membership_auc(fl[~mask & self.test], lt)


# ============================================================================
# Phân tích từng run: chuỗi theo checkpoint, mảng theo mẫu, rồi nội suy tại một điểm
# ============================================================================
def tune_drop(run):
    """TA drop (điểm phần trăm) theo từng checkpoint, đo trên tune_test_idx (2,000 mẫu, không phải test báo cáo).
    Nếu run không có TA trên tune_test thì dùng TA báo cáo."""
    a = run.get("tune_test_acc")
    if a is None or np.isnan(np.asarray(a, float)).any():
        a = run["test_acc"]
    a = np.asarray(a, float)
    return (a[0] - a) * 100


def analyze_run(run, ex, sel):
    """Mọi thứ cần từ một run, tính một lần (đọc đĩa một lần): chuỗi chỉ số, mảng theo mẫu và TA drop theo checkpoint."""
    n = len(run["steps"])
    rows, ps_rows = [], {k: [] for k in PS_KEYS}
    for c in range(n):
        U = run["logits_F"][c].astype(np.float64)
        mt, mr = run["logits_mia_test"][c].astype(np.float64), run["logits_mia_retain"][c].astype(np.float64)
        m, ps = ex.metrics_ps(U, mt, mr, float(run["test_acc"][c]), float(run["retain_acc"][c]), sel)
        m["auroc_unsel"] = ex.auroc_membership(U, mt, sel)
        rows.append(m)
        for k in PS_KEYS:
            ps_rows[k].append(ps[k])
    S = {k: np.array([r.get(k, np.nan) for r in rows], float) for k in rows[0]}
    PS = {k: np.stack(v) for k, v in ps_rows.items()}
    ta0, ra0 = float(run["test_acc"][0]), float(run["retain_acc"][0])
    return dict(log=run["log"], steps=np.asarray(run["steps"], float), S=S, PS=PS, drop=tune_drop(run),
                test_drop=(ta0 - np.asarray(run["test_acc"], float)) * 100,
                retain_drop=(ra0 - np.asarray(run["retain_acc"], float)) * 100,
                tsec=np.asarray(run["train_seconds_cum"], float))


def analyze_cell(root, exp, method, ex, extras=False):
    """{sid: phân tích} cho các run đã xong của một ô (dataset, phương pháp)."""
    out = {}
    for sid in all_sids(method, exp, extras):
        r = load_run(root, exp, method, sid)
        if r is None:
            continue
        out[sid] = analyze_run(r, ex, ex.masks[sid])
        del r
    return out


def locate(an, point):
    """(c0, c1, w): điểm nằm giữa checkpoint c0 và c1 với trọng số w cho c1. 'delta': điểm ĐẦU TIÊN đường cong TA drop chạm delta
    (nội suy tuyến tính, không ngoại suy); 'ms': mốc theo T* (c0 = c1). None nếu chưa tới (not_reached)."""
    kind, val = point
    if kind == "ms":
        step = an["log"].get("milestones", {}).get(val)
        w = np.where(an["steps"] == step)[0] if step is not None else []
        return (int(w[0]), int(w[0]), 0.0) if len(w) else None
    d = an["drop"]
    c = next((i for i in range(1, len(d)) if d[i] >= val - 1e-9), None)
    if c is None:
        return None
    x0, x1 = d[c - 1], d[c]
    w = 1.0 if x1 <= x0 else float(min(max((val - x0) / (x1 - x0), 0.0), 1.0))
    return c - 1, c, w


def at_point(an, point):
    loc = locate(an, point)
    if loc is None:
        return None
    c0, c1, w = loc
    mix = lambda a: float((1 - w) * a[c0] + w * a[c1])                                # noqa: E731
    out = {k: mix(v) for k, v in an["S"].items()}
    for k, v in an["PS"].items():
        out[f"{k}_ps"] = (1 - w) * v[c0] + w * v[c1]
    out.update(step=mix(an["steps"]), ta_drop_tune=mix(an["drop"]), test_drop=mix(an["test_drop"]),
               retain_drop=mix(an["retain_drop"]), t_unlearn=mix(an["tsec"]))
    return out


# ============================================================================
# Chi phí
# ============================================================================
def t_retrain_of(ex, bench, method):
    """T_retrain = t_retrain_ref đo trên GPU của phiên chạy phương pháp (bench). Không có bench thì dùng thời gian train R của nb0
    và gắn cờ (không so được giữa các GPU)."""
    b = (bench or {}).get(method)
    if b and b.get("t_retrain_ref"):
        return float(b["t_retrain_ref"]), True
    return float(ex.timing["train_R"]), False


def t_select(sid, ex, bench, method):
    """(một seed, ba seed) thời gian chọn, giây, theo t_rs_ref của phiên. ALL/RAND = 0; conf_O = suy luận O; s_rs = train R_s + suy luận R_s;
    s_hybrid = thêm suy luận O."""
    fam = base_of(sid)
    tm = ex.timing
    if fam in ("ALL", "ALL_ep", "RAND"):
        return 0.0, 0.0
    if fam == "conf_O":
        return tm["infer_O"], tm["infer_O"]
    b = (bench or {}).get(method)
    if b and b.get("t_rs_ref"):
        t_rs = float(b["t_rs_ref"])
    else:
        vals = [float(v) for v in tm["train_rs"].values()]
        t_rs = float(np.mean(vals))
    extra_o = tm["infer_O"] if fam == "s_hybrid" else 0.0
    return t_rs + tm["infer_Rs"] + extra_o, 3 * t_rs + 3 * tm["infer_Rs"] + extra_o


def invalid_runs(root, exp, method, extras=False):
    """(số run NaN hoặc 0 checkpoint, số run đã xong) của một ô; ghi `INVALID (n/N run NaN)` ở summary."""
    n_bad = n = 0
    for sid in all_sids(method, exp, extras):
        p = os.path.join(run_path(root, exp, method, sid), "log.json")
        if run_done(root, exp, method, sid) and os.path.exists(p):
            lg = json.load(open(p))
            n += 1
            n_bad += int(lg.get("stop_reason") == "nan" or lg.get("n_ckpt", 0) == 0)
    return n_bad, n


def _hp_cols(hp, method):
    """Các cột cấu hình bắt buộc của runs.csv và report_table (mục 5)."""
    return dict(lr=hp.get("lr"), momentum=hp.get("momentum"), wd=hp.get("weight_decay"), clip=hp.get("clip_norm"),
                bn_mode=hp.get("bn_mode"),
                ratio_or_alpha=hp.get("ratio") if method == "salun" else (hp.get("alpha") if method == "scrub" else float("nan")))


def family_stats(an, fam, point, ex, method, bench=None, extras=False):
    """Gộp các seed của một chiến lược tại một điểm (TA drop delta hoặc mốc theo T*). Giữ mảng theo seed (K, nT) để so ghép cặp."""
    sids = [s for s in all_sids(method, ex.exp, extras) if family_of(s) == fam]
    runs = [(s, an[s]) for s in sids if s in an]
    ok = [(s, r, at_point(r, point)) for s, r in runs]
    ok = [(s, r, a) for s, r, a in ok if a is not None]
    out = dict(family=fam, n_total=len(sids), n_runs=len(runs), n_reached=len(ok), point=point_key(point))
    if not ok:
        return out
    ok.sort(key=lambda x: seed_of(x[0]))
    out["seeds"] = [seed_of(s) for s, _, _ in ok]
    for k in PS_KEYS:
        out[f"{k}_ps"] = np.stack([a[f"{k}_ps"] for _, _, a in ok])
    out["gap_ra_seeds"] = np.array([a["gap_ra"] for _, _, a in ok])
    out["gap_ta_seeds"] = np.array([a["gap_ta"] for _, _, a in ok])
    seed_kl = [a["kl"] for _, _, a in ok]
    out["kl_min"], out["kl_max"] = min(seed_kl), max(seed_kl)
    for k in [k for k in ok[0][2] if not k.endswith("_ps")]:
        v = np.array([a[k] for _, _, a in ok], float)
        out[k] = float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan")
        out[k + "_std"] = float(np.nanstd(v)) if not np.all(np.isnan(v)) else float("nan")
    out["n_sel_test"] = float(np.mean([(ex.masks[s] & ex.test).sum() for s, _, _ in ok]))
    lg0 = ok[0][1]["log"]
    fam_is_sel = base_of(fam) in ("s_rs", "s_hybrid", "conf_O", "RAND")
    cfg = dict(q=q_of(fam), seed_rs=",".join(str(seed_of(s)) for s, _, _ in ok) if base_of(fam) in ("s_rs", "s_hybrid") else "",
               seed_unlearn=",".join(str(seed_of(s)) for s, _, _ in ok), t_star=lg0.get("t_star"),
               steps=float(np.mean([a["step"] for _, _, a in ok])),
               ta_drop_tune=float(np.mean([a["ta_drop_tune"] for _, _, a in ok])),
               stop_reason=",".join(sorted({r["log"].get("stop_reason", "") for _, r, _ in ok})),
               gpu_name=lg0.get("gpu", ""), selected=bool(fam_is_sel))
    cfg.update(_hp_cols(lg0.get("hp", {}), method))
    t_re, bench_ok = t_retrain_of(ex, bench, method)
    cfg["t_retrain_ref"] = t_re
    cfg["t_retrain_from_bench"] = bench_ok
    out["cfg"] = cfg
    tot1, tot3, sel1, sel3, unl = [], [], [], [], []
    for s, _, a in ok:
        a1, a3 = t_select(s, ex, bench, method)
        tot1.append((a1 + a["t_unlearn"]) / t_re)
        tot3.append((a3 + a["t_unlearn"]) / t_re)
        sel1.append(a1 / t_re)
        sel3.append(a3 / t_re)
        unl.append(a["t_unlearn"] / t_re)
    out.update(cost1_med=float(np.median(tot1)), cost1_min=min(tot1), cost1_max=max(tot1),
               cost3_med=float(np.median(tot3)), cost3_min=min(tot3), cost3_max=max(tot3),
               tsel1_med=float(np.median(sel1)), tsel3_med=float(np.median(sel3)), tunl_med=float(np.median(unl)))
    return out


# ============================================================================
# Bootstrap theo mẫu F_test và theo seed, ghép cặp
# ============================================================================
class Boot:
    """2000 lần lấy mẫu lại theo mẫu F_test (chung cho mọi so sánh) và theo seed (chung cho mọi so sánh cùng số seed).
    Dòng 0 là dữ liệu gốc (không lấy mẫu lại)."""

    def __init__(self, n, B, seed=C.BOOT_SEED):
        rng = np.random.default_rng(seed)
        self.n, self.B, self.seed = n, B, seed
        self.idx = np.vstack([np.arange(n), rng.integers(0, n, size=(B, n))])
        self._seeds = {}

    def seeds(self, K):
        if K not in self._seeds:
            rng = np.random.default_rng(self.seed + 7919 * K)
            self._seeds[K] = np.vstack([np.arange(K), rng.integers(0, K, size=(self.B, K))])
        return self._seeds[K]


def boot_idx(n, B, seed=C.BOOT_SEED):
    return Boot(n, B, seed)


def _ci(d):
    lo, hi = np.percentile(d[1:], C.CI)
    return float(d[0]), float(lo), float(hi)


def _seed_mean(per, boot):
    """per: (K, B + 1) giá trị mỗi seed ở mỗi lần lấy mẫu lại theo mẫu -> trung bình qua seed được lấy mẫu lại -> (B + 1,)."""
    K = per.shape[0]
    sidx = boot.seeds(K)
    return per[sidx.T, np.arange(per.shape[1])[None, :]].mean(0)


def boot_series(a, boot):
    """Trung bình theo mẫu rồi theo seed của một mảng (K, n) ở từng lần lấy mẫu lại -> (B + 1,)."""
    a = np.atleast_2d(np.asarray(a, float))
    return _seed_mean(a[:, boot.idx].mean(2), boot)


def boot_diff(a, b, boot):
    """Hiệu số trung bình (a - b) ghép cặp theo mẫu và theo seed; (điểm, cận dưới, cận trên). a, b: (K, n) hoặc (n,)."""
    return _ci(boot_series(np.atleast_2d(a) - np.atleast_2d(b), boot))


def _common(a, b):
    return sorted(set(a["seeds"]) & set(b["seeds"]))


def _sub(st, seeds):
    ix = [st["seeds"].index(s) for s in seeds]
    d = {f"{k}_ps": st[f"{k}_ps"][ix] for k in PS_KEYS}
    d["gap_ra_seeds"], d["gap_ta_seeds"] = st["gap_ra_seeds"][ix], st["gap_ta_seeds"][ix]
    return d


def metric_series(name, sub, ex, boot):
    """Giá trị của chỉ số `name` cho từng seed ở từng lần lấy mẫu lại theo mẫu F_test -> (K, B + 1). Chỉ số càng thấp càng tốt
    (khoảng cách tới R)."""
    idx = boot.idx
    K, B1 = sub["kl_ps"].shape[0], idx.shape[0]
    if name in ("kl", "js", "act"):
        return sub[f"{name}_ps"][:, idx].mean(2)
    if name in ("leak", "over"):
        grp = ex.need_t if name == "leak" else 1.0 - ex.need_t
        num = (sub[f"{name}_ps"] * grp[None, :])[:, idx].sum(2)
        den = grp[idx].sum(1)[None, :]
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)
    if name == "gap_ua":
        return np.abs(sub["ua_ps"][:, idx].mean(2) - ex.ua_ps_R[idx].mean(1)[None, :])
    if name == "gap_mia":
        return np.abs(sub["mia_ps"][:, idx].mean(2) - ex.mia_ps_R[idx].mean(1)[None, :])
    if name == "gap_ra":
        return np.repeat(sub["gap_ra_seeds"][:, None], B1, axis=1)
    if name == "gap_ta":
        return np.repeat(sub["gap_ta_seeds"][:, None], B1, axis=1)
    raise ValueError(name)


def paired_metric(a, b, name, ex, boot):
    """Hiệu số (a - b) của chỉ số `name`, ghép cặp theo seed chung; (điểm, cận dưới, cận trên). None nếu không có seed chung."""
    common = _common(a, b)
    if not common:
        return None
    A, B = _sub(a, common), _sub(b, common)
    d = _seed_mean(metric_series(name, A, ex, boot) - metric_series(name, B, ex, boot), boot)
    return _ci(d)


def verdict(ci):
    """Thấp hơn = tốt hơn (khoảng cách tới R): 'better' nếu cận trên < 0, 'worse' nếu cận dưới > 0, còn lại 'same'."""
    if ci is None or any(np.isnan(x) for x in ci):
        return "n/a"
    return "better" if ci[2] < 0 else ("worse" if ci[1] > 0 else "same")


# ============================================================================
# Tiêu chí P1-P4, bảng dấu, độ vững
# ============================================================================
def cell_criteria(stats, stats_ms, ex, boot, q=None):
    """Một ô (dataset, phương pháp) ở delta chính và q chính. `stats`: họ chiến lược tại delta chính; `stats_ms`: tại mốc 1.0 T*
    (chi phí, mục 7b). Chỉ số chính KL(R||U); 'hơn' = hiệu số ghép cặp (theo seed và theo mẫu F_test) có cận trên của CI < 0.
    P1: hơn ALL. P2: hơn RAND cùng q. P3: T_total/T_retrain <= 0.30 (ở 1.0 T*). P4 (báo cáo): hơn conf_O. Ô đạt khi P1, P2, P3 đúng.
    Bảng dấu: với mỗi chỉ số, S tốt hơn / ngang / tệ hơn ALL (chỉ số càng thấp càng gần R)."""
    q = C.V3_Q_MAIN if q is None else q
    out = dict(q=q, kl0=float(ex.kl0.mean()), floor=float(ex.floor.mean()), per_S={}, notes=[])
    out["gap"] = out["kl0"] - out["floor"]
    if out["gap"] <= 0:
        out["notes"].append("KL(R||O) không lớn hơn sàn nhiễu: không có khoảng cách để cải thiện")

    def have(f):
        return "kl_ps" in stats.get(f, {})
    fa, fr, fc = "ALL", fam_q("RAND", q), fam_q("conf_O", q)
    miss = [f for f in (fa, fr, fc) if not have(f)]
    for S in ("s_rs", "s_hybrid"):
        fs = fam_q(S, q)
        r = dict(S=S, family=fs)
        miss_S = miss + ([fs] if not have(fs) else [])
        if miss_S:
            r.update(evaluable=False, passed=False, why=f"chưa có run tới delta {C.V3_DELTA_MAIN:g} hoặc thiếu run: {sorted(set(miss_S))}")
            out["per_S"][S] = r
            continue
        s, al, rd, co = stats[fs], stats[fa], stats[fr], stats[fc]
        cmp = {n: paired_metric(s, o, "kl", ex, boot) for n, o in (("all", al), ("rand", rd), ("conf", co))}
        if any(v is None for v in cmp.values()):
            r.update(evaluable=False, passed=False, why="không có seed chung giữa S và chiến lược so sánh")
            out["per_S"][S] = r
            continue
        r["d_all"], r["d_rand"], r["d_conf"] = cmp["all"], cmp["rand"], cmp["conf"]
        r["n_seeds"] = min(len(_common(s, o)) for o in (al, rd, co))
        r["p1"] = bool(r["d_all"][2] < 0)
        r["p2"] = bool(r["d_rand"][2] < 0)
        r["p4_better_than_conf"] = bool(r["d_conf"][2] < 0)
        r["sign_ci"] = {m: paired_metric(s, al, m, ex, boot) for m, _ in SIGN_METRICS}
        r["sign"] = {m: verdict(ci) for m, ci in r["sign_ci"].items()}
        r["sign_rand"] = {m: verdict(paired_metric(s, rd, m, ex, boot)) for m, _ in SIGN_METRICS}
        sm, am = stats_ms.get(fs, {}), stats_ms.get(fa, {})
        r["cost1"] = sm.get("cost1_med", float("nan"))                 # mục 7b: P3 ở mốc 1.0 T*
        r["cost3"] = sm.get("cost3_med", float("nan"))
        r["cost_all"] = am.get("cost1_med", float("nan"))
        r["cost_x_all"] = float(r["cost1"] / r["cost_all"]) if r["cost_all"] and r["cost_all"] > 0 else float("nan")
        r["cost_ok"] = bool(r["cost1"] <= C.V3_COST_MAX) if not np.isnan(r["cost1"]) else False
        r["p3"] = r["cost_ok"]
        if "tunl_med" in sm and "tunl_med" in am:                       # T_select + T_unlearn(U) < T_unlearn(ALL)?
            r["cheaper_than_all"] = bool(sm["tsel1_med"] + sm["tunl_med"] < am["tunl_med"])
        r["evaluable"] = True
        r["passed"] = bool(r["p1"] and r["p2"] and r["p3"])
        r["beneficial"] = r["passed"]
        r["only_some_metrics"] = bool((not r["p1"]) and any(v == "better" for m, v in r["sign"].items() if m != "kl"))
        out["per_S"][S] = r
    ev = [r for r in out["per_S"].values() if r["evaluable"]]
    out["evaluable"] = bool(ev)
    out["cell_pass"] = any(r["passed"] for r in ev)
    out["cell_beneficial"] = out["cell_pass"]
    # kết cục (mục 6): (b) không hơn ALL, (c) hơn ALL nhưng không hơn RAND, (d) hơn ALL nhưng không hơn conf_O, (e) chỉ hơn ở vài chỉ số
    out["outcome_b"] = bool(ev) and not any(r["p1"] for r in ev)
    out["outcome_c"] = bool(ev) and any(r["p1"] for r in ev) and not any(r["p1"] and r["p2"] for r in ev)
    out["outcome_d"] = bool(ev) and any(r["p1"] for r in ev) and not any(r["p1"] and r["p4_better_than_conf"] for r in ev)
    out["outcome_e"] = bool(ev) and any(r["only_some_metrics"] for r in ev)
    return out


def robustness_rows(an, ex, boot, method, fs, exp, bench=None, extras=False):
    """Độ vững (báo cáo, không phải tiêu chí): lặp lại P1 (hơn ALL theo KL) ở delta in {2, 5} (q chính), q in {20, 60}% (delta chính) và ở
    mốc 1.0 T* (q chính)."""
    qs = q_list(method, exp, extras)
    conds = [("delta", ("delta", float(d)), C.V3_Q_MAIN) for d in C.V3_ROBUST_DELTAS] + \
            [("q", POINT_MAIN, q) for q in C.V3_ROBUST_QS if q in qs] + [("ms", POINT_MS, C.V3_Q_MAIN)]
    rows = []
    for kind, pt, q in conds:
        al = family_stats(an, "ALL", pt, ex, method, bench, extras)
        for S in ("s_rs", "s_hybrid"):
            row = dict(forget_set=fs, dataset=exp, method=method, S=S, condition=f"{kind}: {point_label(pt)}, q={qpct(q)}%",
                       point=point_key(pt), q=q, p1=None, direction_ok=None, kl_diff=float("nan"), lo=float("nan"), hi=float("nan"))
            st = family_stats(an, fam_q(S, q), pt, ex, method, bench, extras)
            if "kl_ps" in al and "kl_ps" in st:
                ci = paired_metric(st, al, "kl", ex, boot)
                if ci is not None:
                    row.update(kl_diff=ci[0], lo=ci[1], hi=ci[2], p1=bool(ci[2] < 0), direction_ok=bool(ci[0] < 0))
            rows.append(row)
    return rows


# ============================================================================
# Hình và bảng
# ============================================================================
CURVE_METRICS = (("kl", "KL(R || U), F_test"), ("forget_acc", "forget acc (F_test)"), ("leak", "Leak_KL"),
                 ("over", "OverForget_KL"), ("mia", "MIA"), ("act_dist", "activation distance"))


def curve_families(q):
    return ["ALL", fam_q("s_rs", q), fam_q("s_hybrid", q), fam_q("conf_O", q), fam_q("RAND", q)]


def make_figures(fig_dir, cells, extras=False):
    """cells: {(exp, method): (ex, an)}. Mỗi (phương pháp, dataset) một hình: hàng trên theo số bước, hàng dưới theo TA drop
    (tune_test); mỗi chiến lược (ở q chính) một đường (trung bình 3 seed) kèm vùng min-max giữa seed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    for (exp, method), (ex, an) in cells.items():
        fig, axes = plt.subplots(2, len(CURVE_METRICS), figsize=(3.9 * len(CURVE_METRICS), 7.2), squeeze=False)
        for fam in curve_families(C.V3_Q_MAIN):
            runs = [an[s] for s in all_sids(method, exp, extras) if family_of(s) == fam and s in an]
            if not runs:
                continue
            n = max(len(r["steps"]) for r in runs)

            def stack(get):
                return np.stack([np.pad(np.asarray(get(r), float), (0, n - len(get(r))), constant_values=np.nan) for r in runs])
            steps, drop = np.nanmean(stack(lambda r: r["steps"]), 0), np.nanmean(stack(lambda r: r["drop"]), 0)
            order = np.argsort(drop, kind="stable")
            for j, (k, _) in enumerate(CURVE_METRICS):
                Y = stack(lambda r: r["S"][k])
                mean, lo, hi = np.nanmean(Y, 0), np.nanmin(Y, 0), np.nanmax(Y, 0)
                ls = "--" if fam.startswith("RAND") else "-"
                axes[0][j].plot(steps, mean, ls=ls, label=fam)
                axes[0][j].fill_between(steps, lo, hi, alpha=0.12)
                axes[1][j].plot(drop[order], mean[order], ls=ls, marker=".", ms=3, label=fam)
                axes[1][j].fill_between(drop[order], lo[order], hi[order], alpha=0.12)
        ms = next((r["log"].get("milestones") for r in an.values() if r["log"].get("milestones")), {})
        for j, (k, lab) in enumerate(CURVE_METRICS):
            for i in (0, 1):
                ax = axes[i][j]
                if k == "kl":
                    ax.axhline(ex.floor.mean(), color="k", ls=":", lw=1, label="sàn nhiễu (R2)")
                    ax.axhline(ex.kl0.mean(), color="gray", ls=":", lw=1, label="U = O")
                ax.set_ylabel(lab, fontsize=8)
                ax.set_xlabel("số bước" if i == 0 else "TA drop (tune_test, điểm %)", fontsize=8)
                ax.set_title(f"{method}, dataset {exp}, q = {qpct(C.V3_Q_MAIN)}%", fontsize=8)
            axes[1][j].axvline(C.V3_DELTA_MAIN, color="lightgray", lw=0.8)
            for v in ms.values():
                axes[0][j].axvline(v, color="lightgray", lw=0.6)
            axes[0][j].legend(fontsize=5)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"curves_{method}_{exp}.png"), dpi=110)
        plt.close(fig)


def _f(x, nd=4):
    return "NaN" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _ci_s(t):
    return "n/a" if t is None else f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"


def _pm(r, k, nd=4):
    return f"{_f(r.get(k), nd)} ± {_f(r.get(k + '_std'), nd)}"


def _cost(r, k):
    return f"{_f(r[k + '_med'], 3)} [{_f(r[k + '_min'], 3)}, {_f(r[k + '_max'], 3)}]" if k + "_med" in r else ""


def flat_row(fs, exp, method, st):
    """Một dòng của report_table_fs*.csv: chỉ số + các cột cấu hình bắt buộc (mục 5)."""
    row = dict(forget_set=fs, dataset=exp, method=method, strategy=st["family"], point=st["point"])
    row.update({k: v for k, v in st.items() if k not in ARRAY_KEYS and k not in ("family", "point")})
    row.update(st.get("cfg", {}))
    return row


def cell_table_lines(results):
    """Bảng kết luận theo ô; trả (dòng, số ô đạt, số ô đánh giá được, số ô INVALID)."""
    L = [f"| ô | s_rs (q = {qpct(C.V3_Q_MAIN)}%) | s_hybrid | đạt P1-P3 | ghi chú |", "|---|---|---|---|---|"]
    n_pass = n_eval = n_inv = 0
    for (exp, method), cr in results.items():
        inv = cr.get("invalid", (0, 0))
        if inv[0] > 0:
            n_inv += 1
            L.append(f"| {exp}/{method} | INVALID ({inv[0]}/{inv[1]} run NaN) | INVALID | INVALID | "
                     "phương pháp có run NaN hoặc 0 checkpoint: không dùng kết quả của ô này |")
            continue

        def lab(S, cr=cr):
            r = cr["per_S"][S]
            if not r["evaluable"]:
                return "chưa đánh giá được"
            ok = lambda b: "ok" if b else "no"                                            # noqa: E731
            return (f"P1 {ok(r['p1'])}, P2 {ok(r['p2'])}, P3 {ok(r['p3'])}; P4 {ok(r['p4_better_than_conf'])}; "
                    f"chi phí {_f(r['cost1'], 2)} ({_f(r['cost_x_all'], 0)}x ALL)")
        notes = list(cr["notes"])
        for tag, txt in (("outcome_b", "(b) chọn lọc không hơn ALL"), ("outcome_c", "(c) hơn ALL nhưng không hơn RAND"),
                         ("outcome_d", "(d) hơn ALL nhưng không hơn conf_O"), ("outcome_e", "(e) chỉ hơn ở vài chỉ số, không ở KL")):
            if cr.get(tag):
                notes.append(txt)
        L.append(f"| {exp}/{method} | {lab('s_rs')} | {lab('s_hybrid')} | "
                 f"{'ĐẠT' if cr.get('cell_pass') else ('KHÔNG ĐẠT' if cr.get('evaluable') else 'chưa đủ')} | {'; '.join(notes)} |")
        n_eval += int(bool(cr.get("evaluable")))
        n_pass += int(bool(cr.get("cell_pass")))
    return L, n_pass, n_eval, n_inv


TABLE_COLS = ["ua", "ra", "ta", "mia", "gap_ua", "gap_ra", "gap_ta", "gap_mia", "kl_need", "kl_noneed", "leak", "over", "js", "act_dist",
              "avg_gap"]


def _table(L, rows):
    head = ["UA", "RA", "TA", "MIA", "|ΔUA|", "|ΔRA|", "|ΔTA|", "|ΔMIA|", "KL need", "KL noneed", "Leak_KL", "OverForget_KL", "JS",
            "act dist", "Avg Gap (phụ)"]
    L += ["| chiến lược | seed đạt | bước | TA drop (tune) | KL(R||U) ± std [seed min, max] | " + " | ".join(head) +
          " | UA selected | UA unselected | T_select/T_retrain (1 seed) | T_unlearn/T_retrain | T_total/T_retrain 1 seed [min, max] | 3 seed |",
          "|---|---|---|---|---|" + "---|" * (len(TABLE_COLS) + 6)]
    for r in rows:
        if r["n_reached"] == 0:
            L.append(f"| {r['strategy']} | 0/{r['n_runs']} | not_reached |" + " |" * (len(TABLE_COLS) + 8))
            continue
        L.append(f"| {r['strategy']} | {r['n_reached']}/{r['n_total']} | {_f(r.get('steps'), 0)} | {_f(r.get('ta_drop_tune'), 2)} | "
                 f"{_pm(r, 'kl')} [{_f(r['kl_min'])}, {_f(r['kl_max'])}] | " + " | ".join(_f(r.get(c), 4) for c in TABLE_COLS) +
                 f" | {_f(r.get('ua_selected'))} | {_f(r.get('ua_unselected'))} | {_f(r.get('tsel1_med'), 3)} | "
                 f"{_f(r.get('tunl_med'), 3)} | {_cost(r, 'cost1')} | {_f(r.get('cost3_med'), 3)} |")
    L.append("")


def write_report_md(path, exps, results, rows, robust, extras=False, title="Report v3.1: bảng đầy đủ"):
    L = [f"# {title}\n"]
    ref_cols = ["ua", "ra", "ta", "mia", "kl", "avg_gap"]
    for exp, ex in exps.items():
        L += [f"## Tham chiếu, dataset {exp}\n", "| model | " + " | ".join(ref_cols) + " | UA clean (B) |", "|---|" + "---|" * (len(ref_cols) + 1)]
        for k in ("O", "R", "R2"):
            m = ex.ref_metrics[k]
            ua_c = "" if np.isnan(m["forget_acc_clean"]) else _f(1 - m["forget_acc_clean"], 4)
            L.append(f"| {k} | " + " | ".join(_f(m.get(c), 4) if c in m else "" for c in ref_cols) + f" | {ua_c} |")
        L.append(f"\nSàn nhiễu (R2 coi như U): KL(R||R2) = {_f(ex.ref_metrics['R2']['kl'])}. Điểm xuất phát (U = O): KL(R||O) = "
                 f"{_f(ex.ref_metrics['O']['kl'])}. Tỉ lệ mẫu cần quên (s_main >= {C.V3_NEED_TAU}): {ex.sel_info['label']['need_rate']:.2f}.\n")
        L += ["Chất lượng chọn (chỉ phân tích, dùng R để dựng nhãn; trên F_test, trung bình 3 seed R_s):\n",
              "| chiến lược | n chọn | precision trong F_test | recall | AUROC điểm | AUPRC điểm |", "|---|---|---|---|---|---|"]
        for q in sorted({q_of(s) for s in ex.masks if q_of(s) is not None}):
            for base in ("s_rs", "s_hybrid", "conf_O", "RAND"):
                infos = [ex.sel_info.get(f"{base}_q{qpct(q)}_k{k}") for k in C.V3_SEEDS]
                infos = [i for i in infos if i]
                if not infos:
                    continue
                mean = lambda key: float(np.nanmean([i.get(key, np.nan) for i in infos]))     # noqa: E731
                L.append(f"| {base}_q{qpct(q)} | {infos[0]['n_selected']} | {_f(mean('precision_test'), 3)} | {_f(mean('recall_test'), 3)} | "
                         f"{_f(mean('auroc_test'), 3)} | {_f(mean('auprc_test'), 3)} |")
        L.append("")
    for (exp, method), cr in results.items():
        inv = cr.get("invalid", (0, 0))
        L += [f"## {exp} / {method}" + (f"  **INVALID ({inv[0]}/{inv[1]} run NaN)**" if inv[0] else "") + "\n",
              f"KL(R||O) = {_f(cr['kl0'])}; sàn nhiễu KL(R||R2) = {_f(cr['floor'])}; khoảng cách = {_f(cr['gap'])}.\n",
              f"Điều kiện chính: TA drop {C.V3_DELTA_MAIN:g} điểm (nội suy), q = {qpct(cr['q'])}%.\n"]
        for S, r in cr["per_S"].items():
            if not r["evaluable"]:
                L.append(f"- {S}: {r['why']}")
                continue
            L.append(f"- {S}, KL(R||U) hiệu số ghép cặp [CI 95%] (S - X): vs ALL {_ci_s(r['d_all'])}; vs RAND {_ci_s(r['d_rand'])}; "
                     f"vs conf_O {_ci_s(r['d_conf'])}; chi phí T_total/T_retrain (1.0 T*) 1 seed {_f(r['cost1'], 3)}, 3 seed {_f(r['cost3'], 3)}, "
                     f"gấp {_f(r['cost_x_all'], 0)} lần ALL; T_select + T_unlearn(U) < T_unlearn(ALL): {r.get('cheaper_than_all', 'n/a')}")
        L.append("")
        for S, r in cr["per_S"].items():
            if r.get("evaluable"):
                L += [f"### Bảng dấu: {S} so với ALL (thấp hơn = gần R hơn; CI ghép cặp; delta {C.V3_DELTA_MAIN:g}, q = {qpct(cr['q'])}%)\n",
                      "| chỉ số | hiệu số (S - ALL) [CI 95%] | S so với ALL | S so với RAND |", "|---|---|---|---|"]
                L += [f"| {lab} | {_ci_s(r['sign_ci'][m])} | {r['sign'][m]} | {r['sign_rand'][m]} |" for m, lab in SIGN_METRICS]
                L.append("")
        pts = [POINT_MAIN, POINT_MS] + [p for p in POINTS if p not in (POINT_MAIN, POINT_MS)]
        for pt in pts:
            main = pt in (POINT_MAIN, POINT_MS)
            L.append(f"### điểm so sánh: {point_label(pt)}{' (chính)' if pt == POINT_MAIN else (' (chi phí P3; phụ)' if pt == POINT_MS else ' (phụ)')}\n")
            sel = [r for r in rows if r["dataset"] == exp and r["method"] == method and r["point"] == point_key(pt)
                   and (main or q_of(r["strategy"]) in (None, cr["q"]))]
            _table(L, sel)
    L += ["## Độ vững của P1 (báo cáo, không phải tiêu chí)\n",
          "| forget set | ô | S | điều kiện | KL(S) - KL(ALL) [CI 95%] | P1 giữ (CI) | cùng hướng |", "|---|---|---|---|---|---|---|"]
    for r in robust:
        L.append(f"| {r['forget_set']} | {r['dataset']}/{r['method']} | {r['S']} | {r['condition']} | "
                 f"{_ci_s((r['kl_diff'], r['lo'], r['hi']) if r['p1'] is not None else None)} | {r['p1']} | {r['direction_ok']} |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def optuna_section(out):
    """Mục Optuna của summary.md: kết quả từng phương pháp, kiểm chứng J, T*, thời gian (không tính vào T_total)."""
    L = []
    for m in METHODS:
        p = os.path.join(out, f"tune_result_{m}.json")
        if not os.path.exists(p):
            L.append(f"- {m}: chưa có kết quả Optuna trong thư mục này")
            continue
        r = json.load(open(p))
        if r.get("status") == "incomplete":
            L.append(f"- {m}: Optuna chưa xong ({r.get('n_finished')} trial)")
            continue
        sd = f"; độ lệch giữa 3 seed {r['value_std']:.4f} (J trung bình {r['value_mean']:.4f}, seed: " \
             f"{', '.join(f'{v:.4f}' for v in r['seed_values'])})" if "value_std" in r else ""
        ts = f"; T* = {r['t_star']} (best_step 3 seed: {r.get('best_steps')})" if "t_star" in r else ""
        L.append(f"- {m}: **{r['status'].upper()}**; {r['n_trials']} trial (tối đa {C.V3_OPTUNA[m]['n']}), tỉ lệ NaN {r['nan_frac']:.2f}; "
                 f"J của O = {r.get('j_O', float('nan')):.4f}, bộ chọn giảm {r.get('gain_ratio', 0.0) * 100:.1f}%{sd}{ts}; "
                 f"thời gian Optuna {r['spent_optuna'] / 60:.1f} phút + chạy lại top-5 x 3 seed {r.get('rerun_seconds', 0.0) / 60:.1f} phút "
                 f"(chi phí của thí nghiệm, không tính vào T_total/T_retrain)"
                 + (f"; sát biên {r['boundary']['hits']}, đã mở biên một lần" if r.get("boundary", {}).get("done") else "")
                 + (f"; LÝ DO THẤT BẠI: {'; '.join(r['failure_reasons'])}" if r.get("failure_reasons") else ""))
        v = r.get("verify")
        if v:
            L.append(f"  - kiểm chứng: Spearman(J, KL(R||U)) = {v['spearman_J_KL']:.3f}; KL(R||U) O {v['kl_O']:.3f} -> bộ chọn {v['kl_best']:.3f}; "
                     f"Avg Gap {v['avg_gap_O']:.3f} -> {v['avg_gap_best']:.3f}" + (f"; **CỜ: {'; '.join(v['flags'])}**" if v["flags"] else ""))
        if "hp" in r:
            L.append(f"  - siêu tham số: `{json.dumps(r['hp'])}`")
    return L


def config_section(out, extras=False):
    """Bảng cấu hình ở đầu summary.md (mục 8): hparams, T*, q, GPU và t_retrain_ref của từng phương pháp."""
    L = ["| phương pháp | hparams | T* | q | GPU (bench) | t_retrain_ref (s) | t_rs_ref (s) |", "|---|---|---|---|---|---|---|"]
    for m in METHODS:
        hp, ts = "chưa có", ""
        p = os.path.join(out, f"hparams_{m}.json")
        if os.path.exists(p):
            j = json.load(open(p))
            hp, ts = f"`{json.dumps(j.get('hp'))}`", j.get("t_star", "")
        b = json.load(open(os.path.join(out, f"bench_{m}.json"))) if os.path.exists(os.path.join(out, f"bench_{m}.json")) else {}
        qs = {e: [qpct(q) for q in q_list(m, e, extras)] for e in ("A", "B")}
        L.append(f"| {m} | {hp} | {ts} | A {qs['A']}, B {qs['B']} (q chính {qpct(C.V3_Q_MAIN)}%) | {b.get('gpu_name', 'chưa đo')} | "
                 f"{_f(b.get('t_retrain_ref'), 1)} | {_f(b.get('t_rs_ref'), 1)} |")
    return L


def write_summary(out, per_fs, flags, extras=False):
    """summary.md toàn cục: cấu hình, cờ, Optuna, kết luận theo ô và theo forget set, độ vững, tổng hợp qua forget set."""
    S_ = ["# Summary v3.1: unlearn chọn lọc (không dùng R để chọn mẫu hay tuning)\n"] + config_section(out, extras) + [""]
    S_ += ["Đánh giá chính trên toàn bộ F_test (250 mẫu); R và R2 chỉ dùng để ĐÁNH GIÁ. Mọi chiến lược cùng (dataset, phương pháp) dùng cùng "
           f"hparams, batch size, seed unlearn và chạy đúng cùng số bước T_max = {C.V3_TMAX_FACTOR} T*, không dừng theo TA hay retain. "
           f"**So sánh chính ở cùng TA drop = {C.V3_DELTA_MAIN:g} điểm (nội suy trên đường cong, đo trên tune_test_idx), q = {qpct(C.V3_Q_MAIN)}%**; "
           "so sánh cùng số bước (các mốc theo T*) là phụ. Chỉ số chính KL(R||U); Avg Gap chỉ là cột phụ.\n",
           "- Mọi chiến lược chạy 3 seed unlearn; seed unlearn i ghép với seed R_s i; bootstrap 2000 lần theo mẫu F_test và theo seed.",
           "- Mẫu F không thuộc tập unlearn không tham gia (không là forget, không là retain).\n",
           "## Cờ (chỉ gắn cờ, không dừng)\n"]
    S_ += [f"- {f}" for f in flags] if flags else ["- không có cờ"]
    S_ += ["", "## Optuna (mục 3c, không dùng R; chỉ A, forget set 0, ALL)\n"] + optuna_section(out) + [""]
    invalid_any = False
    agg = {}
    for fs, d in per_fs.items():
        lines, n_pass, n_eval, n_inv = cell_table_lines(d["results"])
        invalid_any |= n_inv > 0
        done_all = len(d["results"]) == 6 and n_eval == 6
        verdict_ = ("**Đạt tổng thể (a)**." if done_all and n_pass >= C.V3_CELLS_REQUIRED else
                    "**Không đạt tổng thể.**" if done_all else "Chưa đủ 6 ô hợp lệ để kết luận tổng thể; không loại ô nào.")
        S_ += [f"## Forget set {fs}: kết luận theo ô (delta {C.V3_DELTA_MAIN:g}, q = {qpct(C.V3_Q_MAIN)}%)\n"] + lines + \
              [f"\nSố ô đạt P1-P3: {n_pass}/6 (đánh giá được: {n_eval}/6, INVALID: {n_inv}). {verdict_}\n"]
        agg[fs] = (n_pass, n_eval, n_inv)
        rb = [r for r in d.get("robust", []) if r["p1"] is not None]
        if rb:
            S_.append(f"Độ vững của P1 (hơn ALL theo KL) ở delta in {C.V3_ROBUST_DELTAS}, q in {tuple(qpct(q) for q in C.V3_ROBUST_QS)}%, mốc 1.0 T*: "
                      f"CI giữ ở {sum(r['p1'] for r in rb)}/{len(rb)} điều kiện, cùng hướng ở {sum(r['direction_ok'] for r in rb)}/{len(rb)} "
                      "(chi tiết trong `report_fs*.md`). Kết luận 'hơn ALL' chỉ được viết nếu hướng này giữ ở đa số điều kiện.\n")
        for (exp, method), cr in d["results"].items():
            for S, r in cr["per_S"].items():
                if r.get("evaluable"):
                    S_.append(f"- {exp}/{method}/{S} so với ALL theo từng chỉ số: " +
                              ", ".join(f"{dict(SIGN_METRICS)[m]} {v}" for m, v in r["sign"].items()))
        S_.append("")
    if len(per_fs) > 1:
        S_ += ["## Tổng hợp qua forget set\n", "| forget set | ô đạt P1-P3 | đánh giá được | INVALID |", "|---|---|---|---|"]
        S_ += [f"| {fs} | {agg[fs][0]}/6 | {agg[fs][1]}/6 | {agg[fs][2]} |" for fs in per_fs] + [""]
    S_.append("Ô đạt nếu tồn tại S in {s_rs, s_hybrid} sao cho cùng một S thỏa P1, P2, P3 ở delta chính và q chính. 'Hơn' nghĩa là KL(R||U) thấp hơn với "
              "hiệu số ghép cặp (theo seed và theo mẫu F_test) có khoảng tin cậy không chứa 0. P1 (chính): hơn ALL. P2: hơn RAND cùng q. "
              "P3 (chi phí): T_total / T_retrain <= 0.30 ở mốc 1.0 T* (mục 7b, theo `t_retrain_ref` đo trong cùng phiên; xét theo T_select một seed R_s). "
              "P4 (báo cáo): hơn conf_O. Kết cục: (a) đạt; (b) không hơn ALL; (c) hơn ALL nhưng không hơn RAND; (d) hơn ALL nhưng không hơn conf_O; "
              "(e) chỉ hơn ở vài chỉ số, không ở KL. Tiêu chí không đổi sau khi thấy số.\n")
    S_.append("**Cách đọc chi phí:** quy trình v3.1 không dùng R hay R2 ở khâu chọn mẫu và tuning, nên T_total / T_retrain là chi phí triển khai thực tế "
              "cộng chi phí tuning một lần (Optuna, ghi riêng trong `timing.csv`, không chia cho từng lần unlearn). R chỉ dùng để đánh giá. "
              "ALL gần như không tốn chi phí chọn nên rẻ hơn s_rs nhiều lần: cột 'gấp bao nhiêu lần ALL' ghi rõ điều đó.\n")
    S_ += ["## Giới hạn (mục 9)\n",
           "- Không phải xóa theo yêu cầu quyền riêng tư: mẫu không được chọn vẫn nằm trong dữ liệu đã train; \"không cần quên\" chỉ nghĩa là đầu ra "
           "của O gần R trên mẫu đó. MIA và AUROC membership là bước an toàn tối thiểu, không phải chứng nhận.",
           "- \"Cần quên\" (s_main >= 0.5) và R, R2 chỉ dùng để đánh giá. q cố định là siêu tham số mới (q = 40% chốt trước, chưa có cơ sở lý thuyết); "
           "ở B (khoảng 80% need) có thể chọn thiếu.",
           "- Mục tiêu tuning J (không dùng R) chưa được kiểm chứng: xem kiểm chứng Spearman ở phần Optuna; nếu bị gắn cờ thì kết quả tuning chỉ là "
           "một lựa chọn hợp lý, không phải tối ưu.",
           "- Hparams và T* tìm trên A, chiến lược ALL, một forget set, dùng lại cho B và cho các chiến lược khác; có thể thiên về ALL. F_cal (tuning) "
           "và F_test (báo cáo) là hai nửa của cùng một F, cùng O, nên kết quả ở A có phần trong mẫu so với B.",
           "- Nhiều forget set không phải nhiều model O độc lập hoàn toàn: cùng recipe, khác tập F và seed.",
           "- s_rs và s_hybrid được phát hiện sau khi xem kết quả v2; v3 và v3.1 là lần kiểm chứng trên nhiệm vụ unlearn thật.",
           "- Giữa các notebook có thể khác GPU; chi phí chỉ so được trong một phiên (`t_retrain_ref`).",
           "- TA báo cáo tính trên ta_idx (không giao với MIA-test và tune_test); TA drop dùng để so sánh đo trên tune_test_idx (2,000 mẫu)."]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(S_) + "\n")
    return invalid_any


def write_timing_csv(out, per_fs, extras=False, bench=None):
    """timing.csv: forget_set, dataset, method, strategy, seed, step, seconds, gpu_name, commit (chỉ thời gian train/inference)."""
    rows = []
    for fs, d in per_fs.items():
        root = d["root"]
        for exp in d["exps"]:
            tm = json.load(open(os.path.join(root, exp, "timing_ref.json")))
            for rid, v in tm["train_runs"].items():
                rows.append(dict(forget_set=fs, dataset=exp, method="train", strategy=rid, seed=v["seed"], step=v["epochs"],
                                 seconds=v["seconds"], gpu_name=v["gpu"], commit=v["commit"]))
            for nm in ("infer_O", "infer_Rs"):
                rows.append(dict(forget_set=fs, dataset=exp, method="infer", strategy=nm, seed=0, step=-1, seconds=tm[nm],
                                 gpu_name=tm["gpu"], commit=tm["commit"]))
            for method in METHODS:
                for sid in all_sids(method, exp, extras):
                    if not run_done(root, exp, method, sid):
                        continue
                    z = np.load(os.path.join(run_path(root, exp, method, sid), "ckpts.npz"))
                    lg = json.load(open(os.path.join(run_path(root, exp, method, sid), "log.json")))
                    for st, sec in zip(z["steps"], z["train_seconds_cum"]):
                        rows.append(dict(forget_set=fs, dataset=exp, method=method, strategy=sid, seed=seed_of(sid), step=int(st),
                                         seconds=float(sec), gpu_name=lg.get("gpu", ""), commit=lg["commit"]))
    for m, b in (bench or {}).items():
        for nm in ("t_retrain_ref", "t_rs_ref"):
            if nm in b:
                rows.append(dict(forget_set="", dataset="", method=m, strategy=nm, seed=0, step=-1, seconds=b[nm],
                                 gpu_name=b.get("gpu_name", ""), commit=b.get("commit", "")))
    for m in METHODS:
        p = os.path.join(out, f"tune_result_{m}.json")
        if os.path.exists(p):
            r = json.load(open(p))
            if "spent_optuna" in r:
                rows.append(dict(forget_set=0, dataset="A", method=m, strategy="optuna", seed=0, step="optuna",
                                 seconds=r["spent_optuna"] + r.get("rerun_seconds", 0.0),
                                 gpu_name=(bench or {}).get(m, {}).get("gpu_name", ""), commit=(bench or {}).get(m, {}).get("commit", "")))
    pd.DataFrame(rows).to_csv(os.path.join(out, "timing.csv"), index=False)


def write_runs_csv(out, per_fs, extras=False, bench=None):
    """runs.csv (mục 5): mỗi run một dòng với đủ cột cấu hình: dataset, phương pháp, chiến lược, q, seed R_s, seed unlearn, lr, momentum, wd, clip,
    bn_mode, ratio hoặc alpha, T*, số bước, TA drop (tune_test, tại checkpoint cuối), stop_reason, gpu_name, t_retrain_ref."""
    rows = []
    for fs, d in per_fs.items():
        for exp in d["exps"]:
            for method in METHODS:
                for sid in all_sids(method, exp, extras):
                    if not run_done(d["root"], exp, method, sid):
                        continue
                    p = run_path(d["root"], exp, method, sid)
                    lg = json.load(open(os.path.join(p, "log.json")))
                    z = np.load(os.path.join(p, "ckpts.npz"))
                    a = z["tune_test_acc"] if "tune_test_acc" in z.files else z["test_acc"]
                    a = np.asarray(a, float)
                    base = base_of(sid)
                    row = dict(forget_set=fs, dataset=exp, method=method, strategy=sid, q=q_of(sid),
                               seed_rs=seed_of(sid) if base in ("s_rs", "s_hybrid") else "", seed_unlearn=seed_of(sid))
                    row.update(_hp_cols(lg.get("hp", {}), method))
                    row.update(t_star=lg.get("t_star"), n_steps=int(z["steps"][-1]), step_scale=lg.get("step_scale", 1.0),
                               ta_drop_tune=float((a[0] - a[-1]) * 100), stop_reason=lg.get("stop_reason"),
                               n_forget=lg.get("n_forget"), seconds=lg.get("seconds"), gpu_name=lg.get("gpu", ""),
                               t_retrain_ref=(bench or {}).get(method, {}).get("t_retrain_ref"))
                    rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "runs.csv"), index=False)


def fs_root(out, fs):
    return os.path.join(out, f"fs{fs}")


def load_bench(out):
    b = {}
    for m in METHODS:
        p = os.path.join(out, f"bench_{m}.json")
        if os.path.exists(p):
            b[m] = json.load(open(p))
    return b


def run_evaluation_v3(out, datasets=("A", "B"), forget_sets=(0,), flags=None, extras=False, n_boot=None, bench=None):
    per_fs, crit_all, flags = {}, [], list(flags or [])
    bench = bench if bench is not None else load_bench(out)
    for fs in forget_sets:
        root = fs_root(out, fs)
        exps, results, rows, robust, sel_rows, cells = {}, {}, [], [], [], {}
        for exp in datasets:
            if os.path.exists(os.path.join(root, exp, "reference.npz")) and os.path.exists(os.path.join(root, exp, "selection.npz")):
                exps[exp] = ExpData(root, exp)
        for exp, ex in exps.items():
            boot = Boot(ex.nT, n_boot or C.N_BOOT)
            for method in METHODS:
                sids = all_sids(method, exp, extras)
                if not any(run_done(root, exp, method, s) for s in sids):
                    continue
                an = analyze_cell(root, exp, method, ex, extras)
                cells[(exp, method)] = (ex, an)
                fams = []
                for s in sids:
                    if family_of(s) not in fams:
                        fams.append(family_of(s))
                stats_pt = {}
                for pt in POINTS:
                    for fam in fams:
                        st = family_stats(an, fam, pt, ex, method, bench, extras)
                        rows.append(flat_row(fs, exp, method, st))
                        stats_pt[(point_key(pt), fam)] = st
                st_main = {f: stats_pt[(point_key(POINT_MAIN), f)] for f in fams}
                st_ms = {f: stats_pt[(point_key(POINT_MS), f)] for f in fams}
                cr = cell_criteria(st_main, st_ms, ex, boot, C.V3_Q_MAIN)
                cr["invalid"] = invalid_runs(root, exp, method, extras)
                if cr["invalid"][0] > 0:                                   # INVALID: không tính ô đạt
                    cr["cell_pass"] = cr["cell_beneficial"] = False
                    flags.append(f"[fs{fs}/{exp}/{method}] INVALID ({cr['invalid'][0]}/{cr['invalid'][1]} run NaN)")
                results[(exp, method)] = cr
                robust += robustness_rows(an, ex, boot, method, fs, exp, bench, extras)
        for (exp, method), cr in results.items():
            for S, r in cr["per_S"].items():
                crit_all.append(dict(forget_set=fs, exp=exp, method=method, S=S, q=cr["q"], delta=C.V3_DELTA_MAIN, evaluable=r["evaluable"],
                                     p1=r.get("p1"), p2=r.get("p2"), p3=r.get("p3"), p4=r.get("p4_better_than_conf"),
                                     passed=r["passed"] and cr["invalid"][0] == 0, cost1=r.get("cost1"), cost3=r.get("cost3"),
                                     cost_x_all=r.get("cost_x_all"), invalid=cr["invalid"][0] > 0, n_seeds=r.get("n_seeds"),
                                     **{f"kl_diff_{n}": (r[f"d_{n}"][0] if f"d_{n}" in r else None) for n in ("all", "rand", "conf")},
                                     **{f"kl_diff_{n}_hi": (r[f"d_{n}"][2] if f"d_{n}" in r else None) for n in ("all", "rand", "conf")},
                                     **{f"sign_{m}": r["sign"][m] if "sign" in r else None for m, _ in SIGN_METRICS}))
        per_fs[fs] = dict(root=root, exps=exps, results=results, rows=rows, robust=robust)
        pd.DataFrame(rows).to_csv(os.path.join(out, f"report_table_fs{fs}.csv"), index=False)
        pd.DataFrame(robust).to_csv(os.path.join(out, f"report_robust_fs{fs}.csv"), index=False)
        make_figures(os.path.join(out, f"figures_fs{fs}"), cells, extras)
        write_report_md(os.path.join(out, f"report_fs{fs}.md"), exps, results, rows, robust, extras,
                        title=f"Report v3.1 (forget set {fs}): bảng đầy đủ")
    if not any(d["results"] for d in per_fs.values()):
        inv = inventory(out, datasets, forget_sets, extras)
        flags.append("KHÔNG CÓ Ô NÀO CÓ DỮ LIỆU để đánh giá. Kiểm kê: " + " | ".join(inv))
        print("\n!!! Không có ô nào có dữ liệu để đánh giá. Kiểm kê:\n  " + "\n  ".join(inv) + "\nKiểm tra: (1) input prep đã được gắn và có "
              "reference.npz, selection.npz trong fs<k>/<dataset>/; (2) input của phương pháp có fs<k>/<dataset>/unlearn/<phương pháp>/<chiến lược>/ "
              "với ckpts.npz và log.json; (3) cùng phiên bản code (tên chiến lược dạng s_rs_q40_k0 là của v3.1).", flush=True)
    pd.DataFrame(crit_all).to_csv(os.path.join(out, "criteria_v3.csv"), index=False)
    write_timing_csv(out, per_fs, extras, bench)
    write_runs_csv(out, per_fs, extras, bench)
    invalid_any = write_summary(out, per_fs, flags, extras)
    print(f"đã ghi summary.md, report_fs*.md, report_table_fs*.csv, report_robust_fs*.csv, criteria_v3.csv, timing.csv, runs.csv, "
          f"figures_fs*/ ({sum(len(d['results']) for d in per_fs.values())} ô có dữ liệu)")
    return dict(per_fs=per_fs, invalid=invalid_any)
