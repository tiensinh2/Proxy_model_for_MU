"""v3: đánh giá ở ngân sách bước cố định (các mốc theo T*), chỉ số chuẩn, chi phí so với retrain, tiêu chí P1-P4 (mục 4-7b).
Chỉ cần CPU.

Mọi chiến lược trong cùng (dataset, phương pháp) chạy đúng cùng số bước; mốc chính là 1.0 T*, bốn mốc còn lại là phụ.
So sánh theo hiệu số GHÉP CẶP theo seed (seed unlearn i của S ghép với seed i của ALL, conf_O, RAND_S), bootstrap theo mẫu F_test
và theo seed.
"""
import json
import os

import numpy as np
import pandas as pd

from . import config as C
from .metrics_v3 import (activation_distance, js_divergence, leak_overforget, membership_auc, mia_efficacy,
                         mia_nonmember_flags)
from .schedule_v3 import frac_key
from .scores import kl_full, log_softmax
from .select_v3 import family_of, load_selection, seed_of, strategy_ids

METHODS = C.V3_METHODS
MAIN_KEY = frac_key(C.V3_MAIN_MILESTONE)
KEYS = [frac_key(f) for f in C.V3_MILESTONES]
ARRAY_KEYS = ("kl_ps", "ua_ps", "mia_ps", "step", "seeds", "cfg")


def all_sids(extras=False):
    return sum(strategy_ids(extras), [])


def cell_dir(root, exp, method):
    return os.path.join(root, exp, "unlearn", method)


def run_path(root, exp, method, sid):
    return os.path.join(cell_dir(root, exp, method), sid)


def run_done(root, exp, method, sid):
    return os.path.exists(os.path.join(run_path(root, exp, method, sid), "DONE"))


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
    """Tham chiếu của một dataset: O, R, R2 (logits F, logits MIA, TA, RA), nhãn, nhóm need, tập test, bộ chọn, thời gian."""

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
        """UA (1 - đúng) và cờ MIA 'không thuộc train' của từng mẫu F_test (để bootstrap Avg Gap theo mẫu)."""
        t = self.test
        ua = 1.0 - _acc(U[t], self.y[t])
        mia = mia_nonmember_flags(mia_r, mia_t, U[t]).astype(float)
        return ua, mia

    def metrics(self, U, mia_t, mia_r, ta, ra, sel, ref="R"):
        """Chỉ số của một model/checkpoint trên TOÀN BỘ F_test (và tách selected/unselected/need/noneed)."""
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
        out["mia"] = mia_efficacy(mia_r, mia_t, ut)                # tỉ lệ F_test bị phân loại "không thuộc train"
        kl_ps = kl_full(self.R, U)[t]
        out["kl"] = float(kl_ps.mean())
        out["kl_need"] = float(kl_ps[need_t].mean()) if need_t.any() else float("nan")
        out["kl_noneed"] = float(kl_ps[~need_t].mean()) if (~need_t).any() else float("nan")
        out["leak"], out["over"] = leak_overforget(self.R[t], ut, yt, need_t)
        out["js"] = float(js_divergence(self.R[t], ut).mean())
        out["act_dist"] = float(activation_distance(self.R[t], ut).mean())
        if ref is not None and self.R_ref is not None:
            r = self.R_ref
            out["gap_ua"], out["gap_ra"] = abs(out["ua"] - r["ua"]), abs(out["ra"] - r["ra"])
            out["gap_ta"], out["gap_mia"] = abs(out["ta"] - r["ta"]), abs(out["mia"] - r["mia"])
            out["avg_gap"] = float(np.mean([out["gap_ua"], out["gap_ra"], out["gap_ta"], out["gap_mia"]]))
        return out, kl_ps

    def auroc_membership(self, U, mia_t, mask):
        """Membership AUROC (loss) của mẫu F_test KHÔNG được chọn so với 500 mẫu MIA-test (nhãn sạch); 0.5 = không phân biệt."""
        fl = -log_softmax(U, axis=1)[np.arange(len(self.y)), self.y]
        lt = -log_softmax(mia_t, axis=1)[np.arange(len(self.mia_y)), self.mia_y]
        return membership_auc(fl[~mask & self.test], lt)


# ============================================================================
# Mốc đánh giá
# ============================================================================
def run_milestones(run):
    """{khoá mốc: số bước} ghi trong log.json của run (mục 5); rỗng nếu run cũ không có."""
    return {k: int(v) for k, v in run["log"].get("milestones", {}).items()}


def ckpt_index(run, key):
    """Chỉ số checkpoint của mốc `key`; None nếu run dừng trước mốc (NaN) hoặc không có mốc. Không ngoại suy."""
    ms = run_milestones(run)
    if key not in ms:
        return None
    w = np.where(np.asarray(run["steps"]) == ms[key])[0]
    return int(w[0]) if len(w) else None


def tune_drop(run):
    """TA drop (điểm phần trăm) theo từng checkpoint, đo trên tune_test_idx (2,000 mẫu, không phải test báo cáo).
    Nếu run không có TA trên tune_test thì dùng TA báo cáo (ghi chú trong báo cáo)."""
    a = run.get("tune_test_acc")
    if a is None or np.isnan(np.asarray(a, float)).any():
        a = run["test_acc"]
    a = np.asarray(a, float)
    return (a[0] - a) * 100


def at_milestone(run, ex, key, sel):
    """Chỉ số ở mốc `key` (ví dụ '1.0'); None nếu run chưa tới mốc."""
    c = ckpt_index(run, key)
    if c is None:
        return None
    U = run["logits_F"][c].astype(np.float64)
    mt, mr = run["logits_mia_test"][c].astype(np.float64), run["logits_mia_retain"][c].astype(np.float64)
    m, kl_ps = ex.metrics(U, mt, mr, float(run["test_acc"][c]), float(run["retain_acc"][c]), sel)
    ua_ps, mia_ps = ex.per_sample(U, mt, mr)
    dr = tune_drop(run)
    m.update(step=int(run["steps"][c]), kl_ps=kl_ps, ua_ps=ua_ps, mia_ps=mia_ps,
             test_drop=float((run["test_acc"][0] - run["test_acc"][c]) * 100), ta_drop_tune=float(dr[c]),
             retain_drop=float((run["retain_acc"][0] - run["retain_acc"][c]) * 100),
             t_unlearn=float(run["train_seconds_cum"][c]), auroc_unsel=ex.auroc_membership(U, mt, sel))
    return m


def t_select(sid, ex):
    """(một seed, ba seed) thời gian chọn, giây. ALL/RAND = 0; ORACLE = None (không có chi phí hợp lệ)."""
    tm = ex.timing
    fam = family_of(sid)
    if fam.startswith("ALL") or fam.startswith("RAND_"):
        return 0.0, 0.0
    if fam == "ORACLE":
        return None, None
    if fam == "conf_O":
        return tm["infer_O"], tm["infer_O"]
    k = sid.rsplit("_k", 1)[1]
    t_rs = {int(a): b for a, b in tm["train_rs"].items()}
    extra_o = tm["infer_O"] if fam.startswith("s_hybrid") else 0.0
    one = t_rs[int(k)] + tm["infer_Rs"] + extra_o
    three = sum(t_rs.values()) + len(t_rs) * tm["infer_Rs"] + extra_o
    return one, three


def invalid_runs(root, exp, method, extras=False):
    """(số run NaN hoặc 0 checkpoint, số run đã xong) của một ô; ghi `INVALID (n/N run NaN)` ở summary."""
    n_bad = n = 0
    for sid in all_sids(extras):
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


def run_series(run, ex, sel):
    """Chuỗi theo checkpoint của một run: bước, TA drop (tune_test), KL(R||U), Avg Gap, forget acc, OverForget_KL."""
    n = len(run["steps"])
    S = {k: np.full(n, np.nan) for k in ("kl", "avg_gap", "forget_acc", "over")}
    for c in range(n):
        m, _ = ex.metrics(run["logits_F"][c].astype(np.float64), run["logits_mia_test"][c].astype(np.float64),
                          run["logits_mia_retain"][c].astype(np.float64), float(run["test_acc"][c]),
                          float(run["retain_acc"][c]), sel)
        for k in S:
            S[k][c] = m[k]
    S["step"] = np.asarray(run["steps"])
    S["drop"] = tune_drop(run)
    return S


def analyze_run(run, ex, sel):
    """Mọi thứ cần từ một run, tính một lần: chỉ số ở 5 mốc, chuỗi theo checkpoint (đường cong, nội suy), log."""
    return dict(log=run["log"], ms={key: at_milestone(run, ex, key, sel) for key in KEYS}, series=run_series(run, ex, sel))


def analyze_cell(root, exp, method, ex, extras=False, fams=None):
    """{sid: phân tích} cho các run đã xong của một ô (dataset, phương pháp); chỉ đọc mỗi run một lần."""
    out = {}
    for sid in all_sids(extras):
        if fams is not None and family_of(sid) not in fams:
            continue
        r = load_run(root, exp, method, sid)
        if r is None:
            continue
        out[sid] = analyze_run(r, ex, ex.masks[sid])
        del r
    return out


def family_stats(an, fam, key, ex, method, extras=False):
    """Gộp các seed của một chiến lược ở mốc `key` từ kết quả analyze_cell. Giữ mảng theo seed (K, nT) để so sánh ghép cặp."""
    sids = [s for s in all_sids(extras) if family_of(s) == fam]
    runs = [(s, an[s]) for s in sids if s in an]
    ok = [(s, r, r["ms"][key]) for s, r in runs if r["ms"].get(key) is not None]
    out = dict(family=fam, n_total=len(sids), n_runs=len(runs), n_reached=len(ok), milestone=key)
    if not ok:
        return out
    ok.sort(key=lambda x: seed_of(x[0]))
    out["seeds"] = [seed_of(s) for s, _, _ in ok]
    for name in ("kl_ps", "ua_ps", "mia_ps"):
        out[name] = np.stack([a[name] for _, _, a in ok])
    out["gap_ra_seeds"] = np.array([a["gap_ra"] for _, _, a in ok])
    out["gap_ta_seeds"] = np.array([a["gap_ta"] for _, _, a in ok])
    seed_kl = [a["kl"] for _, _, a in ok]
    out["kl_min"], out["kl_max"] = min(seed_kl), max(seed_kl)
    for k in [k for k in ok[0][2] if k not in ARRAY_KEYS]:
        v = np.array([a[k] for _, _, a in ok], float)
        out[k] = float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan")
        out[k + "_std"] = float(np.nanstd(v)) if not np.all(np.isnan(v)) else float("nan")
    refs = [ex.auroc_membership(ex.logits["R"], ex.mia_test["R"], ex.masks[s]) for s, _, _ in ok]
    out["auroc_unsel_R"] = float(np.nanmean(refs)) if not np.all(np.isnan(refs)) else float("nan")
    out["n_sel_test"] = float(np.mean([(ex.masks[s] & ex.test).sum() for s, _, _ in ok]))
    lg0 = ok[0][1]["log"]
    cfg = dict(seed_rs=",".join(str(seed_of(s)) for s, _, _ in ok) if fam.startswith(("s_", "RAND_")) else "",
               seed_unlearn=",".join(str(seed_of(s)) for s, _, _ in ok), t_star=lg0.get("t_star"), steps=int(ok[0][2]["step"]),
               ta_drop_tune=float(np.mean([a["ta_drop_tune"] for _, _, a in ok])),
               stop_reason=",".join(sorted({r["log"].get("stop_reason", "") for _, r, _ in ok})))
    cfg.update(_hp_cols(lg0.get("hp", {}), method))
    out["cfg"] = cfg
    t_re = ex.timing["train_R"]
    tot1, tot3, sel1, sel3, unl = [], [], [], [], []
    for s, _, a in ok:
        a1, a3 = t_select(s, ex)
        if a1 is None:
            continue
        tot1.append((a1 + a["t_unlearn"]) / t_re)
        tot3.append((a3 + a["t_unlearn"]) / t_re)
        sel1.append(a1 / t_re)
        sel3.append(a3 / t_re)
        unl.append(a["t_unlearn"] / t_re)
    if tot1:
        out.update(cost1_med=float(np.median(tot1)), cost1_min=min(tot1), cost1_max=max(tot1),
                   cost3_med=float(np.median(tot3)), cost3_min=min(tot3), cost3_max=max(tot3),
                   tsel1_med=float(np.median(sel1)), tsel3_med=float(np.median(sel3)), tunl_med=float(np.median(unl)))
    else:
        out["cost_invalid"] = True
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


def boot_series(a, boot):
    """Trung bình theo mẫu rồi theo seed của một mảng (K, n) ở từng lần lấy mẫu lại -> (B + 1,)."""
    a = np.atleast_2d(np.asarray(a, float))
    K = a.shape[0]
    sidx = boot.seeds(K)
    per = a[:, boot.idx].mean(2)                                 # (K, B + 1)
    return per[sidx.T, np.arange(per.shape[1])[None, :]].mean(0)


def boot_diff(a, b, boot):
    """Hiệu số trung bình (a - b) ghép cặp theo mẫu và theo seed; (điểm, cận dưới, cận trên). a, b: (K, n) hoặc (n,)."""
    return _ci(boot_series(np.atleast_2d(a) - np.atleast_2d(b), boot))


def _pick(st, seeds, names):
    ix = [st["seeds"].index(s) for s in seeds]
    return {n: st[n][ix] for n in names}


def _common(a, b):
    return sorted(set(a["seeds"]) & set(b["seeds"]))


def gap_series(sub, ex, boot):
    """Avg Gap (trung bình 4 khoảng cách tới R, mỗi seed rồi trung bình qua seed) ở từng lần lấy mẫu lại -> (B + 1,).
    UA và MIA tính lại trên mẫu F_test được chọn lại (cả của U lẫn của R); RA, TA không phụ thuộc mẫu F_test."""
    K = sub["ua_ps"].shape[0]
    idx, sidx = boot.idx, boot.seeds(K)
    ua = sub["ua_ps"][:, idx].mean(2)
    mia = sub["mia_ps"][:, idx].mean(2)
    uaR = ex.ua_ps_R[idx].mean(1)
    miaR = ex.mia_ps_R[idx].mean(1)
    gap = (np.abs(ua - uaR[None]) + np.abs(mia - miaR[None]) + sub["gap_ra_seeds"][:, None] + sub["gap_ta_seeds"][:, None]) / 4
    return gap[sidx.T, np.arange(gap.shape[1])[None, :]].mean(0)


def paired_diffs(a, b, ex, boot):
    """(hiệu số KL, hiệu số Avg Gap) của a - b, ghép cặp theo seed chung; mỗi cái là (điểm, cận dưới, cận trên).
    None nếu không có seed chung."""
    common = _common(a, b)
    if not common:
        return None
    A = _pick(a, common, ("kl_ps", "ua_ps", "mia_ps", "gap_ra_seeds", "gap_ta_seeds"))
    B = _pick(b, common, ("kl_ps", "ua_ps", "mia_ps", "gap_ra_seeds", "gap_ta_seeds"))
    return boot_diff(A["kl_ps"], B["kl_ps"], boot), _ci(gap_series(A, ex, boot) - gap_series(B, ex, boot))


def cell_gate(root, exp, method, ex=None, extras=False, an=None):
    """ORACLE không được kém RAND (KL(R||U) ở mốc chính 1.0 T*). -> (ok, thông điệp). Chỉ gắn cờ, không dừng.
    Nếu ORACLE hoặc RAND không nằm trong lịch chiến lược (đang tắt bằng ### trong select_v3.strategy_ids) thì bỏ qua cổng, không gắn cờ."""
    configured = {family_of(s) for s in all_sids(extras)}
    if not {"ORACLE", "RAND_s_rs", "RAND_s_hybrid"} <= configured:
        return True, f"[{exp}/{method}] cổng ORACLE >= RAND bỏ qua: ORACLE hoặc RAND không được chạy"
    ex = ex or ExpData(root, exp)
    fams = ("ORACLE", "RAND_s_rs", "RAND_s_hybrid")
    an = an if an is not None else analyze_cell(root, exp, method, ex, extras, fams)
    orc = family_stats(an, "ORACLE", MAIN_KEY, ex, method, extras)
    rands = [family_stats(an, f"RAND_{s}", MAIN_KEY, ex, method, extras) for s in ("s_rs", "s_hybrid")]
    if "kl" not in orc or any("kl" not in r for r in rands):
        return False, (f"[{exp}/{method}] ORACLE hoặc RAND chưa có run tới mốc {MAIN_KEY} T*: không so được.")
    r = float(np.mean([x["kl"] for x in rands]))
    ok = orc["kl"] <= r
    return ok, (f"[{exp}/{method}] KL(R||U) ở {MAIN_KEY} T*: ORACLE {orc['kl']:.4f}, RAND (trung bình hai họ) "
                f"{r:.4f} -> {'ORACLE không kém RAND' if ok else 'ORACLE KÉM RAND (cờ)'}")


# ============================================================================
# Tiêu chí P1-P4 và chi phí (mốc chính 1.0 T*)
# ============================================================================
def cell_criteria(stats, ex, boot):
    """P1 (chính): S hơn ALL; P2: S hơn RAND cùng cỡ; P3: chi phí T_total/T_retrain <= 0.30; P4 (báo cáo): S hơn conf_O.
    'Hơn' = KL(R||U) VÀ Avg Gap đều thấp hơn, cả hai hiệu số ghép cặp (theo seed và theo mẫu F_test) có cận trên của CI < 0.
    RAND và ORACLE là tùy chọn (có thể đang tắt): nếu thiếu thì P2 = None (không đánh giá, không bắt buộc), không có cận trên ORACLE;
    ô đạt khi P1 và P3 đúng và P2 không sai."""
    out = dict(kl0=float(ex.kl0.mean()), floor=float(ex.floor.mean()), per_S={}, notes=[])
    gap = out["kl0"] - out["floor"]
    out["gap"] = gap
    if gap <= 0:
        out["notes"].append("KL(R||O) không lớn hơn sàn nhiễu: không có khoảng cách để cải thiện")

    def have(f):
        return "kl_ps" in stats.get(f, {})
    miss = [f for f in ("ALL", "conf_O") if not have(f)]
    orc = stats.get("ORACLE") if have("ORACLE") else None
    for S in ("s_rs", "s_hybrid"):
        r = dict(S=S)
        miss_S = miss + [f for f in (S,) if not have(f)]
        if miss_S:
            r.update(evaluable=False, passed=False, why=f"chưa có run tới mốc {MAIN_KEY} T* hoặc thiếu run: {sorted(set(miss_S))}")
            out["per_S"][S] = r
            continue
        s, co, al = stats[S], stats["conf_O"], stats["ALL"]
        rd = stats.get(f"RAND_{S}") if have(f"RAND_{S}") else None
        pc, pa = paired_diffs(s, co, ex, boot), paired_diffs(s, al, ex, boot)
        pr = paired_diffs(s, rd, ex, boot) if rd is not None else None
        po = paired_diffs(orc, rd, ex, boot) if (orc is not None and rd is not None) else None
        if None in (pc, pa) or (rd is not None and pr is None):
            r.update(evaluable=False, passed=False, why="không có seed chung giữa S và chiến lược so sánh")
            out["per_S"][S] = r
            continue
        r["d_conf"], r["g_conf"] = pc
        r["d_all"], r["g_all"] = pa
        others = [o for o in (co, al, rd) if o is not None]
        r["n_seeds"] = min(len(_common(s, o)) for o in others)
        r["p1"] = bool(r["d_all"][2] < 0 and r["g_all"][2] < 0)
        r["p4_better_than_conf"] = bool(r["d_conf"][2] < 0 and r["g_conf"][2] < 0)
        if pr is not None:
            r["d_rand"], r["g_rand"] = pr
            r["p2"] = bool(r["d_rand"][2] < 0 and r["g_rand"][2] < 0)
        else:
            r["p2"] = None                                         # RAND không chạy: không đánh giá
        r["cost1"] = s.get("cost1_med", float("nan"))
        r["cost3"] = s.get("cost3_med", float("nan"))
        r["cost_ok"] = bool(r["cost1"] <= C.V3_COST_MAX) if not np.isnan(r["cost1"]) else False
        r["p3"] = bool(r["cost_ok"])
        r["improve"] = float("nan")
        r["d_oracle_rand"] = None
        r["oracle_better_than_rand"] = None
        if po is not None:
            r["d_oracle_rand"] = po[0]
            r["oracle_better_than_rand"] = bool(po[0][2] < 0)
            den = rd["kl"] - orc["kl"]
            r["improve"] = float((rd["kl"] - s["kl"]) / den) if den > 0 else float("nan")
        r["evaluable"] = True
        r["passed"] = bool(r["p1"] and r["p3"] and r["p2"] is not False)
        r["better_than_all"] = r["p1"]
        r["beneficial"] = r["passed"]
        if "tunl_med" in s and "tunl_med" in al:                    # T_select + T_unlearn(U) < T_unlearn(ALL)?
            r["cheaper_than_all"] = bool(s["tsel1_med"] + s["tunl_med"] < al["tunl_med"])
        out["per_S"][S] = r
    ev = [r for r in out["per_S"].values() if r["evaluable"]]
    out["evaluable"] = bool(ev)
    out["cell_pass"] = any(r["passed"] for r in ev)
    out["cell_beneficial"] = any(r["beneficial"] for r in ev)
    known = [r["oracle_better_than_rand"] for r in ev if r["oracle_better_than_rand"] is not None]
    out["oracle_not_better"] = bool(known) and not any(known)
    out["not_better_than_all"] = bool(ev) and not any(r["better_than_all"] for r in ev)
    out["p2_not_evaluated"] = bool(ev) and all(r["p2"] is None for r in ev)
    return out


# ============================================================================
# Phân tích phụ: nội suy tại TA drop = delta (đo trên tune_test_idx) và "tốt nhất trong các checkpoint có TA drop <= delta"
# ============================================================================
def interp_value(S, key, delta):
    """Nội suy tuyến tính giá trị `key` tại TA drop = delta giữa hai checkpoint kề nhau; NaN nếu chưa tới delta (không ngoại suy)."""
    d, v = S["drop"], S[key]
    c = next((i for i in range(1, len(d)) if d[i] >= delta - 1e-9), None)
    if c is None:
        return float("nan")
    x0, x1 = d[c - 1], d[c]
    w = 1.0 if x1 <= x0 else min(max((delta - x0) / (x1 - x0), 0.0), 1.0)
    return float(v[c - 1] + w * (v[c] - v[c - 1]))


def best_le(S, key, delta):
    """Giá trị nhỏ nhất của `key` trong các checkpoint có TA drop <= delta. Dùng R để chọn checkpoint (cận trên), áp dụng giống nhau cho mọi chiến lược."""
    m = S["drop"] <= delta + 1e-9
    return float(np.nanmin(S[key][m])) if m.any() else float("nan")


def interp_rows(an, method, exp, fs, extras=False):
    rows = []
    fams = []
    for s in all_sids(extras):
        if family_of(s) not in fams:
            fams.append(family_of(s))
    for fam in fams:
        runs = [an[s] for s in all_sids(extras) if family_of(s) == fam and s in an]
        if not runs:
            continue
        for dl in C.V3_INTERP_DELTAS:
            row = dict(forget_set=fs, dataset=exp, method=method, strategy=fam, delta=dl, n_runs=len(runs))
            for k in ("kl", "avg_gap", "forget_acc", "over"):
                v = np.array([interp_value(r["series"], k, dl) for r in runs])
                row[f"{k}_interp"] = float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan")
            row["n_reached"] = int(sum(not np.isnan(interp_value(r["series"], "kl", dl)) for r in runs))
            for k in ("kl", "avg_gap"):
                v = np.array([best_le(r["series"], k, dl) for r in runs])
                row[f"{k}_best_le"] = float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan")
            rows.append(row)
    return rows


# ============================================================================
# Hình và bảng
# ============================================================================
CURVE_METRICS = (("kl", "KL(R || U) trung bình, F_test"), ("avg_gap", "Avg Gap tới R"),
                 ("forget_acc", "forget acc (F_test)"), ("over", "OverForget_KL"))


def make_figures(fig_dir, cells, extras=False):
    """cells: {(exp, method): (ex, an)}. Mỗi (phương pháp, dataset) một hình: hàng trên theo số bước, hàng dưới theo TA drop
    (tune_test); mỗi chiến lược một đường (trung bình 3 seed) kèm vùng min-max giữa seed; vạch đứng là các mốc theo T*."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    fams = ["ALL", "ORACLE", "conf_O", "s_rs", "s_hybrid", "RAND_s_rs", "RAND_s_hybrid"]
    for (exp, method), (ex, an) in cells.items():
        fig, axes = plt.subplots(2, len(CURVE_METRICS), figsize=(4.6 * len(CURVE_METRICS), 7.6), squeeze=False)
        for fam in fams:
            runs = [an[s]["series"] for s in all_sids(extras) if family_of(s) == fam and s in an]
            if not runs:
                continue
            n = max(len(r["step"]) for r in runs)

            def stack(key):
                return np.stack([np.pad(np.asarray(r[key], float), (0, n - len(r[key])), constant_values=np.nan) for r in runs])
            steps, drop = np.nanmean(stack("step"), 0), np.nanmean(stack("drop"), 0)
            order = np.argsort(drop, kind="stable")
            for j, (k, _) in enumerate(CURVE_METRICS):
                Y = stack(k)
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
                ax.set_title(f"{method}, dataset {exp}", fontsize=8)
            for v in ms.values():
                axes[0][j].axvline(v, color="lightgray", lw=0.6)
            axes[0][j].legend(fontsize=5)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"curves_{method}_{exp}.png"), dpi=110)
        plt.close(fig)


def _f(x, nd=4):
    return "NaN" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _ci_s(t):
    return f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"


def _pm(r, k, nd=4):
    return f"{_f(r.get(k), nd)} ± {_f(r.get(k + '_std'), nd)}"


def _cost(r, k):
    if k + "_med" in r:
        return f"{_f(r[k + '_med'], 3)} [{_f(r[k + '_min'], 3)}, {_f(r[k + '_max'], 3)}]"
    return "không hợp lệ" if r.get("cost_invalid") else ""


TABLE_COLS = ["ua", "ra", "ta", "mia", "avg_gap", "kl", "leak", "over", "js", "act_dist"]


def flat_row(fs, exp, method, st):
    """Một dòng của report_table_fs*.csv: chỉ số + các cột cấu hình bắt buộc (mục 5)."""
    row = dict(forget_set=fs, dataset=exp, method=method, strategy=st["family"], milestone=st["milestone"])
    row.update({k: v for k, v in st.items() if k not in ARRAY_KEYS and k not in ("family", "milestone")})
    row.update(st.get("cfg", {}))
    return row


def cell_table_lines(results):
    """Bảng kết luận theo ô; trả (dòng, số ô đạt, số ô đánh giá được, số ô INVALID)."""
    L = ["| ô | s_rs | s_hybrid | đạt P1-P3 | có lợi chi phí (P1-P3 và <= 0.30) | ghi chú |", "|---|---|---|---|---|---|"]
    n_pass = n_eval = n_inv = 0
    for (exp, method), cr in results.items():
        inv = cr.get("invalid", (0, 0))
        if inv[0] > 0:
            n_inv += 1
            L.append(f"| {exp}/{method} | INVALID ({inv[0]}/{inv[1]} run NaN) | INVALID | INVALID | INVALID | "
                     "phương pháp có run NaN hoặc 0 checkpoint: không dùng kết quả của ô này |")
            continue

        def lab(S, cr=cr):
            r = cr["per_S"][S]
            if not r["evaluable"]:
                return "chưa đánh giá được"
            p2 = "n/a (RAND không chạy)" if r["p2"] is None else ("ok" if r["p2"] else "no")
            return (f"P1 {'ok' if r['p1'] else 'no'}, P2 {p2}, P3 {'ok' if r['p3'] else 'no'}; "
                    f"P4 {'ok' if r['p4_better_than_conf'] else 'no'}; chi phí {_f(r['cost1'], 2)}")
        notes = list(cr["notes"])
        if cr.get("evaluable") and cr["oracle_not_better"]:
            notes.append("(c) ORACLE không hơn RAND")
        if cr.get("p2_not_evaluated"):
            notes.append("P2 và ORACLE không chạy")
        if cr.get("evaluable") and cr["not_better_than_all"]:
            notes.append("(b) chọn lọc không hơn ALL")
        L.append(f"| {exp}/{method} | {lab('s_rs')} | {lab('s_hybrid')} | "
                 f"{'ĐẠT' if cr.get('cell_pass') else ('KHÔNG ĐẠT' if cr.get('evaluable') else 'chưa đủ')} | "
                 f"{'có' if cr.get('cell_beneficial') else ('không' if cr.get('evaluable') else 'chưa đủ')} | {'; '.join(notes)} |")
        n_eval += int(bool(cr.get("evaluable")))
        n_pass += int(bool(cr.get("cell_pass")))
    return L, n_pass, n_eval, n_inv


def write_report_md(path, exps, results, rows, interp, extras=False, title="Report v3: bảng đầy đủ"):
    L = [f"# {title}\n"]
    for exp, ex in exps.items():
        L += [f"## Tham chiếu, dataset {exp}\n",
              "| model | " + " | ".join(TABLE_COLS) + " | UA clean (B) |", "|---|" + "---|" * (len(TABLE_COLS) + 1)]
        for k in ("O", "R", "R2"):
            m = ex.ref_metrics[k]
            ua_c = "" if np.isnan(m["forget_acc_clean"]) else _f(1 - m["forget_acc_clean"], 4)
            L.append(f"| {k} | " + " | ".join(_f(m.get(c), 4) if c in m else "" for c in TABLE_COLS) + f" | {ua_c} |")
        L.append(f"\nSàn nhiễu (R2 coi như U): Avg Gap = {_f(ex.ref_metrics['R2'].get('avg_gap'))}, KL(R||R2) = {_f(ex.ref_metrics['R2']['kl'])}. "
                 f"Điểm xuất phát (U = O): Avg Gap = {_f(ex.ref_metrics['O'].get('avg_gap'))}, KL(R||O) = {_f(ex.ref_metrics['O']['kl'])}.\n")
        L += ["| S | θ | BA cal | BA test | |U| (cả F) | |U| trong F_test | TPR test | TNR test |", "|---|---|---|---|---|---|---|---|"]
        for sid in strategy_ids(extras)[0] + strategy_ids(extras)[1]:
            i = ex.sel_info.get(sid)
            if i and "theta" in i and not (family_of(sid) == "conf_O" and seed_of(sid) > 0):
                L.append(f"| {sid} | {_f(i['theta'], 5)} | {_f(i['ba_cal'], 3)} | {_f(i['ba_test'], 3)} | {i['n_selected']} | "
                         f"{i['n_selected_test']} | {_f(i['tpr_test'], 3)} | {_f(i['tnr_test'], 3)} |")
        L.append("")
    head = [c.upper() if c in ("ua", "ra", "ta", "mia") else c for c in TABLE_COLS]
    for (exp, method), cr in results.items():
        inv = cr.get("invalid", (0, 0))
        L += [f"## {exp} / {method}" + (f"  **INVALID ({inv[0]}/{inv[1]} run NaN)**" if inv[0] else "") + "\n",
              f"KL(R||O) = {_f(cr['kl0'])}; sàn nhiễu KL(R||R2) = {_f(cr['floor'])}; khoảng cách = {_f(cr['gap'])}.\n"]
        for S, r in cr["per_S"].items():
            if not r["evaluable"]:
                L.append(f"- {S}: {r['why']}")
                continue
            vs_rand = f"vs RAND {_ci_s(r['d_rand'])} | {_ci_s(r['g_rand'])}" if "d_rand" in r else "vs RAND: không chạy"
            orc_rand = f"ORACLE - RAND (KL) {_ci_s(r['d_oracle_rand'])}" if r.get("d_oracle_rand") else "ORACLE - RAND: không chạy"
            L.append(f"- {S} (hiệu số ghép cặp theo seed, KL | Avg Gap; điểm [CI 95%]): vs ALL {_ci_s(r['d_all'])} | {_ci_s(r['g_all'])}; "
                     f"{vs_rand}; vs conf_O {_ci_s(r['d_conf'])} | {_ci_s(r['g_conf'])}; "
                     f"{orc_rand}; cải thiện (phụ) {_f(r['improve'], 3)}; "
                     f"chi phí 1 seed {_f(r['cost1'], 3)}, 3 seed {_f(r['cost3'], 3)}; "
                     f"T_select + T_unlearn(U) < T_unlearn(ALL): {r.get('cheaper_than_all', 'n/a')}")
        L.append("")
        for key in [MAIN_KEY] + [k for k in KEYS if k != MAIN_KEY]:
            L += [f"### mốc {key} T*{' (chính)' if key == MAIN_KEY else ' (phụ)'}\n",
                  "| chiến lược | seed đạt | bước | " + " | ".join(head) + " | KL ± std [seed min, max] | Avg Gap ± std | UA need | UA noneed | "
                  "UA selected | UA unselected | giảm retain | TA drop (tune) | AUROC unsel (U / R) | T_select/T_retrain (1 seed) | "
                  "T_unlearn/T_retrain | T_total/T_retrain 1 seed [min, max] | T_total/T_retrain 3 seed |",
                  "|---|---|---|" + "---|" * (len(TABLE_COLS) + 14)]
            for r in [x for x in rows if x["dataset"] == exp and x["method"] == method and x["milestone"] == key]:
                if r["n_reached"] == 0:
                    L.append(f"| {r['strategy']} | 0/{r['n_runs']} | | not_reached |" + " |" * (len(TABLE_COLS) + 13))
                    continue
                L.append(f"| {r['strategy']} | {r['n_reached']}/{r['n_total']} | {r.get('steps', '')} | " +
                         " | ".join(_f(r.get(c), 4) for c in TABLE_COLS) +
                         f" | {_pm(r, 'kl')} [{_f(r['kl_min'])}, {_f(r['kl_max'])}] | {_pm(r, 'avg_gap')} | {_f(r.get('ua_need'))} | "
                         f"{_f(r.get('ua_noneed'))} | {_f(r.get('ua_selected'))} | {_f(r.get('ua_unselected'))} | "
                         f"{_f(r.get('retain_drop'), 2)} | {_f(r.get('ta_drop_tune'), 2)} | "
                         f"{_f(r.get('auroc_unsel'), 3)} / {_f(r.get('auroc_unsel_R'), 3)} | {_f(r.get('tsel1_med'), 3)} | "
                         f"{_f(r.get('tunl_med'), 3)} | {_cost(r, 'cost1')} | {_f(r.get('cost3_med'), 3)} |")
            L.append("")
        ep = [x for x in rows if x["dataset"] == exp and x["method"] == method and x["milestone"] == MAIN_KEY
              and x["strategy"] in ("ALL", "ALL_ep", "s_rs", "s_hybrid") and x["n_reached"] > 0]
        if any(x["strategy"] == "ALL_ep" for x in ep):
            L += [f"### biến thể cùng số epoch trên forget set (mốc {MAIN_KEY} T*, chỉ báo cáo ở mốc này)\n",
                  "ALL_ep: ALL chạy số bước nhân với |F| / |U(s_hybrid)| để mỗi mẫu forget được thấy số lần như ở tập đã chọn "
                  "(cùng batch size). Tách hiệu ứng 'ALL thấy mỗi mẫu ít lần hơn' khỏi hiệu ứng chọn mẫu.\n",
                  "| chiến lược | bước | KL ± std | Avg Gap ± std | UA | TA | RA |", "|---|---|---|---|---|---|---|"]
            for x in ep:
                L.append(f"| {x['strategy']} | {x.get('steps', '')} | {_pm(x, 'kl')} | {_pm(x, 'avg_gap')} | {_f(x.get('ua'))} | "
                         f"{_f(x.get('ta'))} | {_f(x.get('ra'))} |")
            L.append("")
        ir = [x for x in interp if x["dataset"] == exp and x["method"] == method]
        if ir:
            L += ["### phân tích phụ: cùng utility (TA drop đo trên tune_test_idx, không phải test báo cáo)\n",
                  "Nội suy tuyến tính tại TA drop = δ (NaN nếu chưa tới δ, không ngoại suy). 'best ≤ δ' là cận trên: lấy checkpoint tốt "
                  "nhất trong các checkpoint có TA drop ≤ δ, dùng R để chọn, áp dụng giống nhau cho mọi chiến lược.\n",
                  "| chiến lược | δ | seed tới δ | KL (nội suy) | Avg Gap (nội suy) | forget acc | OverForget_KL | KL best ≤ δ | Avg Gap best ≤ δ |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for x in ir:
                L.append(f"| {x['strategy']} | {x['delta']} | {x['n_reached']}/{x['n_runs']} | {_f(x['kl_interp'])} | "
                         f"{_f(x['avg_gap_interp'])} | {_f(x['forget_acc_interp'])} | {_f(x['over_interp'])} | "
                         f"{_f(x['kl_best_le'])} | {_f(x['avg_gap_best_le'])} |")
            L.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def optuna_section(out):
    """Mục Optuna của summary.md: kết quả từng phương pháp, độ lệch seed, T*, thời gian (không tính vào T_total)."""
    L = []
    for m in METHODS:
        p = os.path.join(out, f"tune_result_{m}.json")
        if not os.path.exists(p):
            L.append(f"- {m}: chưa có kết quả Optuna")
            continue
        r = json.load(open(p))
        if r.get("status") == "incomplete":
            L.append(f"- {m}: Optuna chưa xong ({r.get('n_finished')} trial)")
            continue
        sd = f", độ lệch giữa 3 seed của bộ được chọn {r['value_std']:.4f} (trung bình {r['value_mean']:.4f}, "\
             f"seed: {', '.join(f'{v:.4f}' for v in r['seed_values'])})" if "value_std" in r else ""
        ts = f"; T* = {r['t_star']} (best_step 3 seed: {r.get('best_steps')})" if "t_star" in r else ""
        L.append(f"- {m}: **{r['status'].upper()}**; {r['n_trials']} trial hoàn thành hoặc prune (tối đa {C.V3_OPTUNA[m]['n']}), "
                 f"tỉ lệ NaN {r['nan_frac']:.2f}; Avg Gap của O = {r.get('avg_gap_O', float('nan')):.4f}, bộ chọn giảm {r.get('gain_ratio', 0.0) * 100:.1f}%"
                 f"{sd}{ts}; thời gian Optuna {r['spent_optuna'] / 60:.1f} phút + chạy lại top-5 x 3 seed {r.get('rerun_seconds', 0.0) / 60:.1f} phút "
                 f"(chi phí của thí nghiệm, không tính vào T_total/T_retrain)"
                 + (f"; sát biên {r['boundary']['hits']}, đã mở biên một lần" if r.get("boundary", {}).get("done") else "")
                 + (f"; LÝ DO THẤT BẠI: {'; '.join(r['failure_reasons'])}" if r.get("failure_reasons") else ""))
        if "hp" in r:
            L.append(f"  - siêu tham số: `{json.dumps(r['hp'])}`")
    return L


def write_summary(out, per_fs, flags, extras=False):
    """summary.md toàn cục: cờ, Optuna, kết luận theo ô và theo forget set, tổng hợp qua forget set."""
    S_ = ["# Summary v3: unlearn chọn lọc\n",
          "Chỉ số liệu đã chạy. Đánh giá chính trên toàn bộ F_test (250 mẫu); θ hiệu chuẩn trên F_cal. "
          "So sánh ở NGÂN SÁCH BƯỚC CỐ ĐỊNH: mọi chiến lược cùng (dataset, phương pháp) dùng cùng hparams, cùng batch size, cùng seed unlearn "
          f"và chạy đúng cùng số bước T_max = {C.V3_TMAX_FACTOR} T*; không có điều kiện dừng nào theo TA hay retain.\n",
          f"- Mốc chính {MAIN_KEY} T*; mốc phụ {', '.join(frac_key(f) for f in C.V3_MILESTONES if frac_key(f) != MAIN_KEY)} T*. "
          f"Yêu cầu >= {C.V3_CELLS_REQUIRED}/6 ô mỗi forget set; trần chi phí T_total/T_retrain <= {C.V3_COST_MAX}.",
          "- Mọi chiến lược chạy 3 seed unlearn (cả ALL, ORACLE, conf_O); seed unlearn i ghép với seed R_s i; bootstrap 2000 lần theo mẫu "
          "F_test và theo seed.",
          "- Mẫu F không thuộc tập unlearn không tham gia (không là forget, không là retain).\n",
          "## Cờ (chỉ gắn cờ, không dừng)\n"]
    S_ += [f"- {f}" for f in flags] if flags else ["- không có cờ"]
    S_ += ["", "## Optuna (mục 3c, chỉ A, forget set 0)\n"] + optuna_section(out) + [""]
    invalid_any = False
    agg = {}
    for fs, d in per_fs.items():
        lines, n_pass, n_eval, n_inv = cell_table_lines(d["results"])
        invalid_any |= n_inv > 0
        done_all = len(d["results"]) == 6 and n_eval == 6
        verdict = ("**Đạt tổng thể (a)**." if done_all and n_pass >= C.V3_CELLS_REQUIRED else
                   "**Không đạt tổng thể.**" if done_all else "Chưa đủ 6 ô hợp lệ để kết luận tổng thể; không loại ô nào.")
        S_ += [f"## Forget set {fs}: kết luận theo ô (mốc chính {MAIN_KEY} T*)\n"] + lines + \
              [f"\nSố ô đạt P1-P3: {n_pass}/6 (đánh giá được: {n_eval}/6, INVALID: {n_inv}). {verdict}\n"]
        agg[fs] = (n_pass, n_eval, n_inv)
        for (exp, method), cr in d["results"].items():
            for r in [x for x in d["rows"] if x["dataset"] == exp and x["method"] == method and x["milestone"] == MAIN_KEY
                      and x["n_reached"] > 0]:
                agg.setdefault(("kl", exp, method, r["strategy"]), []).append(r["kl"])
    if len(per_fs) > 1:
        S_ += ["## Tổng hợp qua forget set\n", "| forget set | ô đạt P1-P3 | đánh giá được | INVALID |", "|---|---|---|---|"]
        S_ += [f"| {fs} | {agg[fs][0]}/6 | {agg[fs][1]}/6 | {agg[fs][2]} |" for fs in per_fs]
        S_ += ["", "KL(R||U) ở mốc chính, trung bình ± độ lệch chuẩn qua forget set (số forget set có dữ liệu trong ngoặc):\n",
               "| ô | họ chiến lược | KL(R||U) |", "|---|---|---|"]
        for k, v in agg.items():
            if isinstance(k, tuple):
                S_.append(f"| {k[1]}/{k[2]} | {k[3]} | {np.mean(v):.4f} ± {np.std(v):.4f} ({len(v)}) |")
        S_.append("")
    if any(cr.get("p2_not_evaluated") for d in per_fs.values() for cr in d["results"].values()):
        S_.append("**RAND và ORACLE không được chạy** (tắt bằng `###` trong `select_v3.strategy_ids`). Hệ quả: P2 (hơn RAND cùng cỡ), cận trên "
                  "ORACLE, kết cục (c) và cổng ORACLE >= RAND không đánh giá được. Một ô 'đạt' khi đó chỉ có nghĩa P1 (hơn ALL) và P3 (chi phí) "
                  "đúng; không phân biệt được lợi ích đến từ chọn đúng mẫu hay chỉ từ việc chọn ít mẫu hơn. Muốn kết luận đầy đủ như mục 6, "
                  "bật lại RAND (và ORACLE).\n")
    S_.append("Cell đạt nếu tồn tại S in {s_rs, s_hybrid} sao cho cùng một S thỏa P1, P2, P3 (P2 chỉ khi RAND được chạy). "
              "'Hơn' nghĩa là KL(R||U) VÀ Avg Gap đều thấp hơn, với cả hai hiệu số ghép cặp (theo seed và theo mẫu F_test) có khoảng tin cậy "
              "không chứa 0. P1 (chính): hơn ALL, ở cùng số bước (mốc 1.0 T*). P2: hơn RAND cùng cỡ. "
              "P3 (chi phí): T_total / T_retrain <= 0.30 (xét theo T_select một seed R_s, cách dùng thực tế; cột ba seed nằm trong `report_fs*.md`). "
              "P4 (báo cáo): hơn conf_O. Phụ: (KL_RAND - KL_S) / (KL_RAND - KL_ORACLE) >= 0.5. "
              "Bốn kết cục: (a) đạt; (b) chọn lọc không hơn ALL ở cùng số bước; (c) ORACLE không hơn RAND; (d) hơn ALL nhưng không hơn conf_O (P4). "
              "Tiêu chí không đổi sau khi thấy số.\n")
    S_.append("**Hai cách đọc chi phí (không chọn cách đẹp hơn):** θ được hiệu chuẩn bằng R và R2 (cần retrain đầy đủ); chi phí đó KHÔNG nằm trong "
              "T_total vì là chi phí của thí nghiệm. Vì vậy T_total/T_retrain là chi phí của một quy trình cần một quy tắc chọn θ không cần R "
              "(ví dụ hạng cố định, chưa kiểm chứng). ORACLE cần R và s_main nên không có chi phí hợp lệ, chỉ làm mốc chất lượng. "
              "Thời gian Optuna là chi phí của thí nghiệm và nằm riêng trong `timing.csv` (step = optuna).\n")
    S_ += ["## Giới hạn (mục 9)\n",
           "- Không phải xóa theo yêu cầu quyền riêng tư: mẫu không được chọn vẫn nằm trong dữ liệu đã train; \"không cần quên\" chỉ nghĩa là đầu ra "
           "của O gần R trên mẫu đó. MIA và AUROC membership là bước an toàn tối thiểu, không phải chứng nhận.",
           "- \"Cần quên\" định nghĩa bằng KL với ngưỡng 0.5 từ R và R2; θ hiệu chuẩn bằng chúng, ngoài thực tế không có.",
           "- Siêu tham số và T* tìm trên A, chiến lược ALL, theo Avg Gap tới R (có dùng R, như các benchmark), dùng lại cho B; T* rút ra từ ALL nên mốc "
           "chính có thể có lợi cho ALL (các mốc 0.75 và 1.5 T* kiểm tra điều đó). Quy trình triển khai không có R nên không áp dụng cách tuning này.",
           "- Ở cùng số bước và cùng batch size, ALL (500 mẫu) thấy mỗi mẫu ít lần hơn tập đã chọn (khoảng 250 mẫu); đây là hiệu ứng thật của việc chọn "
           "nên giữ ở so sánh chính; biến thể cùng số epoch (`--same-epoch`) tách hiệu ứng này.",
           "- Nhiều forget set không phải nhiều model O độc lập hoàn toàn: cùng recipe, khác tập F và seed; một model O mỗi (forget set, dataset).",
           "- s_rs và s_hybrid được phát hiện sau khi xem kết quả v2; v3 là lần kiểm chứng đầu tiên trên unlearn thật.",
           "- So sánh cùng utility chỉ là phân tích phụ (nội suy theo TA drop trên tune_test_idx), không phải so sánh chính.",
           "- TA báo cáo tính trên ta_idx (không giao với MIA-test và tune_test)."]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(S_) + "\n")
    return invalid_any


def write_timing_csv(out, per_fs, extras=False):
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
                for sid in all_sids(extras):
                    if not run_done(root, exp, method, sid):
                        continue
                    z = np.load(os.path.join(run_path(root, exp, method, sid), "ckpts.npz"))
                    lg = json.load(open(os.path.join(run_path(root, exp, method, sid), "log.json")))
                    for st, sec in zip(z["steps"], z["train_seconds_cum"]):
                        rows.append(dict(forget_set=fs, dataset=exp, method=method, strategy=sid, seed=seed_of(sid), step=int(st),
                                         seconds=float(sec), gpu_name=lg.get("gpu", ""), commit=lg["commit"]))
    hp = json.load(open(os.path.join(out, "hparams.json"))) if os.path.exists(os.path.join(out, "hparams.json")) else {}
    for m in METHODS:
        p = os.path.join(out, f"tune_result_{m}.json")
        if os.path.exists(p):
            r = json.load(open(p))
            if "spent_optuna" in r:
                rows.append(dict(forget_set=0, dataset="A", method=m, strategy="optuna", seed=0, step="optuna",
                                 seconds=r["spent_optuna"] + r.get("rerun_seconds", 0.0), gpu_name=hp.get("gpu", ""),
                                 commit=hp.get("commit", "")))
    pd.DataFrame(rows).to_csv(os.path.join(out, "timing.csv"), index=False)


def write_runs_csv(out, per_fs, extras=False):
    """runs.csv (mục 5): mỗi run một dòng với đủ cột cấu hình: dataset, phương pháp, chiến lược, seed R_s, seed unlearn, lr, momentum,
    wd, clip, bn_mode, ratio hoặc alpha, T*, số bước, TA drop (tune_test, tại checkpoint cuối), stop_reason."""
    rows = []
    for fs, d in per_fs.items():
        for exp in d["exps"]:
            for method in METHODS:
                for sid in all_sids(extras):
                    if not run_done(d["root"], exp, method, sid):
                        continue
                    p = run_path(d["root"], exp, method, sid)
                    lg = json.load(open(os.path.join(p, "log.json")))
                    z = np.load(os.path.join(p, "ckpts.npz"))
                    a = z["tune_test_acc"] if "tune_test_acc" in z.files else z["test_acc"]
                    a = np.asarray(a, float)
                    fam = family_of(sid)
                    row = dict(forget_set=fs, dataset=exp, method=method, strategy=sid,
                               seed_rs=seed_of(sid) if fam.startswith(("s_", "RAND_")) else "", seed_unlearn=seed_of(sid))
                    row.update(_hp_cols(lg.get("hp", {}), method))
                    row.update(t_star=lg.get("t_star"), n_steps=int(z["steps"][-1]), step_scale=lg.get("step_scale", 1.0),
                               ta_drop_tune=float((a[0] - a[-1]) * 100), stop_reason=lg.get("stop_reason"),
                               n_forget=lg.get("n_forget"), seconds=lg.get("seconds"))
                    rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "runs.csv"), index=False)


def fs_root(out, fs):
    return os.path.join(out, f"fs{fs}")


def run_evaluation_v3(out, datasets=("A", "B"), forget_sets=(0,), flags=None, extras=False, n_boot=None):
    per_fs, crit_all, flags = {}, [], list(flags or [])
    for fs in forget_sets:
        root = fs_root(out, fs)
        exps, results, rows, interp, cells = {}, {}, [], [], {}
        for exp in datasets:
            if os.path.exists(os.path.join(root, exp, "reference.npz")) and os.path.exists(os.path.join(root, exp, "selection.npz")):
                exps[exp] = ExpData(root, exp)
        for exp, ex in exps.items():
            boot = Boot(ex.nT, n_boot or C.N_BOOT)
            fams = []
            for s in all_sids(extras):
                if family_of(s) not in fams:
                    fams.append(family_of(s))
            for method in METHODS:
                if not any(run_done(root, exp, method, s) for s in all_sids(extras)):
                    continue
                an = analyze_cell(root, exp, method, ex, extras)
                cells[(exp, method)] = (ex, an)
                stats = {}
                for key in KEYS:
                    for fam in fams:
                        st = family_stats(an, fam, key, ex, method, extras)
                        rows.append(flat_row(fs, exp, method, st))
                        if key == MAIN_KEY:
                            stats[fam] = st
                interp += interp_rows(an, method, exp, fs, extras)
                cr = cell_criteria(stats, ex, boot)
                cr["invalid"] = invalid_runs(root, exp, method, extras)
                if cr["invalid"][0] > 0:                                   # INVALID: không tính ô đạt
                    cr["cell_pass"] = cr["cell_beneficial"] = False
                    flags.append(f"[fs{fs}/{exp}/{method}] INVALID ({cr['invalid'][0]}/{cr['invalid'][1]} run NaN)")
                results[(exp, method)] = cr
        for (exp, method), cr in results.items():
            for S, r in cr["per_S"].items():
                crit_all.append(dict(forget_set=fs, exp=exp, method=method, S=S, evaluable=r["evaluable"], p1=r.get("p1"),
                                     p2=r.get("p2"), p3=r.get("p3"), p4=r.get("p4_better_than_conf"),
                                     passed=r["passed"] and cr["invalid"][0] == 0,
                                     improve=r.get("improve"), cost1=r.get("cost1"), cost3=r.get("cost3"),
                                     cost_ok=r.get("cost_ok"), beneficial=r.get("beneficial"),
                                     invalid=cr["invalid"][0] > 0, n_seeds=r.get("n_seeds"),
                                     diff_all=r["d_all"][0] if "d_all" in r else None,
                                     diff_all_hi=r["d_all"][2] if "d_all" in r else None,
                                     gap_all=r["g_all"][0] if "g_all" in r else None,
                                     gap_all_hi=r["g_all"][2] if "g_all" in r else None,
                                     diff_rand=r["d_rand"][0] if "d_rand" in r else None,
                                     diff_rand_hi=r["d_rand"][2] if "d_rand" in r else None,
                                     gap_rand=r["g_rand"][0] if "g_rand" in r else None,
                                     gap_rand_hi=r["g_rand"][2] if "g_rand" in r else None,
                                     diff_conf=r["d_conf"][0] if "d_conf" in r else None,
                                     diff_conf_hi=r["d_conf"][2] if "d_conf" in r else None,
                                     gap_conf=r["g_conf"][0] if "g_conf" in r else None,
                                     gap_conf_hi=r["g_conf"][2] if "g_conf" in r else None))
        first = next(iter(results), None)
        if first:
            ok, msg = cell_gate(root, first[0], first[1], exps[first[0]], extras, an=cells[first][1])
            if not ok:
                flags.append(f"[fs{fs}] " + msg)
        per_fs[fs] = dict(root=root, exps=exps, results=results, rows=rows)
        pd.DataFrame(rows).to_csv(os.path.join(out, f"report_table_fs{fs}.csv"), index=False)
        pd.DataFrame(interp).to_csv(os.path.join(out, f"report_interp_fs{fs}.csv"), index=False)
        make_figures(os.path.join(out, f"figures_fs{fs}"), cells, extras)
        write_report_md(os.path.join(out, f"report_fs{fs}.md"), exps, results, rows, interp, extras,
                        title=f"Report v3 (forget set {fs}): bảng đầy đủ")
    pd.DataFrame(crit_all).to_csv(os.path.join(out, "criteria_v3.csv"), index=False)
    write_timing_csv(out, per_fs, extras)
    write_runs_csv(out, per_fs, extras)
    invalid_any = write_summary(out, per_fs, flags, extras)
    print(f"đã ghi summary.md, report_fs*.md, report_table_fs*.csv, report_interp_fs*.csv, criteria_v3.csv, timing.csv, runs.csv, "
          f"figures_fs*/ ({sum(len(d['results']) for d in per_fs.values())} ô có dữ liệu)")
    return dict(per_fs=per_fs, invalid=invalid_any)
