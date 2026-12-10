"""v3: đánh giá chọn lọc ở cùng utility, chỉ số chuẩn, chi phí so với retrain, tiêu chí P1-P3 (mục 4-7b). Chỉ cần CPU."""
import json
import os

import numpy as np
import pandas as pd

from . import config as C
from .metrics_v3 import activation_distance, js_divergence, leak_overforget, membership_auc, mia_efficacy
from .scores import kl_full, log_softmax
from .select_v3 import family_of, load_selection, seed_of, strategy_ids

METHODS = C.V3_METHODS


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
        self.ref_metrics = {}
        for k in names:
            self.ref_metrics[k] = self.metrics(self.logits[k], self.mia_test[k], self.mia_ret[k], self.ta[k], self.ra[k], none)[0]

    # ------------------------------------------------------------------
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


def at_delta(run, ex, delta, sel):
    """Checkpoint đầu tiên mà TA giảm >= delta điểm phần trăm; None nếu chưa đạt (không ngoại suy)."""
    drop = (run["test_acc"][0] - run["test_acc"]) * 100
    idx = np.where(drop >= delta - 1e-9)[0]
    idx = idx[idx > 0]
    if len(idx) == 0:
        return None
    c = int(idx[0])
    U = run["logits_F"][c].astype(np.float64)
    mt, mr = run["logits_mia_test"][c].astype(np.float64), run["logits_mia_retain"][c].astype(np.float64)
    m, kl_ps = ex.metrics(U, mt, mr, float(run["test_acc"][c]), float(run["retain_acc"][c]), sel)
    m.update(step=int(run["steps"][c]), kl_ps=kl_ps, test_drop=float(drop[c]),
             retain_drop=float((run["retain_acc"][0] - run["retain_acc"][c]) * 100),
             t_unlearn=float(run["train_seconds_cum"][c]), auroc_unsel=ex.auroc_membership(U, mt, sel))
    return m


def t_select(sid, ex):
    """(một seed, ba seed) thời gian chọn, giây. ALL/RAND = 0; ORACLE = None (không có chi phí hợp lệ)."""
    tm = ex.timing
    fam = family_of(sid)
    if fam == "ALL" or fam.startswith("RAND_"):
        return 0.0, 0.0
    if fam == "ORACLE":
        return None, None
    if fam == "conf_O":
        return tm["infer_O"], tm["infer_O"]
    k = sid.rsplit("_k", 1)[1]
    t_rs = {int(a): b for a, b in tm["train_rs"].items()}
    extra_o = tm["infer_O"] if fam == "s_hybrid" else 0.0
    one = t_rs[int(k)] + tm["infer_Rs"] + extra_o
    three = sum(t_rs.values()) + len(t_rs) * tm["infer_Rs"] + extra_o
    return one, three


def invalid_runs(root, exp, method, extras=False):
    """(số run NaN hoặc 0 checkpoint, số run đã xong) của một ô; ghi `INVALID (n/N run NaN)` ở summary."""
    n_bad = n = 0
    for sid in sum(strategy_ids(extras), []):
        p = os.path.join(run_path(root, exp, method, sid), "log.json")
        if run_done(root, exp, method, sid) and os.path.exists(p):
            lg = json.load(open(p))
            n += 1
            n_bad += int(lg.get("stop_reason") == "nan" or lg.get("n_ckpt", 0) == 0)
    return n_bad, n


def family_stats(root, exp, method, fam, ex, delta, extras=False):
    """Gộp các seed của một chiến lược ở checkpoint δ."""
    sids = [s for s in sum(strategy_ids(extras), []) if family_of(s) == fam]
    runs = [(s, load_run(root, exp, method, s)) for s in sids if run_done(root, exp, method, s)]
    res = [(s, at_delta(r, ex, delta, ex.masks[s])) for s, r in runs]
    ok = [(s, a) for s, a in res if a is not None]
    out = dict(family=fam, n_total=len(sids), n_runs=len(runs), n_reached=len(ok), delta=delta)
    if not ok:
        return out
    out["kl_ps"] = np.mean([a["kl_ps"] for _, a in ok], axis=0)
    seed_kl = [a["kl"] for _, a in ok]
    out["kl_min"], out["kl_max"] = min(seed_kl), max(seed_kl)
    for k in [k for k in ok[0][1] if k not in ("kl_ps", "step")]:
        v = np.array([a[k] for _, a in ok], float)
        out[k] = float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan")
    refs = [ex.auroc_membership(ex.logits["R"], ex.mia_test["R"], ex.masks[s]) for s, _ in ok]
    out["auroc_unsel_R"] = float(np.nanmean(refs)) if not np.all(np.isnan(refs)) else float("nan")
    out["n_sel_test"] = float(np.mean([(ex.masks[s] & ex.test).sum() for s, _ in ok]))
    t_re = ex.timing["train_R"]
    tot1, tot3, sel1, sel3, unl = [], [], [], [], []
    for s, a in ok:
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


def boot_idx(n, B, seed=C.BOOT_SEED):
    rng = np.random.default_rng(seed)
    return np.vstack([np.arange(n), rng.integers(0, n, size=(B, n))])


def boot_diff(a, b, idx):
    """Hiệu số trung bình (a - b) ghép cặp theo mẫu; (điểm, cận dưới, cận trên)."""
    d = (a[idx] - b[idx]).mean(1)
    lo, hi = np.percentile(d[1:], C.CI)
    return float(d[0]), float(lo), float(hi)


def cell_gate(root, exp, method, ex=None):
    """ORACLE không được kém RAND (KL(R||U) ở δ chính). -> (ok, thông điệp). Chỉ gắn cờ, không dừng."""
    ex = ex or ExpData(root, exp)
    orc = family_stats(root, exp, method, "ORACLE", ex, C.V3_PRIMARY_DELTA)
    rands = [family_stats(root, exp, method, f"RAND_{s}", ex, C.V3_PRIMARY_DELTA) for s in ("s_rs", "s_hybrid")]
    if "kl" not in orc or any("kl" not in r for r in rands):
        return False, (f"[{exp}/{method}] ORACLE hoặc RAND chưa đạt độ giảm TA {C.V3_PRIMARY_DELTA} điểm: "
                       "không so được ở cùng utility.")
    r = float(np.mean([x["kl"] for x in rands]))
    ok = orc["kl"] <= r
    return ok, (f"[{exp}/{method}] KL(R||U) ở δ={C.V3_PRIMARY_DELTA}: ORACLE {orc['kl']:.4f}, RAND (trung bình hai họ) "
                f"{r:.4f} -> {'ORACLE không kém RAND' if ok else 'ORACLE KÉM RAND (cờ)'}")


# ============================================================================
# Tiêu chí P1-P3 và chi phí
# ============================================================================
def cell_criteria(stats, ex, idx, p2_margin):
    out = dict(kl0=float(ex.kl0.mean()), floor=float(ex.floor.mean()), per_S={}, notes=[])
    gap = out["kl0"] - out["floor"]
    out["gap"] = gap
    if gap <= 0:
        out["notes"].append("KL(R||O) không lớn hơn sàn nhiễu: P2 so với ALL không có biên (dùng biên 0)")
    gap = max(gap, 0.0)
    miss = [f for f in ("ALL", "ORACLE", "conf_O") if "kl_ps" not in stats.get(f, {})]
    for S in ("s_rs", "s_hybrid"):
        r = dict(S=S)
        miss_S = miss + [f for f in (S, f"RAND_{S}") if "kl_ps" not in stats.get(f, {})]
        if miss_S:
            r.update(evaluable=False, passed=False, why=f"chưa đạt δ hoặc thiếu run: {sorted(set(miss_S))}")
            out["per_S"][S] = r
            continue
        s, rd, co, al, orc = (stats[k]["kl_ps"] for k in (S, f"RAND_{S}", "conf_O", "ALL", "ORACLE"))
        r["d_rand"], r["d_conf"] = boot_diff(s, rd, idx), boot_diff(s, co, idx)
        r["d_all"], r["d_oracle_rand"] = boot_diff(s, al, idx), boot_diff(orc, rd, idx)
        s_gap, al_gap = stats[S].get("avg_gap", float("inf")), stats["ALL"].get("avg_gap", float("inf"))
        rd_gap = stats[f"RAND_{S}"].get("avg_gap", float("inf"))
        # P1 (chính): hơn ALL (KL và Avg Gap thấp hơn ALL, CI hiệu số KL không chứa 0)
        r["p1"] = bool(r["d_all"][2] < 0 and s_gap < al_gap)
        # P2: hơn RAND cùng cỡ (KL và Avg Gap thấp hơn RAND cùng cỡ, CI hiệu số KL không chứa 0)
        r["p2"] = bool(r["d_rand"][2] < 0 and s_gap < rd_gap)
        c = stats[S]
        r["cost1"] = c.get("cost1_med", float("nan"))
        r["cost3"] = c.get("cost3_med", float("nan"))
        r["cost_ok"] = bool(r["cost1"] <= C.V3_COST_MAX) if not np.isnan(r["cost1"]) else False
        # P3 (chi phí): T_total / T_retrain <= 0.30
        r["p3"] = bool(r["cost_ok"])
        # P4 (báo cáo): so với conf_O
        r["p4_better_than_conf"] = bool(r["d_conf"][2] < 0)
        den = rd.mean() - orc.mean()
        r["improve"] = float((rd.mean() - s.mean()) / den) if den > 0 else float("nan")
        r["evaluable"] = True
        r["passed"] = r["p1"] and r["p2"] and r["p3"]
        r["better_than_all"] = r["p1"]
        r["oracle_better_than_rand"] = bool(r["d_oracle_rand"][2] < 0)
        r["beneficial"] = r["passed"]
        ca = stats["ALL"]
        if "tunl_med" in c and "tunl_med" in ca:                   # T_select + T_unlearn(U) < T_unlearn(ALL)?
            r["cheaper_than_all"] = bool(c["tsel1_med"] + c["tunl_med"] < ca["tunl_med"])
        out["per_S"][S] = r
    ev = [r for r in out["per_S"].values() if r["evaluable"]]
    out["evaluable"] = bool(ev)
    out["cell_pass"] = any(r["passed"] for r in ev)
    out["cell_beneficial"] = any(r["beneficial"] for r in ev)
    out["oracle_not_better"] = bool(ev) and not any(r["oracle_better_than_rand"] for r in ev)
    out["not_better_than_all"] = bool(ev) and not any(r["better_than_all"] for r in ev)
    return out


# ============================================================================
# Hình và bảng
# ============================================================================
def _curve(runs, ex):
    X, Y = [], []
    for _, r in runs:
        X.append((r["test_acc"][0] - r["test_acc"]) * 100)
        Y.append(np.array([kl_full(ex.R, r["logits_F"][c].astype(np.float64))[ex.test].mean()
                           for c in range(len(r["steps"]))]))
    n = max(len(x) for x in X)

    def pad(a):
        return np.pad(a, (0, n - len(a)), constant_values=np.nan)
    return np.nanmean([pad(x) for x in X], 0), np.nanmean([pad(y) for y in Y], 0)


def make_figures(root, exps, fig_dir, extras=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    fams = ["ALL", "ORACLE", "conf_O", "s_rs", "s_hybrid", "RAND_s_rs", "RAND_s_hybrid"]
    for method in METHODS:
        fig, axes = plt.subplots(1, len(exps), figsize=(6.2 * len(exps), 4.6), squeeze=False)
        for ax, exp in zip(axes[0], exps):
            ex = exps[exp]
            for fam in fams:
                runs = [(s, load_run(root, exp, method, s)) for s in sum(strategy_ids(extras), [])
                        if family_of(s) == fam and run_done(root, exp, method, s)]
                if not runs:
                    continue
                x, y = _curve(runs, ex)
                ax.plot(x, y, marker=".", label=fam, ls="--" if fam.startswith("RAND") else "-")
            ax.axhline(ex.floor.mean(), color="k", ls=":", lw=1, label="sàn nhiễu (R2)")
            ax.axhline(ex.kl0.mean(), color="gray", ls=":", lw=1, label="U = O")
            for dl in C.V3_DELTAS:
                ax.axvline(dl, color="lightgray", lw=0.6)
            ax.set_xlabel("độ giảm TA (điểm phần trăm)")
            ax.set_ylabel("KL(R || U) trung bình, F_test")
            ax.set_title(f"{method}, dataset {exp}")
            ax.set_xlim(left=-0.2)
            ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"pareto_{method}.png"), dpi=120)
        plt.close(fig)


def _f(x, nd=4):
    return "NaN" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _ci(t):
    return f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"


def _cost(r, k):
    if k + "_med" in r:
        return f"{_f(r[k + '_med'], 3)} [{_f(r[k + '_min'], 3)}, {_f(r[k + '_max'], 3)}]"
    return "không hợp lệ" if r.get("cost_invalid") else ""


TABLE_COLS = ["ua", "ra", "ta", "mia", "avg_gap", "kl", "leak", "over", "js", "act_dist"]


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
            return (f"P1 {'ok' if r['p1'] else 'no'}, P2 {'ok' if r['p2'] else 'no'}, P3 {'ok' if r['p3'] else 'no'}; "
                    f"chi phí {_f(r['cost1'], 2)}")
        notes = list(cr["notes"])
        if cr.get("evaluable") and cr["oracle_not_better"]:
            notes.append("(c) ORACLE không hơn RAND")
        if cr.get("evaluable") and cr["not_better_than_all"]:
            notes.append("(b) chọn lọc không hơn ALL")
        L.append(f"| {exp}/{method} | {lab('s_rs')} | {lab('s_hybrid')} | "
                 f"{'ĐẠT' if cr.get('cell_pass') else ('KHÔNG ĐẠT' if cr.get('evaluable') else 'chưa đủ')} | "
                 f"{'có' if cr.get('cell_beneficial') else ('không' if cr.get('evaluable') else 'chưa đủ')} | {'; '.join(notes)} |")
        n_eval += int(bool(cr.get("evaluable")))
        n_pass += int(bool(cr.get("cell_pass")))
    return L, n_pass, n_eval, n_inv


def write_report_md(path, exps, results, rows, extras=False, title="Report v3: bảng đầy đủ"):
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
            if i and "theta" in i:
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
            L.append(f"- {S}: diff vs RAND {_ci(r['d_rand'])}; vs conf_O {_ci(r['d_conf'])}; vs ALL {_ci(r['d_all'])}; "
                     f"ORACLE - RAND {_ci(r['d_oracle_rand'])}; cải thiện (P3) {_f(r['improve'], 3)}; "
                     f"chi phí 1 seed {_f(r['cost1'], 3)}, 3 seed {_f(r['cost3'], 3)}; "
                     f"T_select + T_unlearn(U) < T_unlearn(ALL): {r.get('cheaper_than_all', 'n/a')}")
        L.append("")
        for dl in C.V3_DELTAS:
            L += [f"### δ = {dl} điểm{' (chính)' if dl == C.V3_PRIMARY_DELTA else ' (phụ)'}\n",
                  "| chiến lược | seed đạt | " + " | ".join(head) + " | KL [seed min, max] | UA need | UA noneed | UA selected | "
                  "UA unselected | giảm retain | AUROC unsel (U / R) | T_select/T_retrain (1 seed) | T_unlearn/T_retrain | "
                  "T_total/T_retrain 1 seed [min, max] | T_total/T_retrain 3 seed |",
                  "|---|---|" + "---|" * (len(TABLE_COLS) + 12)]
            for r in [x for x in rows if x["exp"] == exp and x["method"] == method and x["delta"] == dl]:
                if r["n_reached"] == 0:
                    L.append(f"| {r['family']} | 0/{r['n_runs']} | not_reached |" + " |" * (len(TABLE_COLS) + 12))
                    continue
                L.append(f"| {r['family']} | {r['n_reached']}/{r['n_total']} | " + " | ".join(_f(r.get(c), 4) for c in TABLE_COLS) +
                         f" | [{_f(r['kl_min'])}, {_f(r['kl_max'])}] | {_f(r.get('ua_need'))} | {_f(r.get('ua_noneed'))} | "
                         f"{_f(r.get('ua_selected'))} | {_f(r.get('ua_unselected'))} | {_f(r.get('retain_drop'), 2)} | "
                         f"{_f(r.get('auroc_unsel'), 3)} / {_f(r.get('auroc_unsel_R'), 3)} | {_f(r.get('tsel1_med'), 3)} | "
                         f"{_f(r.get('tunl_med'), 3)} | {_cost(r, 'cost1')} | {_f(r.get('cost3_med'), 3)} |")
            L.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def optuna_section(out):
    """Mục Optuna của summary.md: kết quả từng phương pháp, độ lệch seed, thời gian (không tính vào T_total)."""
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
        L.append(f"- {m}: **{r['status'].upper()}**; {r['n_trials']} trial hoàn thành hoặc prune (tối đa {C.V3_OPTUNA[m]['n']}), "
                 f"tỉ lệ NaN {r['nan_frac']:.2f}; Avg Gap của O = {r.get('avg_gap_O', float('nan')):.4f}, bộ chọn giảm {r.get('gain_ratio', 0.0) * 100:.1f}%"
                 f"{sd}; thời gian Optuna {r['spent_optuna'] / 60:.1f} phút + chạy lại top-5 x 3 seed {r.get('rerun_seconds', 0.0) / 60:.1f} phút "
                 f"(chi phí của thí nghiệm, không tính vào T_total/T_retrain)"
                 + (f"; sát biên {r['boundary']['hits']}, đã mở biên một lần" if r.get("boundary", {}).get("done") else "")
                 + (f"; LÝ DO THẤT BẠI: {'; '.join(r['failure_reasons'])}" if r.get("failure_reasons") else ""))
        if "hp" in r:
            L.append(f"  - siêu tham số: `{json.dumps(r['hp'])}`")
    return L


def write_summary(out, per_fs, p2_margin, flags, extras=False):
    """summary.md toàn cục: cờ, Optuna, kết luận theo ô và theo forget set, tổng hợp qua forget set."""
    S_ = ["# Summary v3: unlearn chọn lọc\n",
          "Chỉ số liệu đã chạy. Đánh giá chính trên toàn bộ F_test (250 mẫu); θ hiệu chuẩn trên F_cal. "
          "So sánh ở cùng utility: checkpoint đầu tiên mà TA giảm >= δ điểm.\n",
          f"- Biên P2 = {p2_margin:.2f}; δ chính = {C.V3_PRIMARY_DELTA} điểm; P3 >= {C.V3_P3_MIN}; yêu cầu >= {C.V3_CELLS_REQUIRED}/6 ô "
          f"mỗi forget set; trần chi phí T_total/T_retrain <= {C.V3_COST_MAX}.",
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
        S_ += [f"## Forget set {fs}: kết luận theo ô (δ chính)\n"] + lines + \
              [f"\nSố ô đạt P1-P3: {n_pass}/6 (đánh giá được: {n_eval}/6, INVALID: {n_inv}). {verdict}\n"]
        agg[fs] = (n_pass, n_eval, n_inv)
        for (exp, method), cr in d["results"].items():
            for r in [x for x in d["rows"] if x["exp"] == exp and x["method"] == method and x["delta"] == C.V3_PRIMARY_DELTA
                      and x["n_reached"] > 0]:
                agg.setdefault(("kl", exp, method, r["family"]), []).append(r["kl"])
    if len(per_fs) > 1:
        S_ += ["## Tổng hợp qua forget set\n", "| forget set | ô đạt P1-P3 | đánh giá được | INVALID |", "|---|---|---|---|"]
        S_ += [f"| {fs} | {agg[fs][0]}/6 | {agg[fs][1]}/6 | {agg[fs][2]} |" for fs in per_fs]
        S_ += ["", "KL(R||U) ở δ chính, trung bình ± độ lệch chuẩn qua forget set (số forget set có dữ liệu trong ngoặc):\n",
               "| ô | họ chiến lược | KL(R||U) |", "|---|---|---|"]
        for k, v in agg.items():
            if isinstance(k, tuple):
                S_.append(f"| {k[1]}/{k[2]} | {k[3]} | {np.mean(v):.4f} ± {np.std(v):.4f} ({len(v)}) |")
        S_.append("")
    S_.append("Cell đạt nếu tồn tại S in {s_rs, s_hybrid} sao cho cùng một S thỏa P1, P2, P3. "
              "P1 (chính): KL(R||U) và Avg Gap thấp hơn ALL, CI hiệu số KL (ghép cặp) không chứa 0. "
              "P2: KL(R||U) và Avg Gap thấp hơn RAND cùng cỡ, CI hiệu số KL không chứa 0. "
              "P3 (chi phí): T_total / T_retrain <= 0.30 (xét theo T_select một seed R_s, cách dùng thực tế; cột ba seed nằm trong `report_fs*.md`). "
              "P4 (báo cáo): so với conf_O. Phụ: (KL_RAND - KL_S) / (KL_RAND - KL_ORACLE) >= 0.5. "
              "Bốn kết cục: (a) đạt; (b) chọn lọc không hơn ALL ở cùng utility; (c) ORACLE không hơn RAND; (d) hơn ALL nhưng không hơn conf_O (P4). "
              "Tiêu chí không đổi sau khi thấy số.\n")
    S_.append("**Hai cách đọc chi phí (không chọn cách đẹp hơn):** θ được hiệu chuẩn bằng R và R2 (cần retrain đầy đủ); chi phí đó KHÔNG nằm trong "
              "T_total vì là chi phí của thí nghiệm. Vì vậy T_total/T_retrain là chi phí của một quy trình cần một quy tắc chọn θ không cần R "
              "(ví dụ hạng cố định, chưa kiểm chứng). ORACLE cần R và s_main nên không có chi phí hợp lệ, chỉ làm mốc chất lượng. "
              "Thời gian Optuna là chi phí của thí nghiệm và nằm riêng trong `timing.csv` (step = optuna).\n")
    S_ += ["## Giới hạn (mục 9)\n",
           "- Không phải xóa theo yêu cầu quyền riêng tư: mẫu không được chọn vẫn nằm trong dữ liệu đã train; \"không cần quên\" chỉ nghĩa là đầu ra "
           "của O gần R trên mẫu đó. MIA và AUROC membership là bước an toàn tối thiểu, không phải chứng nhận.",
           "- \"Cần quên\" định nghĩa bằng KL với ngưỡng 0.5 từ R và R2; θ hiệu chuẩn bằng chúng, ngoài thực tế không có.",
           "- Siêu tham số tìm trên A, chiến lược ALL, một seed, theo Avg Gap tới R (có dùng R, như các benchmark), dùng lại cho B; có thể thiên về cấu hình hợp với ALL và không tối ưu cho B. Quy trình triển khai không có R nên không áp dụng cách tuning này.",
           "- Nhiều forget set không phải nhiều model O độc lập hoàn toàn: cùng recipe, khác tập F và seed; một model O mỗi (forget set, dataset); "
           "siêu tham số chọn trên ALL nên có thể bất lợi cho chiến lược khác.",
           "- s_rs và s_hybrid được phát hiện sau khi xem kết quả v2; v3 là lần kiểm chứng đầu tiên trên unlearn thật.",
           "- Mốc so sánh là checkpoint đầu tiên đạt δ (lịch checkpoint dày nên sai lệch nhỏ), không ngoại suy.",
           "- TA tính trên test trừ 500 mẫu MIA-test (không giao nhau)."]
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
                for sid in sum(strategy_ids(extras), []):
                    r = load_run(root, exp, method, sid)
                    if r is None:
                        continue
                    for st, sec in zip(r["steps"], r["train_seconds_cum"]):
                        rows.append(dict(forget_set=fs, dataset=exp, method=method, strategy=sid, seed=seed_of(sid), step=int(st),
                                         seconds=float(sec), gpu_name=r["log"].get("gpu", ""), commit=r["log"]["commit"]))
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


def fs_root(out, fs):
    return os.path.join(out, f"fs{fs}")


def run_evaluation_v3(out, datasets=("A", "B"), forget_sets=(0,), p2_margin=None, flags=None, extras=False, n_boot=None):
    hp_path = os.path.join(out, "hparams.json")
    if p2_margin is None:
        p2_margin = json.load(open(hp_path)).get("p2_margin", C.V3_P2_MARGIN) if os.path.exists(hp_path) else C.V3_P2_MARGIN
    per_fs, crit_all, flags = {}, [], list(flags or [])
    for fs in forget_sets:
        root = fs_root(out, fs)
        exps, results, rows = {}, {}, []
        for exp in datasets:
            if os.path.exists(os.path.join(root, exp, "reference.npz")) and os.path.exists(os.path.join(root, exp, "selection.npz")):
                exps[exp] = ExpData(root, exp)
        for exp, ex in exps.items():
            idx = boot_idx(ex.nT, n_boot or C.N_BOOT)
            sids = sum(strategy_ids(extras), [])
            fams = []
            for s in sids:
                if family_of(s) not in fams:
                    fams.append(family_of(s))
            for method in METHODS:
                if not any(run_done(root, exp, method, s) for s in sids):
                    continue
                stats = {}
                for dl in C.V3_DELTAS:
                    for fam in fams:
                        st = family_stats(root, exp, method, fam, ex, dl, extras)
                        rows.append(dict(forget_set=fs, exp=exp, method=method, **{k: v for k, v in st.items() if k != "kl_ps"}))
                        if dl == C.V3_PRIMARY_DELTA:
                            stats[fam] = st
                cr = cell_criteria(stats, ex, idx, p2_margin)
                cr["invalid"] = invalid_runs(root, exp, method, extras)
                if cr["invalid"][0] > 0:                                   # INVALID: không tính ô đạt
                    cr["cell_pass"] = cr["cell_beneficial"] = False
                    flags.append(f"[fs{fs}/{exp}/{method}] INVALID ({cr['invalid'][0]}/{cr['invalid'][1]} run NaN)")
                results[(exp, method)] = cr
        for (exp, method), cr in results.items():
            for S, r in cr["per_S"].items():
                crit_all.append(dict(forget_set=fs, exp=exp, method=method, S=S, evaluable=r["evaluable"], p1=r.get("p1"),
                                     p2=r.get("p2"), p3=r.get("p3"), passed=r["passed"] and cr["invalid"][0] == 0,
                                     improve=r.get("improve"), cost1=r.get("cost1"), cost3=r.get("cost3"),
                                     cost_ok=r.get("cost_ok"), beneficial=r.get("beneficial"),
                                     invalid=cr["invalid"][0] > 0,
                                     diff_rand=r["d_rand"][0] if "d_rand" in r else None,
                                     diff_rand_hi=r["d_rand"][2] if "d_rand" in r else None,
                                     diff_conf=r["d_conf"][0] if "d_conf" in r else None,
                                     diff_conf_hi=r["d_conf"][2] if "d_conf" in r else None,
                                     diff_all=r["d_all"][0] if "d_all" in r else None))
        first = next(iter(results), None)
        if first:
            ok, msg = cell_gate(root, first[0], first[1], exps[first[0]])
            if not ok:
                flags.append(f"[fs{fs}] " + msg)
        per_fs[fs] = dict(root=root, exps=exps, results=results, rows=rows)
        pd.DataFrame(rows).to_csv(os.path.join(out, f"report_table_fs{fs}.csv"), index=False)
        make_figures(root, exps, os.path.join(out, f"figures_fs{fs}"), extras)
        write_report_md(os.path.join(out, f"report_fs{fs}.md"), exps, results, rows, extras,
                        title=f"Report v3 (forget set {fs}): bảng đầy đủ")
    pd.DataFrame(crit_all).to_csv(os.path.join(out, "criteria_v3.csv"), index=False)
    write_timing_csv(out, per_fs, extras)
    invalid_any = write_summary(out, per_fs, p2_margin, flags, extras)
    print(f"đã ghi summary.md, report_fs*.md, report_table_fs*.csv, criteria_v3.csv, timing.csv, figures_fs*/ "
          f"({sum(len(d['results']) for d in per_fs.values())} ô có dữ liệu)")
    return dict(per_fs=per_fs, invalid=invalid_any)
