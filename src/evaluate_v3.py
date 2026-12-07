"""v3: đánh giá chọn lọc ở cùng utility, tiêu chí P1-P3, hình, summary (mục 4-6). Chỉ cần CPU."""
import json
import os

import numpy as np
import pandas as pd

from . import config as C
from .metrics_v3 import leak_overforget, membership_auc
from .scores import kl_full
from .select_v3 import family_of, load_selection, strategy_ids

CELLS = [(e, m) for e in ("A", "B") for m in C.V3_METHODS]


def cell_dir(root, exp, method):
    return os.path.join(root, exp, method)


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


class ExpData:
    """Dữ liệu tham chiếu của một thí nghiệm: R, R2, O, nhãn, nhóm need, mặt nạ test, bộ chọn."""

    def __init__(self, root, exp):
        d = os.path.join(root, exp)
        z = np.load(os.path.join(d, "reference.npz"))
        self.O, self.R, self.R2 = (z["logits_F"][i].astype(np.float64) for i in range(3))
        self.ref_test_loss = z["test_loss"]                       # (3, n_te): O, R, R2
        self.ref_test_acc, self.ref_retain_acc = z["test_acc"], z["retain_acc"]
        sc = pd.read_csv(os.path.join(d, "scores.csv"))
        self.y = sc["y_train"].to_numpy()
        self.need = sc["s_main"].to_numpy() >= C.V3_NEED_TAU
        self.test = (sc["split"] == "test").to_numpy()
        self.masks = load_selection(d)
        with open(os.path.join(d, "selection.json")) as fh:
            self.sel_info = json.load(fh)
        n = len(self.y)
        self.nT = int(self.test.sum())
        self.kl0 = kl_full(self.R, self.O)[self.test]             # điểm xuất phát (U = O)
        self.floor = kl_full(self.R, self.R2)[self.test]          # sàn nhiễu (R2 coi như U)
        self.leak0, self.over0 = leak_overforget(self.R[self.test], self.O[self.test], self.y[self.test],
                                                 self.need[self.test])
        self.leakf, self.overf = leak_overforget(self.R[self.test], self.R2[self.test], self.y[self.test],
                                                 self.need[self.test])
        assert len(self.R) == n

    def ref_mia(self, which, mask):
        """Membership AUROC của model tham chiếu (1 = R, 0 = O) cho mẫu F_test không được chọn."""
        z = self.R if which == 1 else self.O
        lg = z - z.max(1, keepdims=True)
        fl = -(lg - np.log(np.exp(lg).sum(1, keepdims=True)))[np.arange(len(self.y)), self.y]
        return membership_auc(fl[~mask & self.test], self.ref_test_loss[which])


def at_delta(run, ex, delta):
    """Checkpoint đầu tiên mà test acc giảm >= delta điểm phần trăm; None nếu chưa đạt."""
    drop = (run["test_acc"][0] - run["test_acc"]) * 100
    idx = np.where(drop >= delta - 1e-9)[0]
    idx = idx[idx > 0]
    if len(idx) == 0:
        return None
    c = int(idx[0])
    U = run["logits_F"][c].astype(np.float64)
    t = ex.test
    kl = kl_full(ex.R, U)[t]
    leak, over = leak_overforget(ex.R[t], U[t], ex.y[t], ex.need[t])
    nt = ex.need[t]
    return dict(step=int(run["steps"][c]), kl_ps=kl, test_drop=float(drop[c]),
                retain_drop=float((run["retain_acc"][0] - run["retain_acc"][c]) * 100),
                leak=leak, over=over, mia_unsel=float(run["mia_unsel"][c]), mia_sel=float(run["mia_sel"][c]),
                kl_need=float(kl[nt].mean()) if nt.any() else float("nan"),
                kl_noneed=float(kl[~nt].mean()) if (~nt).any() else float("nan"))


def family_runs(root, exp, method, fam, ex, extras=False):
    p1, p2, ex_ = strategy_ids(extras)
    return [(s, load_run(root, exp, method, s)) for s in p1 + p2 + ex_ if family_of(s) == fam
            and run_done(root, exp, method, s)]


def family_stats(root, exp, method, fam, ex, delta, extras=False):
    """Gộp các seed của một chiến lược ở checkpoint δ. kl_ps = trung bình theo seed (mỗi mẫu F_test)."""
    runs = family_runs(root, exp, method, fam, ex, extras)
    total = len([s for s in sum(strategy_ids(extras), []) if family_of(s) == fam])
    res = [(s, at_delta(r, ex, delta)) for s, r in runs]
    ok = [(s, a) for s, a in res if a is not None]
    out = dict(family=fam, n_total=total, n_runs=len(runs), n_reached=len(ok), delta=delta)
    if not ok:
        return out
    out["kl_ps"] = np.mean([a["kl_ps"] for _, a in ok], axis=0)
    out["kl_mean"] = float(out["kl_ps"].mean())
    seed_means = [float(a["kl_ps"].mean()) for _, a in ok]
    out["kl_min"], out["kl_max"] = min(seed_means), max(seed_means)
    for k in ("leak", "over", "test_drop", "retain_drop", "mia_unsel", "mia_sel", "kl_need", "kl_noneed"):
        out[k] = float(np.nanmean([a[k] for _, a in ok])) if not all(np.isnan(a[k]) for _, a in ok) else float("nan")
    out["mia_unsel_R"] = float(np.nanmean([ex.ref_mia(1, ex.masks[s]) for s, _ in ok]))
    out["n_sel_test"] = float(np.mean([(ex.masks[s] & ex.test).sum() for s, _ in ok]))
    return out


def boot_idx(n, B, seed=C.BOOT_SEED):
    rng = np.random.default_rng(seed)
    return np.vstack([np.arange(n), rng.integers(0, n, size=(B, n))])


def boot_diff(a, b, idx):
    """Hiệu số trung bình (a - b) ghép cặp theo mẫu; (điểm, cận dưới, cận trên)."""
    d = (a[idx] - b[idx]).mean(1)
    lo, hi = np.percentile(d[1:], C.CI)
    return float(d[0]), float(lo), float(hi)


def cell_gate(root, exp, method):
    """Sau pha 1: ORACLE không được kém RAND (KL(R||U) ở δ chính). -> (ok, thông điệp)."""
    ex = ExpData(root, exp)
    orc = family_stats(root, exp, method, "ORACLE", ex, C.V3_PRIMARY_DELTA)
    rands = [family_stats(root, exp, method, f"RAND_{s}", ex, C.V3_PRIMARY_DELTA) for s in ("s_rs", "s_hybrid")]
    if "kl_mean" not in orc or any("kl_mean" not in r for r in rands):
        return False, (f"[{exp}/{method}] ORACLE hoặc RAND chưa đạt độ giảm test acc {C.V3_PRIMARY_DELTA} điểm: "
                       "không so được ở cùng utility (xem lại siêu tham số hoặc số bước).")
    r = float(np.mean([x["kl_mean"] for x in rands]))
    ok = orc["kl_mean"] <= r
    return ok, (f"[{exp}/{method}] KL(R||U) ở δ={C.V3_PRIMARY_DELTA}: ORACLE {orc['kl_mean']:.4f}, "
                f"RAND (trung bình hai họ) {r:.4f} -> {'ORACLE không kém RAND' if ok else 'ORACLE KÉM RAND'}")


# ============================================================================
# Tiêu chí P1-P3
# ============================================================================
def cell_criteria(stats, ex, idx, p2_margin):
    """stats: {family: family_stats}. Trả dict kết quả của một ô (δ chính)."""
    out = dict(kl0=float(ex.kl0.mean()), floor=float(ex.floor.mean()), per_S={}, notes=[])
    gap = out["kl0"] - out["floor"]
    out["gap"] = gap
    if gap <= 0:
        out["notes"].append("KL(R||O) không lớn hơn sàn nhiễu: P2 so với ALL không có biên (dùng biên 0)")
    gap = max(gap, 0.0)
    need = ["ALL", "ORACLE", "conf_O"]
    miss = [f for f in need if "kl_ps" not in stats.get(f, {})]
    for S in ("s_rs", "s_hybrid"):
        r = dict(S=S)
        miss_S = miss + [f for f in (S, f"RAND_{S}") if "kl_ps" not in stats.get(f, {})]
        if miss_S:
            r.update(evaluable=False, passed=False, why=f"chưa đạt δ hoặc thiếu run: {sorted(set(miss_S))}")
            out["per_S"][S] = r
            continue
        s, rd, co, al, orc = (stats[k]["kl_ps"] for k in (S, f"RAND_{S}", "conf_O", "ALL", "ORACLE"))
        r["d_rand"] = boot_diff(s, rd, idx)
        r["d_conf"] = boot_diff(s, co, idx)
        r["d_all"] = boot_diff(s, al, idx)
        r["d_oracle_rand"] = boot_diff(orc, rd, idx)
        r["p1"] = bool(r["d_rand"][2] < 0 and r["d_conf"][2] < 0)
        r["p2"] = bool(s.mean() <= al.mean() + p2_margin * gap)
        den = rd.mean() - orc.mean()
        r["improve"] = float((rd.mean() - s.mean()) / den) if den > 0 else float("nan")
        r["p3"] = bool(den > 0 and r["improve"] >= C.V3_P3_MIN)
        r["evaluable"] = True
        r["passed"] = r["p1"] and r["p2"] and r["p3"]
        r["better_than_all"] = bool(r["d_all"][2] < 0)
        r["oracle_better_than_rand"] = bool(r["d_oracle_rand"][2] < 0)
        out["per_S"][S] = r
    ev = [r for r in out["per_S"].values() if r["evaluable"]]
    out["evaluable"] = bool(ev)
    out["cell_pass"] = any(r["passed"] for r in ev)
    out["oracle_not_better"] = bool(ev) and not any(r["oracle_better_than_rand"] for r in ev)
    out["not_better_than_all"] = bool(ev) and not any(r["better_than_all"] for r in ev)
    return out


# ============================================================================
# Hình
# ============================================================================
def _curve(runs, ex):
    X, Y = [], []
    for _, r in runs:
        drop = (r["test_acc"][0] - r["test_acc"]) * 100
        kl = np.array([kl_full(ex.R, r["logits_F"][c].astype(np.float64))[ex.test].mean()
                       for c in range(len(r["steps"]))])
        X.append(drop)
        Y.append(kl)
    n = max(len(x) for x in X)
    pad = lambda a: np.pad(a, (0, n - len(a)), constant_values=np.nan)             # noqa: E731
    return np.nanmean([pad(x) for x in X], 0), np.nanmean([pad(y) for y in Y], 0)


def make_figures(root, exps, fig_dir, extras=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    fams = ["ALL", "ORACLE", "conf_O", "s_rs", "s_hybrid", "RAND_s_rs", "RAND_s_hybrid"]
    for method in C.V3_METHODS:
        fig, axes = plt.subplots(1, len(exps), figsize=(6.2 * len(exps), 4.6), squeeze=False)
        for ax, exp in zip(axes[0], exps):
            ex = exps[exp]
            for fam in fams:
                runs = family_runs(root, exp, method, fam, ex, extras)
                if not runs:
                    continue
                x, y = _curve(runs, ex)
                ax.plot(x, y, marker=".", label=fam, ls="--" if fam.startswith("RAND") else "-")
            ax.axhline(ex.floor.mean(), color="k", ls=":", lw=1, label="sàn nhiễu (R2)")
            ax.axhline(ex.kl0.mean(), color="gray", ls=":", lw=1, label="U = O")
            for dl in C.V3_DELTAS:
                ax.axvline(dl, color="lightgray", lw=0.6)
            ax.set_xlabel("độ giảm test acc (điểm phần trăm)")
            ax.set_ylabel("KL(R || U) trung bình, F_test")
            ax.set_title(f"{method}, thí nghiệm {exp}")
            ax.set_xlim(left=-0.2)
            ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"pareto_{method}.png"), dpi=120)
        plt.close(fig)


# ============================================================================
# Summary
# ============================================================================
def _f(x, nd=4):
    return "NaN" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _ci(t):
    return f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"


def write_summary(root, exps, results, rows, p2_margin, smoke, extras=False):
    L = ["# Summary v3: unlearn chọn lọc\n",
         "Chỉ số liệu đã chạy. Đánh giá chính trên F_test (250 mẫu); θ hiệu chuẩn trên F_cal. "
         "So sánh ở cùng utility: checkpoint đầu tiên mà test acc giảm >= δ điểm.\n"]
    if smoke:
        L.append("> **SMOKE / DEV**: vài bước, mô hình và dữ liệu smoke, KHÔNG dùng làm kết quả.\n")
    L.append(f"- Biên P2 = {p2_margin:.2f} (chốt lúc `--freeze`); δ chính = {C.V3_PRIMARY_DELTA} điểm; "
             f"P3 >= {C.V3_P3_MIN}; yêu cầu >= {C.V3_CELLS_REQUIRED}/6 ô.")
    L.append("- Mẫu F không thuộc tập unlearn không tham gia (không là forget, không là retain).\n")

    # ---- kết luận tổng thể
    L.append("## Kết luận theo ô (δ chính)\n")
    L.append("| ô | s_rs | s_hybrid | ô đạt (P1-P3) | ghi chú |\n|---|---|---|---|---|")
    n_pass = n_eval = 0
    for (exp, method), cr in results.items():
        def lab(S):
            r = cr["per_S"][S]
            if not r["evaluable"]:
                return "chưa đánh giá được"
            return f"P1 {'ok' if r['p1'] else 'no'}, P2 {'ok' if r['p2'] else 'no'}, P3 {'ok' if r['p3'] else 'no'}"
        notes = []
        if cr.get("evaluable") and cr["oracle_not_better"]:
            notes.append("(c) ORACLE không hơn RAND")
        if cr.get("evaluable") and cr["not_better_than_all"]:
            notes.append("(b) chọn lọc không hơn ALL")
        L.append(f"| {exp}/{method} | {lab('s_rs')} | {lab('s_hybrid')} | "
                 f"{'ĐẠT' if cr.get('cell_pass') else ('KHÔNG ĐẠT' if cr.get('evaluable') else 'chưa đủ')} | "
                 f"{'; '.join(notes)} |")
        n_eval += int(bool(cr.get("evaluable")))
        n_pass += int(bool(cr.get("cell_pass")))
    done_all = len(results) == 6 and n_eval == 6
    L.append(f"\nSố ô đạt: {n_pass}/6 (đánh giá được: {n_eval}/6). " +
             ("**Đạt tổng thể (a)**." if done_all and n_pass >= C.V3_CELLS_REQUIRED else
              "**Không đạt tổng thể.**" if done_all else "Chưa đủ 6 ô để kết luận tổng thể; không loại ô nào."))
    L.append("\nCell đạt nếu tồn tại S in {s_rs, s_hybrid} sao cho P1, P2, P3 cùng đúng (cùng một S). "
             "P1: KL(R||U) thấp hơn RAND cùng cỡ và conf_O, CI hiệu số (ghép cặp) không chứa 0. "
             "P2: KL_S <= KL_ALL + biên x (KL(R||O) - sàn nhiễu). "
             "P3: (KL_RAND - KL_S) / (KL_RAND - KL_ORACLE) >= 0.5. "
             "Ba kết cục: (a) đạt; (b) chọn lọc không hơn ALL ở cùng utility; (c) ORACLE không hơn RAND.\n")

    for (exp, method), cr in results.items():
        L.append(f"## {exp} / {method}\n")
        L.append(f"KL(R||O) (U = O) = {_f(cr['kl0'])}; sàn nhiễu KL(R||R2) = {_f(cr['floor'])}; "
                 f"khoảng cách = {_f(cr['gap'])}.\n")
        ex = exps[exp]
        L.append("| S | θ | BA cal | BA test | |U| (cả F) | |U| trong F_test | TPR test | TNR test |\n|---|---|---|---|---|---|---|---|")
        for sid in strategy_ids(extras)[0] + strategy_ids(extras)[1]:
            i = ex.sel_info.get(sid)
            if i and "theta" in i:
                L.append(f"| {sid} | {_f(i['theta'], 5)} | {_f(i['ba_cal'], 3)} | {_f(i['ba_test'], 3)} | "
                         f"{i['n_selected']} | {i['n_selected_test']} | {_f(i['tpr_test'], 3)} | {_f(i['tnr_test'], 3)} |")
        L.append("")
        for S, r in cr["per_S"].items():
            if not r["evaluable"]:
                L.append(f"- {S}: {r['why']}")
                continue
            L.append(f"- {S}: diff vs RAND {_ci(r['d_rand'])}; vs conf_O {_ci(r['d_conf'])}; vs ALL {_ci(r['d_all'])}; "
                     f"ORACLE - RAND {_ci(r['d_oracle_rand'])}; cải thiện (P3) {_f(r['improve'], 3)}")
        L.append("")
        for dl in C.V3_DELTAS:
            L.append(f"### δ = {dl} điểm{' (chính)' if dl == C.V3_PRIMARY_DELTA else ' (phụ)'}\n")
            L.append("| chiến lược | seed đạt | KL(R||U) [khoảng seed] | KL need | KL noneed | Leak_KL | OverForget_KL | "
                     "giảm test | giảm retain | MIA unsel (U) | MIA unsel (R) |\n|---|---|---|---|---|---|---|---|---|---|---|")
            for r in [x for x in rows if x["exp"] == exp and x["method"] == method and x["delta"] == dl]:
                if r["n_reached"] == 0:
                    L.append(f"| {r['family']} | 0/{r['n_runs']} | không đạt | | | | | | | | |")
                    continue
                L.append(f"| {r['family']} | {r['n_reached']}/{r['n_total']} | {_f(r['kl_mean'])} "
                         f"[{_f(r['kl_min'])}, {_f(r['kl_max'])}] | {_f(r['kl_need'])} | {_f(r['kl_noneed'])} | "
                         f"{_f(r['leak'])} | {_f(r['over'])} | {_f(r['test_drop'], 2)} | {_f(r['retain_drop'], 2)} | "
                         f"{_f(r['mia_unsel'], 3)} | {_f(r['mia_unsel_R'], 3)} |")
            L.append(f"| (điểm xuất phát U = O) | | {_f(cr['kl0'])} | | | {_f(ex.leak0)} | {_f(ex.over0)} | 0 | 0 | | |")
            L.append(f"| (sàn nhiễu, R2 là U) | | {_f(cr['floor'])} | | | {_f(ex.leakf)} | {_f(ex.overf)} | | | | |")
            L.append("")
    L.append("## Giới hạn (mục 9)\n")
    L.append("- Không phải xóa theo yêu cầu quyền riêng tư: mẫu không được chọn vẫn nằm trong dữ liệu đã train; "
             "\"không cần quên\" chỉ nghĩa là đầu ra của O gần R trên mẫu đó. AUROC membership là bước an toàn tối thiểu, "
             "không phải chứng nhận.\n"
             "- \"Cần quên\" định nghĩa bằng KL với ngưỡng 0.5 từ R và R2; θ hiệu chuẩn bằng chúng, ngoài thực tế không có. "
             "Chọn theo hạng cố định (top-m) là phụ, chưa kiểm chứng.\n"
             "- Một forget set mỗi dataset, một model O, siêu tham số chọn trên ALL nên có thể bất lợi cho chiến lược khác.\n"
             "- s_rs và s_hybrid được phát hiện sau khi xem kết quả v2; v3 là lần kiểm chứng đầu tiên trên unlearn thật.\n"
             "- Mốc so sánh là checkpoint đầu tiên đạt δ (bước 50), nên có thể vượt δ một chút ở các phương pháp nhanh.\n")
    with open(os.path.join(root, "summary_v3.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def run_evaluation_v3(root, smoke=False, extras=False):
    hp_path = os.path.join(root, "hparams_v3.json")
    p2_margin = C.V3_P2_MARGIN
    if os.path.exists(hp_path):
        p2_margin = json.load(open(hp_path)).get("p2_margin", p2_margin)
    elif not smoke:
        raise SystemExit("Chưa có hparams_v3.json (chưa --freeze): biên P2 chưa được chốt trước khi chạy.")
    exps, results, rows = {}, {}, []
    for exp in ("A", "B"):
        if os.path.exists(os.path.join(root, exp, "reference.npz")):
            exps[exp] = ExpData(root, exp)
    for exp, ex in exps.items():
        idx = boot_idx(ex.nT, C.N_BOOT_SMOKE if smoke else C.N_BOOT)
        for method in C.V3_METHODS:
            if not any(run_done(root, exp, method, s) for s in sum(strategy_ids(extras), [])):
                continue
            fams = []
            for s in sum(strategy_ids(extras), []):
                if family_of(s) not in fams:
                    fams.append(family_of(s))
            stats = {}
            for dl in C.V3_DELTAS:
                for fam in fams:
                    st = family_stats(root, exp, method, fam, ex, dl, extras)
                    rows.append(dict(exp=exp, method=method, **{k: v for k, v in st.items() if k != "kl_ps"}))
                    if dl == C.V3_PRIMARY_DELTA:
                        stats[fam] = st
            results[(exp, method)] = cell_criteria(stats, ex, idx, p2_margin)
    pd.DataFrame(rows).to_csv(os.path.join(root, "results_v3.csv"), index=False)
    crit_rows = []
    for (exp, method), cr in results.items():
        for S, r in cr["per_S"].items():
            crit_rows.append(dict(exp=exp, method=method, S=S, evaluable=r["evaluable"], p1=r.get("p1"),
                                  p2=r.get("p2"), p3=r.get("p3"), passed=r["passed"], improve=r.get("improve"),
                                  diff_rand=r["d_rand"][0] if "d_rand" in r else None,
                                  diff_rand_hi=r["d_rand"][2] if "d_rand" in r else None,
                                  diff_conf=r["d_conf"][0] if "d_conf" in r else None,
                                  diff_conf_hi=r["d_conf"][2] if "d_conf" in r else None,
                                  diff_all=r["d_all"][0] if "d_all" in r else None))
    pd.DataFrame(crit_rows).to_csv(os.path.join(root, "criteria_v3.csv"), index=False)
    make_figures(root, exps, os.path.join(root, "figures"), extras)
    write_summary(root, exps, results, rows, p2_margin, smoke, extras)
    print(f"đã ghi results_v3.csv, criteria_v3.csv, figures/, summary_v3.md ({len(results)} ô có dữ liệu)")
    return results
