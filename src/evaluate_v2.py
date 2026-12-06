"""v2: đánh giá (mục 5-7 của docs/SETUP_v2.md). Chỉ cần CPU. Dùng lại các phần của v1 (evaluate.py)."""
import json
import os

import numpy as np
import pandas as pd

from . import config as C
from .evaluate import (_auprc, _auroc, _f, _fmt, _spearman, _topk, ci_of, n_top, threshold_rows)
from .runs_v2 import exp_specs, rs_run_id, variant_list, variant_name
from .scores import run_dir, run_done
from .scores_v2 import build_scores_v2, save_scores_v2, score_registry_v2

DIFF_METRICS_V2 = ("prec_q20", "p_at_50", "spearman_all", "auroc_q20", "h3_auroc_nonrec_p0.5")


def _stop(msg):
    print("\nDỪNG VÀ BÁO: " + msg, flush=True)
    raise SystemExit(4)


def _pt(rank, name, metric, row_type="metric", vs=""):
    d = rank[(rank.row_type == row_type) & (rank.score_name == name) & (rank.metric == metric) &
             (rank.vs_score == vs)]
    return None if d.empty else d.iloc[0]


# ============================================================================
# Nhóm mẫu (mục 5)
# ============================================================================
def recoverable_defs(df):
    """rec theo R: p_R(y_train) >= ngưỡng (0.5 mặc định, quét 0.1 và 0.3) và bản phân vị
    (20% thấp nhất của p_R là nonrec). Trả dict tên -> mask rec."""
    pR = df["p_R"].to_numpy()
    d = {f"p_R>={t:g}": pR >= t for t in C.V2_REC_THRS}
    k = n_top(C.V2_Q_GROUP, len(df))
    bottom = np.zeros(len(df), bool)
    bottom[np.argsort(pR, kind="stable")[:k]] = True
    d[f"p_R bottom{C.V2_Q_GROUP}%=nonrec"] = ~bottom
    return d


def dependent_defs(df):
    sm = df["s_main"].to_numpy()
    d = {f"s_main>={t:g}": sm >= t for t in C.V2_DEP_TAUS}
    k = n_top(C.V2_Q_GROUP, len(df))
    top = np.zeros(len(df), bool)
    top[np.argsort(-sm, kind="stable")[:k]] = True
    d[f"s_main top{C.V2_Q_GROUP}%"] = top
    return d


def make_masks(df, exp):
    """Nhóm cố định theo mẫu (dùng cho Spearman theo nhóm, bootstrap lấy lại mask theo chỉ số)."""
    rec = df["p_R"].to_numpy() >= 0.5
    dep = df["s_main"].to_numpy() >= 0.5
    mem = df["memorized"].to_numpy() == 1
    m = {"rec": rec, "nonrec": ~rec, "rec_dep": rec & dep, "rec_nodep": rec & ~dep,
         "nonrec_dep": ~rec & dep, "nonrec_nodep": ~rec & ~dep,
         "memorized": mem, "not_memorized": ~mem}
    if exp == "B":
        noisy = (df["group"] == "noisy").to_numpy()
        m.update(noisy=noisy, clean=~noisy, noisy_memorized=noisy & mem,
                 noisy_not_memorized=noisy & ~mem)
    return m


def h3_positives(df):
    """Nhãn nonrec theo R, cố định theo mẫu: p_R < ngưỡng và bản phân vị (20% thấp nhất p_R)."""
    pR = df["p_R"].to_numpy()
    d = {f"nonrec_p{t:g}": pR < t for t in C.V2_REC_THRS}
    k = n_top(C.V2_Q_GROUP, len(df))
    q = np.zeros(len(df), bool)
    q[np.argsort(pR, kind="stable")[:k]] = True
    d[f"nonrec_q{C.V2_Q_GROUP}"] = q
    return d


# ============================================================================
# Metric không phụ thuộc ngưỡng, vector hoá theo (R, n)
# ============================================================================
def metrics_batch_v2(X, M, masks, h3pos, OM):
    """X: điểm, M: điểm chính (đều (R, n)); masks/h3pos: dict tên -> (R, n) bool; OM = 1 - p_R."""
    R, n = X.shape
    allm = np.ones((R, n), bool)
    out = {"spearman_all": _spearman(X, M, allm)}
    for nm, mk in masks.items():
        v = _spearman(X, M, mk)
        v[mk.sum(1) < C.V2_MIN_GROUP_N] = np.nan
        out[f"spearman_{nm}"] = v
    for K in C.V2_P_AT_K:
        Kr = np.full(R, K)
        out[f"p_at_{K}"] = (_topk(X, allm, Kr) & _topk(M, allm, Kr)).sum(1) / K
    for q in C.QS:
        K = n_top(q, n)
        Kr = np.full(R, K)
        tx, tm = _topk(X, allm, Kr), _topk(M, allm, Kr)
        out[f"prec_q{q}"] = (tx & tm).sum(1) / K
        out[f"auroc_q{q}"] = _auroc(X, tm, allm)
        out[f"auprc_q{q}"] = _auprc(X, tm, allm)
    for tau in C.TAUS_ABS:
        pos = M >= tau
        npos = pos.sum(1)
        bad = (npos < C.MIN_POS) | (npos > n - C.MIN_POS)
        for nm, fn in (("auroc", _auroc), ("auprc", _auprc)):
            v = fn(X, pos, allm)
            v[bad] = np.nan
            out[f"{nm}_tau{tau:g}"] = v
    for nm, pos in h3pos.items():                        # H3: (1 - p_Rs) dự đoán nonrec theo R
        out[f"h3_auroc_{nm}"] = _auroc(X, pos, allm)
        out[f"h3_auprc_{nm}"] = _auprc(X, pos, allm)
    out["h3_spearman_pR"] = _spearman(X, OM, allm)      # Spearman(1-p_Rs, 1-p_R) = Spearman(p_Rs, p_R)
    return out


def run_bootstrap_v2(df, reg, masks, h3pos, n_boot, seed=C.BOOT_SEED):
    n = len(df)
    rng = np.random.default_rng(seed)
    idx = np.vstack([np.arange(n), rng.integers(0, n, size=(n_boot, n))])
    mb = {k: v[idx] for k, v in masks.items()}
    hb = {k: v[idx] for k, v in h3pos.items()}
    OM = df["om_p_R"].to_numpy()[idx]
    sm = df["s_main"].to_numpy()
    entries = [(r["name"], df[r["name"]].to_numpy(), sm) for r in reg]
    entries.append(("noise_ceiling", df["kl_R2O"].to_numpy(), df["kl_RO"].to_numpy()))
    entries.append(("ceil_R2_conf", df["om_p_R2"].to_numpy(), sm))     # trần nhiễu của H3 (R2 thay R_s)
    entries.append(("s_main", sm, sm))
    store = {}
    for name, s, m in entries:
        for k, v in metrics_batch_v2(s[idx], m[idx], mb, hb, OM).items():
            store[(name, k)] = v
    return store


def pair_list_v2(names):
    names = set(names)
    P = []

    def add(a, b, tag):
        if a in names and b in names:
            P.append((a, b, tag))
    for f in C.V2_FRACS:
        h = f"s_hybrid_rand_f{f:g}"
        add(h, "s_conf_O", "primary: hybrid vs s_conf_O")
        add(h, "s_ent_O", "primary: hybrid vs s_ent_O")
        add(h, "s_knn", "primary: hybrid vs s_knn")
        add(h, f"s_rs_rand_f{f:g}", "secondary: hybrid vs s_rs (rand)")
    nn = variant_name("nn", C.V2_NN_FRAC)
    rd = variant_name("rand", C.V2_NN_FRAC)
    add(f"s_hybrid_{nn}", f"s_rs_{nn}", "secondary: hybrid vs s_rs (nn)")
    add(f"s_hybrid_{nn}", f"s_hybrid_{rd}", "secondary: nn vs rand (hybrid)")
    add(f"s_rs_{nn}", f"s_rs_{rd}", "secondary: nn vs rand (rs)")
    return P


def ranking_rows_v2(store, reg, pairs):
    info = {r["name"]: r for r in reg}
    rows = []
    for (name, metric), arr in store.items():
        r0 = info.get(name, {})
        lo, hi = ci_of(arr)
        rows.append(dict(row_type="metric", score_name=name, vs_score="", metric=metric,
                         family=r0.get("family", ""), mode=r0.get("mode", ""),
                         frac=r0.get("frac", np.nan), point=float(arr[0]), ci_lo=lo, ci_hi=hi,
                         n_boot=len(arr) - 1, tag=""))
    for a, b, tag in pairs:
        for metric in DIFF_METRICS_V2:
            d = store[(a, metric)] - store[(b, metric)]
            lo, hi = ci_of(d)
            rows.append(dict(row_type="diff", score_name=a, vs_score=b, metric=metric,
                             family=info[a]["family"], mode=info[a]["mode"], frac=info[a]["frac"],
                             point=float(d[0]), ci_lo=lo, ci_hi=hi, n_boot=len(d) - 1, tag=tag))
    if ("noise_ceiling", "prec_q20") in store:
        Cc = store[("noise_ceiling", "prec_q20")]
        for r in reg:
            if r["family"] == "hybrid" and (r["name"], "prec_q20") in store:
                with np.errstate(all="ignore"):
                    ratio = store[(r["name"], "prec_q20")] / Cc
                lo, hi = ci_of(ratio)
                rows.append(dict(row_type="ratio", score_name=r["name"], vs_score="noise_ceiling",
                                 metric="prec_q20", family=r["family"], mode=r["mode"], frac=r["frac"],
                                 point=float(ratio[0]), ci_lo=lo, ci_hi=hi, n_boot=len(ratio) - 1,
                                 tag="primary: ratio to noise ceiling"))
    return pd.DataFrame(rows)


# ============================================================================
# Bảng nhóm
# ============================================================================
def _score_cols(df, reg):
    return ["s_main", "s_conf_O", "s_ent_O"] + (["s_knn"] if "s_knn" in df else []) + \
        [r["name"] for r in reg if r["family"] in ("hybrid", "rs")]


def table_2x2(df, reg):
    """rec/nonrec x dep/nodep cho mọi cặp định nghĩa; n và trung bình từng điểm mỗi ô."""
    cols = _score_cols(df, reg)
    rows = []
    for rn, rec in recoverable_defs(df).items():
        for dn, dep in dependent_defs(df).items():
            for cell, mk in (("rec&dep", rec & dep), ("rec&nodep", rec & ~dep),
                             ("nonrec&dep", ~rec & dep), ("nonrec&nodep", ~rec & ~dep)):
                for c in cols:
                    rows.append(dict(rec_def=rn, dep_def=dn, cell=cell, score_name=c, n=int(mk.sum()),
                                     mean=float(df.loc[mk, c].mean()) if mk.any() else np.nan))
    return pd.DataFrame(rows)


def table_groups(df, reg, exp):
    """Trung bình điểm theo nhóm của O (memorized) và, ở B, theo noisy/clean."""
    cols = _score_cols(df, reg) + ["p_R"]
    m = make_masks(df, exp)
    groups = {"all": np.ones(len(df), bool), "memorized": m["memorized"], "not_memorized": m["not_memorized"]}
    if exp == "B":
        for k in ("noisy", "clean", "noisy_memorized", "noisy_not_memorized"):
            groups[k] = m[k]
    rows = []
    for g, mk in groups.items():
        r = dict(group=g, n=int(mk.sum()))
        for c in cols:
            r[c] = float(df.loc[mk, c].mean()) if mk.any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ============================================================================
# Log, chi phí
# ============================================================================
def load_logs_v2(exp_dir):
    logs = {}
    for s in exp_specs():
        p = os.path.join(run_dir(exp_dir, s.run_id), "log.json")
        if run_done(exp_dir, s.run_id) and os.path.exists(p):
            with open(p) as fh:
                logs[s.run_id] = json.load(fh)
    return logs


def runs_summary_v2(exp_dir, logs):
    rows = []
    for s in exp_specs():
        lg = logs.get(s.run_id)
        failed = os.path.exists(os.path.join(run_dir(exp_dir, s.run_id), "FAILED.txt"))
        rows.append(dict(run_id=s.run_id, status="done" if lg else ("failed" if failed else "missing"),
                         n_train=lg["n_train"] if lg else np.nan,
                         epochs=lg["hparams"]["epochs"] if lg else np.nan,
                         test_acc=lg["test_acc"] if lg else np.nan, acc_F=lg["acc_F"] if lg else np.nan,
                         train_seconds=lg["train_seconds"] if lg else np.nan,
                         smoke=bool(lg.get("smoke", False)) if lg else False,
                         commit=lg["commit"] if lg else ""))
    return pd.DataFrame(rows)


def cost_table_v2(logs, meta):
    """Chi phí đo thật = thời gian R_s / thời gian R (trung bình theo seed)."""
    rows = []
    if "R" not in logs:
        return pd.DataFrame(columns=["variant", "cost"])
    tR = logs["R"]["train_seconds"]
    for v, vm in meta["variants"].items():
        ts = [logs[rs_run_id(vm["mode"], vm["frac"], s)]["train_seconds"] for s in vm["seeds_used"]
              if rs_run_id(vm["mode"], vm["frac"], s) in logs]
        if ts:
            rows.append(dict(variant=v, cost=float(np.mean(ts) / tR)))
    return pd.DataFrame(rows)


# ============================================================================
# Hình
# ============================================================================
def make_figures_v2(df, reg, thr, rank, cost, fig_dir, exp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr  # noqa: F401
    os.makedirs(fig_dir, exist_ok=True)
    eps = 1e-6
    hyb = [r for r in reg if r["family"] == "hybrid"]
    rec = df["p_R"].to_numpy() >= 0.5

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    v = np.maximum(df["s_main"].to_numpy(), eps)
    bins = np.logspace(np.log10(v.min()), np.log10(v.max()), 30)
    for g in sorted(df["group"].unique()):
        axes[0].hist(np.maximum(df.loc[df.group == g, "s_main"], eps), bins=bins, alpha=0.55, label=g)
    axes[0].set_title("s_main theo nhóm")
    for nm, mk in (("rec (p_R>=0.5)", rec), ("nonrec", ~rec)):
        axes[1].hist(np.maximum(df.loc[mk, "s_main"], eps), bins=bins, alpha=0.55, label=nm)
    axes[1].set_title("s_main theo rec/nonrec")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("s_main (nats)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig1_hist_s_main.png"), dpi=130)
    plt.close(fig)

    if hyb:
        fig, axes = plt.subplots(1, len(hyb), figsize=(4.4 * len(hyb), 4), squeeze=False)
        for ax, r in zip(axes[0], hyb):
            for nm, mk in (("rec", rec), ("nonrec", ~rec)):
                ax.scatter(np.maximum(df.loc[mk, "s_main"], eps), np.maximum(df.loc[mk, r["name"]], eps),
                           s=8, alpha=0.6, label=nm)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("s_main")
            ax.set_ylabel(r["name"])
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig2_scatter.png"), dpi=110)
        plt.close(fig)

    targets = [r["name"] for r in hyb] + ["noise_ceiling"]
    taus = list(C.TAUS_ABS)
    fig, axes = plt.subplots(1, len(targets), figsize=(4.6 * len(targets), 4.4), squeeze=False)
    for ax, nm in zip(axes[0], targets):
        d = thr[(thr.score_name == nm) & (thr.scheme == "abs") & (thr.eval_split == "all")]
        mat = np.full((len(taus), len(taus)), np.nan)
        for _, r in d.iterrows():
            mat[taus.index(r.tau_main), taus.index(r.tau_proxy)] = r.F1
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis", origin="lower")
        ax.set_xticks(range(len(taus)))
        ax.set_xticklabels([f"{t:g}" for t in taus], fontsize=7)
        ax.set_yticks(range(len(taus)))
        ax.set_yticklabels([f"{t:g}" for t in taus], fontsize=7)
        ax.set_xlabel("tau_proxy")
        ax.set_ylabel("tau_main")
        ax.set_title(f"F1: {nm}", fontsize=9)
        for a in range(len(taus)):
            for b in range(len(taus)):
                if not np.isnan(mat[a, b]):
                    ax.text(b, a, f"{mat[a, b]:.2f}", ha="center", va="center", fontsize=5,
                            color="w" if mat[a, b] < 0.6 else "k")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig3_heatmap_f1.png"), dpi=120)
    plt.close(fig)

    names = {r["name"] for r in reg} | {"noise_ceiling"}
    lines = [(r["name"], r["name"]) for r in hyb] + \
            [(f"s_rs_rand_f{C.V2_NN_FRAC:g}", "s_rs rand f0.2"), ("s_conf_O", "s_conf_O"),
             ("s_ent_O", "s_ent_O"), ("s_knn", "s_knn"), ("noise_ceiling", "trần nhiễu")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for nm, lb in lines:
        if nm not in names:
            continue
        d = thr[(thr.score_name == nm) & (thr.scheme == "quantile") & (thr.eval_split == "all")].sort_values("q")
        axes[0].plot(d.q, d.precision, marker="o", label=lb)
        c = thr[(thr.score_name == nm) & (thr.scheme == "calibrated") & (thr.calib_on == "q") &
                (thr.eval_split == "test")].sort_values("q")
        ln, = axes[1].plot(c.q, c.precision, marker="o", label=lb)
        axes[1].plot(c.q, c.recall, marker="x", ls="--", color=ln.get_color())
    axes[0].set_title("precision (= recall) theo q, toàn F", fontsize=9)
    axes[1].set_title("calibrated trên F_cal, báo trên F_test (liền: precision, đứt: recall)", fontsize=9)
    for ax in axes:
        ax.set_xlabel("q (%)")
        ax.set_ylim(0, 1.02)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig4_precision_recall_q.png"), dpi=110)
    plt.close(fig)

    if len(cost):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        for ax, (metric, yl) in zip(axes, (("p_at_50", "precision@50"), ("spearman_all", "Spearman"))):
            for r in reg:
                if r["family"] not in ("hybrid", "rs") or not r["variant"]:
                    continue
                c = cost[cost.variant == r["variant"]]
                y = rank[(rank.row_type == "metric") & (rank.score_name == r["name"]) & (rank.metric == metric)]
                if c.empty or y.empty:
                    continue
                ax.scatter(c.cost.iloc[0], y.point.iloc[0], marker="o" if r["family"] == "hybrid" else "^",
                           color="tab:red" if r["mode"] == "nn" else "tab:blue", s=40)
                ax.annotate(r["name"], (c.cost.iloc[0], y.point.iloc[0]), fontsize=5,
                            xytext=(2, 2), textcoords="offset points")
            ax.axvline(C.PRIMARY_MAX_COST, color="k", ls=":", lw=1)
            ax.set_xlabel("chi phí đo thật / thời gian R")
            ax.set_ylabel(yl)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig5_quality_vs_cost.png"), dpi=120)
        plt.close(fig)

    rsn = f"s_rs_rand_f{C.V2_NN_FRAC:g}"
    if rsn in df:
        fig, ax = plt.subplots(figsize=(5, 4.6))
        for g in sorted(df["group"].unique()):
            d = df[df.group == g]
            ax.scatter(1 - d["om_p_R"], 1 - d[rsn], s=8, alpha=0.6, label=g)
        ax.set_xlabel("p_R(y_train)")
        ax.set_ylabel("p_Rs(y_train) (rand f0.2)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig6_h3_pRs_vs_pR.png"), dpi=120)
        plt.close(fig)


# ============================================================================
# Tiêu chí (mục 7) và summary
# ============================================================================
def criteria_v2(rank, cost, logs):
    out = []
    ceil = _pt(rank, "noise_ceiling", "prec_q20")
    tR = logs.get("R", {}).get("test_acc")
    cs_ = _pt(rank, "noise_ceiling", "spearman_all")
    conclusive = cs_ is not None and cs_.point >= C.V2_CEIL_SPEARMAN_MIN     # mốc đủ sạch để kết luận
    for f in C.V2_PRIMARY_FRACS:
        v = variant_name("rand", f)
        nm = f"s_hybrid_{v}"
        p = _pt(rank, nm, "prec_q20")
        if p is None:
            continue
        ratio = _pt(rank, nm, "prec_q20", "ratio", "noise_ceiling")
        d = {k: _pt(rank, nm, "prec_q20", "diff", vs) for k, vs in
             (("conf_O", "s_conf_O"), ("ent_O", "s_ent_O"), ("knn", "s_knn"))}
        d_rs = _pt(rank, nm, "prec_q20", "diff", f"s_rs_{v}")
        cs = cost[cost.variant == v]
        cost_v = float(cs.cost.iloc[0]) if len(cs) else np.nan
        c1 = ratio is not None and ratio.point >= C.PRIMARY_RATIO_TO_CEILING
        c2 = all(x is not None and x.ci_lo > 0 for x in d.values())
        c3 = (not np.isnan(cost_v)) and cost_v <= C.PRIMARY_MAX_COST
        rs_acc = [logs[rs_run_id("rand", f, s)]["test_acc"] for s in C.V2_SEEDS
                  if rs_run_id("rand", f, s) in logs]
        rs_acc = float(np.mean(rs_acc)) if rs_acc else np.nan
        out.append(dict(frac=f, variant=v, p=p, ceil=ceil, ratio=ratio, diffs=d, d_rs=d_rs, cost=cost_v,
                        c1=c1, c2=c2, c3=c3, passed=bool(c1 and c2 and c3), conclusive=conclusive,
                        conf_matches=(d["conf_O"] is not None and d["conf_O"].ci_lo <= 0),
                        rs_acc=rs_acc, rs_weak=(tR is not None and not np.isnan(rs_acc) and
                                                rs_acc < C.V2_RS_WEAK_RATIO * tR),
                        complete=True))
    return out


def write_summary_v2(exp_dir, exp, df, meta, reg, rank, cost, runs_df, logs, crit, flags, tab2, tabg):
    L = [f"# Summary v2, thí nghiệm {exp} ({'CIFAR-100, F ngẫu nhiên' if exp == 'A' else 'CIFAR-100N'})\n",
         "Chỉ gồm số liệu đã chạy; mọi giá trị do code tính từ `scores.csv`.\n"]
    if flags.get("smoke"):
        L.append("> **SMOKE**: 1 epoch mỗi run, KHÔNG dùng làm kết quả.\n")
    if flags.get("dev"):
        L.append("> **DEV**: ảnh và nhãn nhiễu GIẢ, KHÔNG có giá trị khoa học.\n")
    commits = sorted({lg["commit"] for lg in logs.values()})
    L.append(f"- commit của các run: {', '.join(commits) if commits else 'không có run'}")
    if len(commits) > 1:
        L.append("- **CẢNH BÁO: các run đến từ nhiều commit khác nhau.**")
    if any(c.endswith("+dirty") or c == "unknown" for c in commits):
        L.append("- **CẢNH BÁO: có run từ code chưa commit hoặc không rõ commit.**")
    L.append("")
    st = runs_df.status.value_counts().to_dict()
    L.append(f"## Trạng thái run\n\nxong {st.get('done', 0)}/15, thiếu {st.get('missing', 0)}, lỗi {st.get('failed', 0)}. "
             f"epochs trong runs_summary: {sorted(runs_df.epochs.dropna().unique().tolist())}.")
    bad = runs_df[runs_df.status != "done"]
    if len(bad):
        L.append("\nChưa có: " + ", ".join(f"`{r.run_id}` ({r.status})" for r in bad.itertuples()))
    inc = [f"`{k}` (seed dùng {v['seeds_used']})" for k, v in meta["variants"].items() if not v["complete"]]
    if inc:
        L.append("\nBiến thể chưa đủ seed (tạm): " + ", ".join(inc))
    L.append("")

    if "s_main" not in df:
        L.append("Thiếu O, R hoặc R2 nên chưa tính được điểm.\n")
        _w(exp_dir, "summary.md", L)
        return
    L.append("## Model chính\n")
    L.append("| run | test acc | acc trên F (train_label) | acc theo nhóm | giây |\n|---|---|---|---|---|")
    for rid in ("O", "R", "R2"):
        lg = logs.get(rid)
        if lg:
            ag = ", ".join(f"{k} {v:.3f}" for k, v in lg["acc_F_group"].items())
            L.append(f"| {rid} | {_f(lg['test_acc'], 4)} | {_f(lg['acc_F'], 4)} | {ag} | {lg['train_seconds']:.0f} |")
    ceil_sp = _pt(rank, "noise_ceiling", "spearman_all")
    L.append(f"\n**Trần nhiễu** (Spearman KL(R||O) với KL(R2||O)): {_fmt(ceil_sp, 3)}"
             + ("  **< 0.5: mốc quá nhiễu để kết luận, báo cáo và không tự đi tiếp.**"
                if ceil_sp is not None and ceil_sp.point < C.V2_CEIL_SPEARMAN_MIN else ""))
    L.append(f"\nPrecision@100 của trần nhiễu: {_fmt(_pt(rank, 'noise_ceiling', 'prec_q20'), 3)} "
             "(KL(R||O) làm chính, KL(R2||O) làm dự đoán; s_main là trung bình hai cái nên mốc này thiên thấp).\n")

    L.append("## Tiêu chí chính (chốt trước): rand f = 0.10 và 0.20, precision@100 (top 20% của F), s_hybrid\n")
    L.append("Điều kiện: (1) >= 70% trần nhiễu; (2) hơn s_conf_O, s_ent_O, s_knn với CI hiệu số (ghép cặp) không chứa 0; "
             "(3) chi phí đo thật <= 30% một retrain. Điều kiện (4) cùng chiều ở A và B xem `summary_v2.md`.\n")
    L.append("| f | P@100 | trần | tỉ lệ | (1) | vs s_conf_O | vs s_ent_O | vs s_knn | (2) | chi phí | (3) | kết luận |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in crit:
        concl = "ĐẠT (1-3)" if c["passed"] else "KHÔNG ĐẠT"
        if not c["conclusive"]:
            concl = f"KHÔNG KẾT LUẬN (trần nhiễu Spearman < {C.V2_CEIL_SPEARMAN_MIN}; kết quả số bên cạnh chỉ để tham khảo)"
        if not meta["variants"][c["variant"]]["complete"]:
            concl += " (chưa đủ seed)"
        L.append(f"| {c['frac']:g} | {_fmt(c['p'])} | {_fmt(c['ceil'])} | {_fmt(c['ratio'], 2)} | "
                 f"{'ok' if c['c1'] else 'no'} | {_fmt(c['diffs']['conf_O'])} | {_fmt(c['diffs']['ent_O'])} | "
                 f"{_fmt(c['diffs']['knn'])} | {'ok' if c['c2'] else 'no'} | {_f(c['cost'], 3)} | "
                 f"{'ok' if c['c3'] else 'no'} | {concl} |")
    L.append("\n### Kết cục cần báo cáo trung thực\n")
    for c in crit:
        flags_ = []
        if c["passed"]:
            flags_.append("đạt (1-3)")
        if c["conf_matches"]:
            flags_.append("s_conf_O tốt ngang hoặc hơn s_hybrid (CI hiệu số chứa 0 hoặc âm): không cần model phụ")
        if c["rs_weak"]:
            flags_.append(f"R_s yếu (test acc {c['rs_acc']:.3f} < {C.V2_RS_WEAK_RATIO} x test acc R): KL cao giả có thể xảy ra")
        L.append(f"- rand f{c['frac']:g}: " + ("; ".join(flags_) if flags_ else "không rơi vào kết cục nào ở trên"))
    L.append("")

    L.append("## Chỉ số theo điểm (toàn F; khám phá)\n")
    L.append("| điểm | Spearman | P@50 | P@100 | AUROC q20 |\n|---|---|---|---|---|")
    for r in reg + [dict(name="noise_ceiling")]:
        n_ = r["name"]
        L.append(f"| {n_} | {_fmt(_pt(rank, n_, 'spearman_all'), 2)} | {_fmt(_pt(rank, n_, 'p_at_50'), 2)} | "
                 f"{_fmt(_pt(rank, n_, 'p_at_100'), 2)} | {_fmt(_pt(rank, n_, 'auroc_q20'), 2)} |")
    L.append("")

    L.append("## Câu hỏi phụ (chốt trước)\n")
    L.append("1) s_hybrid có hơn s_rs không? (hiệu số P@100; CI chứa 0 hoặc âm: KL chưa thêm giá trị so với confidence của R_s)\n")
    L.append("| biến thể | hiệu số s_hybrid - s_rs | kết luận |\n|---|---|---|")
    for v in meta["variants"]:
        d = _pt(rank, f"s_hybrid_{v}", "prec_q20", "diff", f"s_rs_{v}")
        if d is not None:
            L.append(f"| {v} | {_fmt(d)} | {'hơn' if d.ci_lo > 0 else 'chưa có bằng chứng'} |")
    L.append("\n2) `nn` có hơn `rand` cùng f = 0.20 (ghép cặp, P@100)?\n")
    L.append("| họ điểm | hiệu số nn - rand | kết luận |\n|---|---|---|")
    for fam in ("hybrid", "rs"):
        nn, rd = f"s_{fam}_{variant_name('nn', C.V2_NN_FRAC)}", f"s_{fam}_{variant_name('rand', C.V2_NN_FRAC)}"
        d = _pt(rank, nn, "prec_q20", "diff", rd)
        if d is not None:
            L.append(f"| {fam} | {_fmt(d)} | {'hơn' if d.ci_lo > 0 else 'chưa có bằng chứng'} |")
    L.append("")

    L.append("## H3: R_s có cho biết mẫu nào không suy ra được từ retain?\n")
    L.append("AUROC của (1 - p_Rs(y)) dự đoán `nonrec` theo R (p_R < ngưỡng), và Spearman(p_Rs, p_R). Chỉ dùng R_s, không dùng O. "
             "`ceil_R2_conf` là trần nhiễu (R2 thay R_s).\n")
    L.append("| điểm | AUROC nonrec p<0.5 | AUROC nonrec p<0.1 | AUROC nonrec p<0.3 | AUROC nonrec bottom20% | Spearman(p_Rs, p_R) |\n|---|---|---|---|---|---|")
    for r in [x for x in reg if x["family"] in ("rs", "conf_O", "ent_O", "knn")] + [dict(name="ceil_R2_conf")]:
        n_ = r["name"]
        L.append(f"| {n_} | {_fmt(_pt(rank, n_, 'h3_auroc_nonrec_p0.5'), 2)} | {_fmt(_pt(rank, n_, 'h3_auroc_nonrec_p0.1'), 2)} | "
                 f"{_fmt(_pt(rank, n_, 'h3_auroc_nonrec_p0.3'), 2)} | {_fmt(_pt(rank, n_, 'h3_auroc_nonrec_q20'), 2)} | "
                 f"{_fmt(_pt(rank, n_, 'h3_spearman_pR'), 2)} |")
    L.append("")

    L.append("## Bảng 2x2 (rec: p_R >= 0.5; dep: s_main >= 0.5), trung bình điểm mỗi ô\n")
    sel = tab2[(tab2.rec_def == "p_R>=0.5") & (tab2.dep_def == "s_main>=0.5")]
    show = [c for c in ("s_main", "s_conf_O", "s_ent_O", "s_knn", f"s_hybrid_rand_f{C.V2_NN_FRAC:g}",
                        f"s_rs_rand_f{C.V2_NN_FRAC:g}") if c in set(sel.score_name)]
    L.append("| ô | n | " + " | ".join(show) + " |\n|---|---|" + "---|" * len(show))
    for cell in ("rec&dep", "rec&nodep", "nonrec&dep", "nonrec&nodep"):
        s_ = sel[sel.cell == cell]
        n_ = int(s_.n.iloc[0]) if len(s_) else 0
        vals = [_f(float(s_[s_.score_name == c].iloc[0]["mean"]), 3) if n_ else "NaN" for c in show]
        L.append(f"| {cell} | {n_} | " + " | ".join(vals) + " |")
    L.append("\nMọi cặp ngưỡng khác (0.1, 0.3, phân vị 20%; s_main 0.1, 1, top 20%) nằm trong `table_2x2.csv`.\n")
    L.append("## Theo nhóm của O (memorized) " + ("và noisy/clean" if exp == "B" else "") + "\n")
    show = [c for c in ("p_R", "s_main", "s_conf_O", "s_ent_O", f"s_hybrid_rand_f{C.V2_NN_FRAC:g}",
                        f"s_rs_rand_f{C.V2_NN_FRAC:g}") if c in tabg.columns]
    L.append("| nhóm | n | " + " | ".join(show) + " |\n|---|---|" + "---|" * len(show))
    for _, r in tabg.iterrows():
        L.append(f"| {r['group']} | {int(r['n'])} | " + " | ".join(_f(float(r[c]), 3) for c in show) + " |")
    L.append("")

    L.append("## Chi phí đo thật (thời gian R_s / thời gian R) và test acc của R_s\n")
    L.append("| biến thể | chi phí | test acc R_s (trung bình seed) |\n|---|---|---|")
    for v, vm in meta["variants"].items():
        cs = cost[cost.variant == v]
        accs = [logs[rs_run_id(vm["mode"], vm["frac"], s)]["test_acc"] for s in vm["seeds_used"]
                if rs_run_id(vm["mode"], vm["frac"], s) in logs]
        L.append(f"| {v} | {_f(float(cs.cost.iloc[0]), 3) if len(cs) else 'n/a'} | "
                 f"{_f(float(np.mean(accs)), 4) if accs else 'n/a'} |")
    L.append("\nThời gian đo trên GPU của từng phiên Kaggle nên chi phí là xấp xỉ.\n")
    L.append("## Giới hạn (mục 10)\n")
    L.append("- Mỗi thí nghiệm một forget set; seed chỉ có ở model phụ. Kết luận ở mức pilot.\n"
             "- Nhãn CIFAR-100N do người gán, có tương quan với hình ảnh, nên một phần mẫu nhiễu vẫn suy ra được từ retain.\n"
             "- s_hybrid là giả thuyết sinh sau khi xem kết quả v1; tiêu chí ở mục 7 là lần kiểm chứng đầu tiên.\n"
             "- Model phụ có recipe khác (batch, lr, số bước) so với model chính.\n"
             "- Chưa chạy thuật toán unlearning. Đánh giá Leak trên phần nonrec là bước sau, chỉ làm nếu H1 và H3 đạt.\n"
             "- KL từng mẫu trên 100 lớp rất nhiễu; chỉ đọc ở mức nhóm và thứ hạng.\n"
             "- Nhóm trong bootstrap (rec, dep, memorized, nonrec) cố định theo mẫu từ dữ liệu gốc, không tính lại theo từng lần resample.\n")
    _w(exp_dir, "summary.md", L)


def _w(d, name, lines):
    with open(os.path.join(d, name), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def write_combined(root, results, smoke):
    """summary_v2.md: tiêu chí (4) cùng chiều ở A và B; mỗi thí nghiệm vẫn báo riêng."""
    L = ["# Summary v2: A và B\n"]
    if smoke:
        L.append("> **SMOKE / DEV**: KHÔNG dùng làm kết quả.\n")
    L.append("Mỗi thí nghiệm báo riêng. Nếu chỉ một thí nghiệm đạt thì báo cáo đúng như vậy, không gộp.\n")
    L.append("| f | A (1-3) | B (1-3) | (4) cùng chiều | kết luận |\n|---|---|---|---|---|")
    for f in C.V2_PRIMARY_FRACS:
        row = {}
        for exp in ("A", "B"):
            c = next((x for x in results.get(exp, {}).get("crit", []) if x["frac"] == f), None)
            row[exp] = None if c is None else ("inconclusive" if not c["conclusive"] else c["passed"])
        def lab(x):
            return ("chưa có" if x is None else "không kết luận (trần nhiễu < 0.5)" if x == "inconclusive"
                    else ("đạt" if x else "không đạt"))
        if "inconclusive" in row.values():
            same, concl = "không xét", "KHÔNG KẾT LUẬN: trần nhiễu < 0.5 ở ít nhất một thí nghiệm, mốc quá nhiễu"
        elif row["A"] is None or row["B"] is None:
            same, concl = "chưa đủ", "chưa kết luận (thiếu một thí nghiệm)"
        elif row["A"] and row["B"]:
            same, concl = "có (cùng đạt)", "ĐẠT ở cả A và B"
        elif not row["A"] and not row["B"]:
            same, concl = "có (cùng không đạt)", "KHÔNG ĐẠT ở cả A và B"
        else:
            same, concl = "không", f"chỉ {'A' if row['A'] else 'B'} đạt: báo cáo riêng, không gộp"
        L.append(f"| {f:g} | {lab(row['A'])} | {lab(row['B'])} | {same} | {concl} |")
    L.append("\nChi tiết từng thí nghiệm: `A/summary.md`, `B/summary.md`.\n")
    _w(root, "summary_v2.md", L)


# ============================================================================
# Điểm vào
# ============================================================================
def run_evaluation_v2(exp_dir, exp, smoke=False):
    from .data import load_split
    split = load_split(os.path.join(exp_dir, f"split_{exp}.npz"))
    df, meta = build_scores_v2(exp_dir, split)
    save_scores_v2(exp_dir, df, meta)
    logs = load_logs_v2(exp_dir)
    runs_df = runs_summary_v2(exp_dir, logs)
    runs_df.to_csv(os.path.join(exp_dir, "runs_summary.csv"), index=False)
    flags = dict(smoke=smoke, dev=C.DEV)
    if not smoke:
        bad = [s.run_id for s in exp_specs() if s.run_id in logs and
               (logs[s.run_id]["hparams"]["epochs"] != s.epochs or logs[s.run_id].get("smoke"))]
        if bad:
            _stop(f"run có epochs khác {C.MAIN['epochs']} hoặc cờ smoke bật: {bad}. "
                  "Không dùng kết quả smoke làm kết quả thật.")
    if "s_main" not in df:
        write_summary_v2(exp_dir, exp, df, meta, [], pd.DataFrame(), pd.DataFrame(), runs_df, logs, [],
                         flags, pd.DataFrame(), pd.DataFrame())
        print(f"[{exp}] thiếu O/R/R2: chỉ ghi runs_summary.csv và summary.md")
        return dict(crit=[])
    reg = score_registry_v2(df, meta)
    n = len(df)
    masks = {"all": np.ones(n, bool), "cal": split.split == 0, "test": split.split == 1}
    grp = split.group
    gnames = tuple(str(x) for x in split.group_names)
    rows = []
    for r in reg:
        base = dict(score_name=r["name"], mode=r["mode"], k=r["frac"], main_def="s_main")
        rows += threshold_rows(base, df["s_main"].to_numpy(), df[r["name"]].to_numpy(), masks, grp,
                               r["kl_scale"], gnames)
    base = dict(score_name="noise_ceiling", mode="", k=np.nan, main_def="KL(R||O)")
    rows += threshold_rows(base, df["kl_RO"].to_numpy(), df["kl_R2O"].to_numpy(), masks, grp, True, gnames)
    thr = pd.DataFrame(rows).rename(columns={"k": "frac"})
    thr.to_csv(os.path.join(exp_dir, "results_thresholds.csv"), index=False)

    n_boot = C.N_BOOT_SMOKE if smoke else C.N_BOOT
    print(f"[{exp}] bootstrap {n_boot} lần ...", flush=True)
    store = run_bootstrap_v2(df, reg, make_masks(df, exp), h3_positives(df), n_boot)
    rank = ranking_rows_v2(store, reg, pair_list_v2([r["name"] for r in reg]))
    rank.to_csv(os.path.join(exp_dir, "results_ranking.csv"), index=False)

    tab2, tabg = table_2x2(df, reg), table_groups(df, reg, exp)
    tab2.to_csv(os.path.join(exp_dir, "table_2x2.csv"), index=False)
    tabg.to_csv(os.path.join(exp_dir, "table_groups.csv"), index=False)
    cost = cost_table_v2(logs, meta)
    cost.to_csv(os.path.join(exp_dir, "cost.csv"), index=False)
    make_figures_v2(df, reg, thr, rank, cost, os.path.join(exp_dir, "figures"), exp)
    crit = criteria_v2(rank, cost, logs)
    write_summary_v2(exp_dir, exp, df, meta, reg, rank, cost, runs_df, logs, crit, flags, tab2, tabg)
    print(f"[{exp}] đã ghi results_thresholds.csv, results_ranking.csv, runs_summary.csv, cost.csv, "
          "table_2x2.csv, table_groups.csv, figures/, summary.md")
    return dict(crit=crit)
