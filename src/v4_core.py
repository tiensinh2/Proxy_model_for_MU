"""Pre-registered v4.1 data, selection and statistical rules (CPU-only)."""
import itertools
import math
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata
from . import config as C

DATASETS = ("A", "B")
METHODS = ("neggrad", "salun", "scrub")
SEEDS = (0, 1, 2)
VARIANTS = ("oc50", "oc20", "oc30", "plateau")
KAPPAS = (5, 10, 20, 40)
LAMBDAS = (.25, .5, .75, 1.)
KS = (100, 200, 300, None)
STRATEGIES = ("sel", "ALL", "conf_O", "RAND")
EPS = 3.
VERSION = "4.1"


def rng(*seed):
    return np.random.default_rng(np.random.SeedSequence(seed))


def stratified(pool, labels, n, seed):
    """Equal allocation per class; remainder in seeded class order. No replacement."""
    pool = np.asarray(pool, dtype=np.int64)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if not 0 < n <= len(pool):
        raise ValueError("invalid stratified sample size")
    g = rng(*seed)
    order = g.permutation(classes)
    base, rest = divmod(n, len(classes))
    parts = []
    for i, c in enumerate(order):
        ids = pool[labels[pool] == c]
        size = base + int(i < rest)
        if len(ids) < size:
            raise ValueError(f"class {c} has only {len(ids)} samples, need {size}")
        parts.append(g.choice(ids, size, replace=False))
    return np.sort(np.concatenate(parts))


def make_split(clean, labels, exp, n_v=2500, n_f=500, seed=0):
    clean, labels = np.asarray(clean, np.int64), np.asarray(labels, np.int64)
    if clean.shape != labels.shape or len(clean) != len(labels) or n_f % 4:
        raise ValueError("invalid labels or forget size")
    all_ids = np.arange(len(clean))
    V = stratified(all_ids, labels, n_v, (seed, 41))
    D = np.setdiff1d(all_ids, V)
    g = rng(seed, 42)
    if exp == "B":
        wrong = D[clean[D] != labels[D]]
        right = D[clean[D] == labels[D]]
        F = np.sort(np.r_[g.choice(wrong, n_f//2, False), g.choice(right, n_f//2, False)])
        group = (clean[F] != labels[F]).astype(np.int8)
        names = np.array(["clean", "noisy"])
    else:
        F = np.sort(g.choice(D, n_f, False))
        group = np.zeros(n_f, np.int8)
        names = np.array(["random"])
    fold = np.ones(n_f, np.int8)
    for c in np.unique(group):
        ids = np.flatnonzero(group == c)
        fold[g.choice(ids, len(ids)//2, False)] = 0
    Dr = np.setdiff1d(D, F)
    res = dict(V=V, D_all_ids=D, D_r_ids=Dr, F_ids=F, train_label=labels,
               y_clean=clean, group=group, group_names=names, split=fold, exp=np.array(exp))
    validate_split(res, len(clean), n_v, n_f)
    return res


def validate_split(z, n, n_v=2500, n_f=500):
    V, D, Dr, F = (z[k] for k in ("V", "D_all_ids", "D_r_ids", "F_ids"))
    assert len(V) == n_v and len(F) == n_f
    assert len(np.unique(np.r_[V, F, Dr])) == n and len(V)+len(F)+len(Dr) == n
    assert np.array_equal(np.sort(np.r_[V,F,Dr]), np.arange(n))
    assert np.array_equal(np.sort(np.r_[F,Dr]), D)
    assert np.sum(z["split"] == 0) == n_f//2 and np.sum(z["split"] == 1) == n_f//2
    if str(z["exp"]) == "B":
        assert (z["group"] == 1).sum() == n_f//2
        assert (z["group"][z["split"] == 0] == 1).sum() == n_f//4


def proxy_split(z, m, seed, h_seed=0, h_n=5000):
    labels, Dr = z["train_label"], z["D_r_ids"]
    # Reserve the exact class quotas required for H before allocating S.
    classes = np.unique(labels)
    base, extra = divmod(h_n, len(classes))
    h_order = rng(52, seed, h_seed).permutation(classes)
    reserve = {int(c): base + int(i < extra) for i, c in enumerate(h_order)}
    # H seeds may change the remainder allocation. CIFAR has no remainder.
    capacity = {int(c): int(np.sum(labels[Dr] == c)) - reserve[int(c)] for c in classes}
    if any(x < 0 for x in capacity.values()) or sum(capacity.values()) < m:
        raise ValueError("insufficient per-class capacity for S while reserving H")
    g = rng(51, seed)
    order = g.permutation(classes)
    q, r = divmod(m, len(classes))
    quota = {int(c): min(q + int(i < r), capacity[int(c)]) for i, c in enumerate(order)}
    remaining = m - sum(quota.values())
    while remaining:
        eligible = [int(c) for c in order if quota[int(c)] < capacity[int(c)]]
        if not eligible:
            raise ValueError("cannot allocate S while reserving H")
        for c in eligible:
            if not remaining:
                break
            quota[c] += 1
            remaining -= 1
    S = np.sort(np.concatenate([g.choice(Dr[labels[Dr] == c], quota[int(c)], replace=False)
                                for c in order]))
    H = stratified(np.setdiff1d(Dr, S), labels, h_n, (52, seed, h_seed))
    assert not np.intersect1d(S, H).size
    assert not np.intersect1d(np.r_[S,H], np.r_[z["F_ids"],z["V"]]).size
    assert len(S) == m and len(H) == h_n
    return S, H


def label_p(logits, labels, T=1.):
    z = np.asarray(logits, float) / T
    return np.exp(z[np.arange(len(labels)), labels] - logsumexp(z, axis=1))


def temperature(logits, labels):
    z = np.asarray(logits, float)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite calibration logits")
    def loss(logT):
        zz = z / np.exp(logT)
        return np.mean(logsumexp(zz, axis=1) - zz[np.arange(len(labels)), labels])
    fit = minimize_scalar(loss, bounds=(-7., 7.), method="bounded")
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError("temperature fit failed")
    return float(np.exp(fit.x))


def top_mask(score, n, eligible=None):
    score = np.asarray(score)
    ids = np.arange(len(score)) if eligible is None else np.flatnonzero(eligible)
    order = ids[np.argsort(-score[ids], kind="stable")]
    result = np.zeros(len(score), bool)
    result[order[:n]] = True
    return result


def select(logits, y, T, k=None, threshold="argmax"):
    p = label_p(logits, y, T)
    eligible = logits.argmax(1) != y if threshold == "argmax" else p < .5
    if threshold not in ("argmax", "p50"):
        raise ValueError(threshold)
    return top_mask(1-p, int(eligible.sum()) if k is None else k, eligible)


def masks(logits, y, T, p_O, seed, k=None):
    sel = select(logits, y, T, k)
    n = int(sel.sum())
    rand = np.zeros(len(y), bool)
    rand[rng(61, seed).choice(len(y), n, False)] = True
    return dict(sel=sel, ALL=np.ones(len(y), bool), conf_O=top_mask(1-np.asarray(p_O), n), RAND=rand)


def targets(p_O, p_Rs, lam):
    if lam not in LAMBDAS:
        raise ValueError("lambda must be pre-registered")
    return (1-lam)*np.asarray(p_O)+lam*np.asarray(p_Rs), np.asarray(p_Rs)>=np.asarray(p_O)


def active_mask(p, tau, exempt, selected, initial=False):
    mask=np.asarray(selected) & (np.asarray(p)>np.asarray(tau))
    return mask & ~np.asarray(exempt) if initial else mask


def auc(score,y):
    y = np.asarray(y,bool)
    if not y.any() or y.all():
        return np.nan
    ranks = rankdata(score)
    n = y.sum()
    return float((ranks[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def ap(score,y):
    y = np.asarray(y,bool)
    if not y.any() or y.all():
        return np.nan
    # group tied scores (exact average precision)
    order = np.argsort(-np.asarray(score),kind="stable")
    s, yy = np.asarray(score)[order], y[order]
    end = np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    tp = np.cumsum(yy)[end]
    return float(np.sum(np.diff(np.r_[0,tp])*tp/(end+1))/y.sum())


def prf(mask, need):
    mask, need = np.asarray(mask,bool), np.asarray(need,bool)
    tp = int((mask & need).sum())
    prec = tp/mask.sum() if mask.any() else 0.
    rec = tp/need.sum() if need.any() else np.nan
    return dict(n=int(mask.sum()), precision=float(prec), recall=float(rec),
                f1=float(2*prec*rec/(prec+rec)) if prec+rec>0 else 0.)


def paired_ci(a,b,metric, y=None, n_boot=C.N_BOOT):
    """Paired resampling of same seeds and same examples; NaN replicates excluded and counted."""
    a,b = np.asarray(a),np.asarray(b)
    assert a.shape==b.shape and a.ndim==2
    y = None if y is None else np.asarray(y)
    def evaluate(s,ix):
        yy = None if y is None else y[ix]
        vals=[metric(a[i,ix],yy)-metric(b[i,ix],yy) for i in s]
        return float(np.mean(vals))
    est=evaluate(range(len(a)),np.arange(a.shape[1]))
    g=rng(C.BOOT_SEED)
    boot=np.array([evaluate(g.integers(len(a),size=len(a)),g.integers(a.shape[1],size=a.shape[1]))
                   for _ in range(n_boot)])
    finite=boot[np.isfinite(boot)]
    lo,hi=np.percentile(finite,C.CI) if len(finite) else (np.nan,np.nan)
    return dict(diff=est,lo=float(lo),hi=float(hi),n_boot_valid=len(finite))


def plan():
    """Exactly 48 operational primary + 9 k-sweep + 12 static runs per cell."""
    for exp,method in itertools.product(DATASETS,METHODS):
        for strategy,lam,seed in itertools.product(STRATEGIES,LAMBDAS,SEEDS):
            yield dict(exp=exp,method=method,mode="operational",strategy=strategy,lam=lam,k=None,seed=seed)
        for k,seed in itertools.product(KS[:-1],SEEDS):
            yield dict(exp=exp,method=method,mode="sweep",strategy="sel",lam=1.,k=k,seed=seed)
        for strategy,seed in itertools.product(STRATEGIES,SEEDS):
            yield dict(exp=exp,method=method,mode="static",strategy=strategy,lam=None,k=None,seed=seed)
