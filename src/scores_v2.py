"""v2: s_main, s_hybrid, s_rs, s_conf_O, s_ent_O, s_knn và nhóm mẫu (mục 4-5). float64, T = 1."""
import json
import os

import numpy as np
import pandas as pd

from . import config as C
from .runs_v2 import rs_run_id, variant_list, variant_name
from .scores import kl_full, load_logits_F, log_softmax, one_minus_p


def entropy(logits):
    lp = log_softmax(logits, axis=1)
    return -(np.exp(lp) * lp).sum(1)


def p_of_label(logits, y):
    lp = log_softmax(logits, axis=1)
    return np.exp(lp[np.arange(len(y)), np.asarray(y)])


def s_knn_v2(nbr, train_label, z_ids):
    """1 - tỉ lệ trong k láng giềng cùng train_label với mẫu."""
    return 1.0 - (train_label[nbr] == train_label[z_ids][:, None]).mean(1)


def build_scores_v2(exp_dir, split):
    """Bảng điểm cho mọi mẫu trong F. Biến thể thiếu seed dùng các seed có và được ghi trong meta."""
    F = split.F_ids
    y = split.train_label[F]
    names = [str(x) for x in split.group_names]
    df = pd.DataFrame(dict(id=F, group=[names[g] for g in split.group],
                           split=[C.SPLIT_NAMES[s] for s in split.split],
                           y_train=y, y_clean=split.y_clean[F]))
    meta = dict(variants={}, missing=[])
    O, R, R2 = (load_logits_F(exp_dir, r) for r in ("O", "R", "R2"))
    if O is None or R is None or R2 is None:
        meta["missing"] += [r for r, x in (("O", O), ("R", R), ("R2", R2)) if x is None]
        return df, meta

    cols = {}
    cols["kl_RO"] = kl_full(R, O)
    cols["kl_R2O"] = kl_full(R2, O)
    cols["s_main"] = (cols["kl_RO"] + cols["kl_R2O"]) / 2
    cols["s_conf_O"] = one_minus_p(O, y)
    cols["s_ent_O"] = entropy(O)
    cols["p_R"] = p_of_label(R, y)
    cols["om_p_R"] = one_minus_p(R, y)
    cols["om_p_R2"] = one_minus_p(R2, y)
    cols["memorized"] = (O.argmax(1) == y).astype(int)       # theo O, không dùng KL

    knn_path = os.path.join(exp_dir, f"knn{C.V2_KNN_K}.npz")
    if os.path.exists(knn_path):
        cols["s_knn"] = s_knn_v2(np.load(knn_path)["nbr"], split.train_label, F)

    for mode, frac in variant_list():
        v = variant_name(mode, frac)
        used = []
        for s in C.V2_SEEDS:
            rid = rs_run_id(mode, frac, s)
            lg = load_logits_F(exp_dir, rid)
            if lg is None:
                meta["missing"].append(rid)
                continue
            used.append(s)
            cols[f"kl_RsO__{v}__s{s}"] = kl_full(lg, O)
            cols[f"om_p_Rs__{v}__s{s}"] = one_minus_p(lg, y)
        if not used:
            continue
        cols[f"s_hybrid_{v}"] = np.mean([cols[f"kl_RsO__{v}__s{s}"] for s in used], axis=0)
        cols[f"s_rs_{v}"] = np.mean([cols[f"om_p_Rs__{v}__s{s}"] for s in used], axis=0)
        meta["variants"][v] = dict(mode=mode, frac=frac, seeds_expected=list(C.V2_SEEDS),
                                   seeds_used=used, complete=len(used) == len(C.V2_SEEDS))
    df = pd.concat([df, pd.DataFrame(cols)], axis=1)
    meta["missing"] = sorted(set(meta["missing"]))
    return df, meta


def score_registry_v2(df, meta):
    reg = []
    for v, vm in meta["variants"].items():
        reg.append(dict(name=f"s_hybrid_{v}", family="hybrid", mode=vm["mode"], frac=vm["frac"],
                        variant=v, kl_scale=True))
        reg.append(dict(name=f"s_rs_{v}", family="rs", mode=vm["mode"], frac=vm["frac"],
                        variant=v, kl_scale=False))
    for nm, fam in (("s_conf_O", "conf_O"), ("s_ent_O", "ent_O"), ("s_knn", "knn")):
        if nm in df:
            reg.append(dict(name=nm, family=fam, mode="", frac=np.nan, variant="", kl_scale=False))
    return reg


def save_scores_v2(exp_dir, df, meta):
    df.to_csv(os.path.join(exp_dir, "scores.csv"), index=False)
    with open(os.path.join(exp_dir, "scores_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
