"""v3: metric của từng checkpoint (mục 4): KL, Leak_KL, OverForget_KL, membership AUROC. float64."""
import numpy as np
from scipy.stats import rankdata

from . import config as C
from .scores import log_softmax, one_minus_p


def label_logp(logits, y):
    """log p(y), log(1 - p(y)) và p(y); 1-p tính bằng tổng xác suất các lớp khác để giữ độ chính xác."""
    lp = log_softmax(logits, axis=1)[np.arange(len(y)), np.asarray(y)]
    om = one_minus_p(logits, y)
    return lp, np.log(np.maximum(om, 1e-300)), om


def binary_kl(logits_a, logits_b, y):
    """kl(p_a(y) || p_b(y)) nhị phân trên nhãn y, từng mẫu (>= 0)."""
    lpa, loma, oma = label_logp(logits_a, y)
    lpb, lomb, _ = label_logp(logits_b, y)
    pa = np.exp(lpa)
    t1 = np.where(pa > 0, pa * (lpa - lpb), 0.0)
    t2 = np.where(oma > 0, oma * (loma - lomb), 0.0)
    return np.maximum(t1 + t2, 0.0)


def leak_overforget(logits_R, logits_U, y, need):
    """Leak_KL: trung bình trên `need` của 1[p_U(y) > p_R(y)] * kl(p_R(y) || p_U(y));
    OverForget_KL: trung bình trên `noneed` của 1[p_U(y) < p_R(y)] * kl(...). So sánh bằng log p."""
    lpr, _, _ = label_logp(logits_R, y)
    lpu, _, _ = label_logp(logits_U, y)
    kl = binary_kl(logits_R, logits_U, y)
    need = np.asarray(need, bool)
    leak = float(np.where(lpu > lpr, kl, 0.0)[need].mean()) if need.any() else float("nan")
    over = float(np.where(lpu < lpr, kl, 0.0)[~need].mean()) if (~need).any() else float("nan")
    return leak, over


def membership_auc(loss_members, loss_nonmembers):
    """AUROC của điểm -loss phân biệt mẫu 'thành viên' (đã train) với 'không thành viên' (test).
    0.5 = không phân biệt được. NaN nếu một bên < V3_MIA_MIN_N."""
    a, b = np.asarray(loss_members, float), np.asarray(loss_nonmembers, float)
    if len(a) < C.V3_MIA_MIN_N or len(b) < C.V3_MIA_MIN_N:
        return float("nan")
    r = rankdata(np.concatenate([-a, -b]))
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
