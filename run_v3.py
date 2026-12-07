"""v3: unlearn chỉ trên các mẫu được phân loại "cần quên" (docs/SETUP_v3.md). Dùng split và model của v2, không train lại.

    python run_v3.py --stage {0..6 | 2-6 | 2,3} --out /kaggle/working [--v2-dir <thư mục output v2>]
    python run_v3.py --stage 1 [--methods neggrad scrub salun] [--hp neggrad.lr=3e-4 ...]   # pilot ALL trên A
    python run_v3.py --freeze [--p2-margin 0.10]     # chốt siêu tham số và biên P2 TRƯỚC khi chạy stage 2

Stage 0: tests + kiểm tra mục 1 + smoke | 1: pilot ALL trên A | 2: A NegGrad pha 1 (ALL, ORACLE, RAND) + cổng
3: A NegGrad pha 2 (s_rs, s_hybrid, conf_O) | 4: A SalUn và SCRUB | 5: B cả ba phương pháp | 6: đánh giá (CPU)
Output: <out>/v3/{A,B}/{phương pháp}/{chiến lược}/ và <out>/v3/summary_v3.md.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config as C                                                        # noqa: E402
from src.select_v3 import (check_scores_columns, family_of, load_selection, make_selection,   # noqa: E402
                           save_selection, strategy_ids)

EXPS = ("A", "B")


def banner(msg):
    print("\n" + "=" * 78 + f"\n{msg}\n" + "=" * 78, flush=True)


def stop(msg, code=4):
    print("\nDỪNG VÀ BÁO: " + msg, flush=True)
    raise SystemExit(code)


def parse_stages(text):
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if not out or any(x < 0 or x > 6 for x in out):
        raise SystemExit("--stage phải nằm trong 0..6 (ví dụ 3, 2-6, hoặc 2,3,6)")
    if 0 in out and len(out) > 1:
        raise SystemExit("stage 0 phải chạy riêng")
    return sorted(set(out))


def parse_hp(items):
    """['neggrad.lr=3e-4', ...] -> {'neggrad': {'lr': 3e-4}}"""
    out = {}
    for it in items or []:
        k, v = it.split("=")
        m, key = k.split(".")
        if m not in C.V3_HP_DEFAULTS or key not in C.V3_HP_DEFAULTS[m]:
            raise SystemExit(f"--hp: không có siêu tham số {k}")
        t = type(C.V3_HP_DEFAULTS[m][key])
        out.setdefault(m, {})[key] = t(float(v)) if t is int else t(v)
    return out


# ============================================================================
# Kiểm tra đầu vào (mục 1)
# ============================================================================
def check_inputs(v2_root, smoke):
    """|F| = 500, hash commit của run cũ, epochs = 50, smoke = False, có trọng số O, R, R2 và R_s dùng để chọn."""
    from src.data import load_split
    want_ep = C.SMOKE_EPOCHS if smoke else C.MAIN["epochs"]
    for exp in EXPS:
        d = os.path.join(v2_root, exp)
        sp_path = os.path.join(d, f"split_{exp}.npz")
        if not os.path.exists(sp_path):
            stop(f"[{exp}] thiếu {sp_path}: cần output của run_v2 (split và model). Không tạo lại split.")
        split = load_split(sp_path)
        if len(split.F_ids) != C.V2_N_F:
            stop(f"[{exp}] |F| = {len(split.F_ids)} khác {C.V2_N_F}")
        commits = set()
        need = ["O", "R", "R2"] + [f"Rs_{C.V3_RS_VARIANT}_s{k}" for k in C.V3_SEEDS]
        for rid in need:
            rd = os.path.join(d, "runs", rid)
            if not os.path.exists(os.path.join(rd, "DONE")):
                stop(f"[{exp}] thiếu run {rid} của v2 (chưa DONE). Không train lại O.")
            if rid in ("O", "R", "R2") and not os.path.exists(os.path.join(rd, "model.pt")):
                stop(f"[{exp}] thiếu trọng số {rid}/model.pt. Dừng, không train lại.")
            lg = json.load(open(os.path.join(rd, "log.json")))
            if lg["hparams"]["epochs"] != want_ep or bool(lg.get("smoke", False)) != smoke:
                stop(f"[{exp}] run {rid}: epochs={lg['hparams']['epochs']}, smoke={lg.get('smoke')} "
                     f"(cần epochs={want_ep}, smoke={smoke})")
            commits.add(lg["commit"])
        print(f"[{exp}] |F|={len(split.F_ids)}; commit của run v2: {sorted(commits)}; "
              f"epochs={want_ep}, smoke={smoke}")
        if len(commits) > 1 or any(c.endswith("+dirty") or c == "unknown" for c in commits):
            print(f"  CẢNH BÁO [{exp}]: run v2 đến từ nhiều commit hoặc code chưa commit.")
        if not os.path.exists(os.path.join(d, "scores.csv")):
            stop(f"[{exp}] thiếu scores.csv của v2 (chạy stage 6 của run_v2).")


# ============================================================================
# Ngữ cảnh
# ============================================================================
class Env3:
    def __init__(self, v2_root, root, smoke, force, quota, extras, need_gpu=True):
        self.v2_root, self.root, self.smoke, self.force, self.quota, self.extras = v2_root, root, smoke, force, quota, extras
        self.v2env = None
        self.ctxs = {}
        self.need_gpu = need_gpu
        self.method_secs = {}

    def exp(self, exp):
        import torch
        from run_v2 import Env
        if exp in self.ctxs:
            return self.ctxs[exp]
        if self.v2env is None:
            self.v2env = Env(self.v2_root, self.smoke, self.force, self.quota)
        c2 = self.v2env.exp(exp)                           # split và dữ liệu của v2 (không tạo lại split)
        d3 = os.path.join(self.root, exp)
        os.makedirs(d3, exist_ok=True)
        split, dev = c2.split, self.v2env.device
        ids = retain_eval_ids(d3, split, C.V3_SMOKE_EVAL_N if self.smoke else C.V3_RETAIN_EVAL_N)
        ctx = SimpleNamespace(
            exp=exp, dir=d3, v2_dir=c2.dir, data=c2.data, split=split, device=dev, smoke=self.smoke,
            O_path=os.path.join(c2.dir, "runs", "O", "model.pt"),
            retain_ids_t=torch.as_tensor(split.D_r_ids, device=dev),
            retain_eval_ids_t=torch.as_tensor(ids, device=dev),
            eval_n_test=C.V3_SMOKE_EVAL_N if self.smoke else int(c2.data.Xte.shape[0]))
        self.ctxs = {exp: ctx}                              # chỉ giữ một thí nghiệm trên GPU
        return ctx


def retain_eval_ids(d3, split, n):
    """10,000 mẫu cố định lấy ngẫu nhiên từ D \\ F (retain_eval.npy; split_seed = 0)."""
    p = os.path.join(d3, "retain_eval.npy")
    if os.path.exists(p):
        ids = np.load(p)
        assert len(ids) == n and np.isin(ids, split.D_r_ids).all() and np.intersect1d(ids, split.F_ids).size == 0
        return ids
    rng = np.random.default_rng(np.random.SeedSequence([C.SPLIT_SEED, 77]))
    ids = np.sort(rng.choice(split.D_r_ids, size=n, replace=False))
    np.save(p, ids)
    return ids


def ensure_selection(env, exp):
    import pandas as pd
    d3 = os.path.join(env.root, exp)
    os.makedirs(d3, exist_ok=True)
    if os.path.exists(os.path.join(d3, "selection.npz")):
        return
    df = pd.read_csv(os.path.join(env.v2_root, exp, "scores.csv"))
    check_scores_columns(df)
    masks, info = make_selection(df, env.extras)
    save_selection(d3, masks, info)
    shutil.copy2(os.path.join(env.v2_root, exp, "scores.csv"), os.path.join(d3, "scores.csv"))
    banner(f"[{exp}] chọn tập unlearn (θ trên F_cal, báo cáo trên F_test)")
    print(f"  nhãn đáp án (s_main >= {C.V3_NEED_TAU}): {info['label']}")
    for sid in strategy_ids(env.extras)[1]:
        i = info[sid]
        if "theta" in i:
            print(f"  {sid}: θ={i['theta']:.5g}, BA cal {i['ba_cal']:.3f}, BA test {i['ba_test']:.3f}, "
                  f"|U|={i['n_selected']} (F_test: {i['n_selected_test']})")


def ensure_reference(env, ctx):
    """Đánh giá O, R, R2 bằng đúng hàm đánh giá của unlearn (để so sánh nhất quán); đối chiếu logits với v2."""
    p = os.path.join(ctx.dir, "reference.npz")
    if os.path.exists(p):
        return
    from src.unlearn import eval_model, load_model
    banner(f"[{ctx.exp}] đánh giá tham chiếu O, R, R2")
    ev = []
    for rid in ("O", "R", "R2"):
        m = load_model(os.path.join(ctx.v2_dir, "runs", rid, "model.pt"), ctx.device)
        e = eval_model(m, ctx)
        old = np.load(os.path.join(ctx.v2_dir, "runs", rid, "logits_F.npy"))
        diff = float(np.abs(old - e["logits_F"]).max())
        print(f"  {rid}: test acc {e['test_acc']:.4f}, retain acc {e['retain_acc']:.4f}; "
              f"|logits_F - logits_F của v2|max = {diff:.2e}")
        if diff > 5e-2:
            stop(f"[{ctx.exp}] logits tái tạo của {rid} lệch v2 ({diff:.3g}): trọng số, dữ liệu hoặc chuẩn hoá không khớp.")
        ev.append(e)
        del m
    np.savez(p, logits_F=np.stack([e["logits_F"] for e in ev]), test_loss=np.stack([e["test_loss"] for e in ev]),
             test_acc=np.array([e["test_acc"] for e in ev]), retain_acc=np.array([e["retain_acc"] for e in ev]))


def prepare(env, exp):
    ensure_selection(env, exp)
    ctx = env.exp(exp)
    ensure_reference(env, ctx)
    return ctx


# ============================================================================
# Siêu tham số
# ============================================================================
def load_frozen(root):
    p = os.path.join(root, "hparams_v3.json")
    if not os.path.exists(p):
        stop("Chưa có hparams_v3.json. Chạy stage 1 (pilot), chọn siêu tham số theo utility rồi "
             "`python run_v3.py --freeze [--p2-margin 0.10]` trước khi chạy stage 2.", 3)
    return json.load(open(p))


def freeze(root, p2_margin, force):
    cand = os.path.join(root, "hparams_candidate.json")
    if not os.path.exists(cand):
        stop("Chưa có hparams_candidate.json (chạy stage 1).", 3)
    hp = json.load(open(cand))
    miss = [m for m in C.V3_METHODS if m not in hp]
    if miss:
        stop(f"Chưa pilot cho {miss}.", 3)
    out = os.path.join(root, "hparams_v3.json")
    if os.path.exists(out) and not force:
        stop("hparams_v3.json đã tồn tại: siêu tham số chỉ được chỉnh một lần. Dùng --force chỉ khi cố ý.", 3)
    from src.train import get_commit
    json.dump(dict(hp=hp, p2_margin=p2_margin, commit=get_commit()), open(out, "w"), indent=1)
    print(f"đã chốt {out}\n  siêu tham số: {json.dumps(hp)}\n  biên P2: {p2_margin}")


# ============================================================================
# Một run unlearn
# ============================================================================
def seed_of(sid):
    return int(sid.rsplit("_k", 1)[1]) if "_k" in sid else 0


def execute(env, ctx, method, sid, hp, out_dir=None, mask=None):
    from src.train import get_commit
    from src.unlearn import run_unlearn
    d = out_dir or os.path.join(ctx.dir, method, sid)
    if os.path.exists(os.path.join(d, "DONE")):
        print(f"- [{ctx.exp}/{method}] {sid}: đã có DONE, bỏ qua")
        return
    mask = load_selection(ctx.dir)[sid] if mask is None else mask
    os.makedirs(d, exist_ok=True)
    banner(f"[{ctx.exp}/{method}] {sid}: |U|={int(mask.sum())} (F_test: {int((mask & (ctx.split.split == 1)).sum())})"
           + (" [SMOKE]" if env.smoke else ""))
    try:
        steps = C.V3_SMOKE_STEPS if env.smoke else None
        res = run_unlearn(method, hp, ctx, mask, seed_of(sid), steps=steps, every=1 if env.smoke else None)
        np.savez(os.path.join(d, "ckpts.npz"), **{k: res[k] for k in
                 ("steps", "test_acc", "retain_acc", "mia_sel", "mia_unsel", "logits_F", "loss")})
        json.dump(dict(method=method, strategy=sid, exp=ctx.exp, n_forget=int(mask.sum()), hp=hp,
                       seconds=res["seconds"], stop_reason=res["stop_reason"], n_ckpt=len(res["steps"]) - 1,
                       commit=get_commit(), smoke=env.smoke, extra=res["extra"]),
                  open(os.path.join(d, "log.json"), "w"), indent=1)
        open(os.path.join(d, "DONE"), "w").close()
    except Exception:
        open(os.path.join(d, "FAILED.txt"), "w").write(traceback.format_exc())
        print(f"run {sid} LỖI, xem {d}/FAILED.txt. Dừng và báo, không tự đổi thiết kế.")
        raise
    drop = (res["test_acc"][0] - res["test_acc"][-1]) * 100
    print(f"  xong {sid}: {len(res['steps']) - 1} checkpoint, dừng vì {res['stop_reason']}, "
          f"test acc giảm {drop:.2f} điểm, {res['seconds']:.0f}s", flush=True)
    if method not in env.method_secs and not env.smoke:
        env.method_secs[method] = res["seconds"]
        print_estimate(env, method)


def print_estimate(env, method):
    from src.evaluate_v3 import run_done
    left = lambda m: sum(1 for e in EXPS for s in sum(strategy_ids(env.extras), [])              # noqa: E731
                         if not run_done(env.root, e, m, s))
    known = sum(env.method_secs[m] * left(m) for m in env.method_secs)
    unknown = [m for m in C.V3_METHODS if m not in env.method_secs]
    rough = bool(unknown)
    if unknown:
        mean = float(np.mean(list(env.method_secs.values())))
        known += sum(mean * left(m) for m in unknown)
    h = known / 3600
    print(f"[ước lượng] run đầu tiên của {method} mất {env.method_secs[method]:.0f}s. Còn "
          f"{sum(left(m) for m in C.V3_METHODS)} run: ~{h:.2f} giờ GPU "
          f"({'thô: chưa đo ' + ', '.join(unknown) + '; ' if rough else ''}dùng thời gian run vừa đo). "
          f"Quota đang đặt {env.quota:.1f} giờ, 1 phiên ~{C.SESSION_LIMIT_HOURS:.0f} giờ -> "
          f"{'VƯỢT quota: giảm theo thứ tự trong mục 7 của spec (1 seed R_s, rồi chỉ dataset A), ghi rõ' if h > env.quota else 'trong quota'}.",
          flush=True)


# ============================================================================
# Stage
# ============================================================================
def pilot(env, methods, overrides):
    """Stage 1: pilot ALL từng phương pháp trên A. Chỉnh siêu tham số CHỈ theo utility, không theo KL."""
    from src.evaluate_v3 import ExpData, load_run  # noqa: F401
    from src.scores import kl_full
    ctx = prepare(env, "A")
    cand_p = os.path.join(env.root, "hparams_candidate.json")
    cand = json.load(open(cand_p)) if os.path.exists(cand_p) else {}
    mask = np.ones(C.V2_N_F, bool)
    ref = np.load(os.path.join(ctx.dir, "reference.npz"))
    R = ref["logits_F"][1].astype(np.float64)
    test = ctx.split.split == 1
    for m in methods:
        hp = {**C.V3_HP_DEFAULTS[m], **overrides.get(m, {})}
        tag = hashlib.md5(json.dumps(hp, sort_keys=True).encode()).hexdigest()[:8]
        d = os.path.join(ctx.dir, "pilot", f"{m}__{tag}")
        execute(env, ctx, m, "ALL", hp, out_dir=d, mask=mask)
        z = np.load(os.path.join(d, "ckpts.npz"))
        banner(f"pilot ALL {m} (siêu tham số {json.dumps(hp)}, thư mục {os.path.relpath(d, env.root)})")
        print("  Chỉnh CHỈ theo utility (tốc độ giảm retain acc, độ ổn định loss) và tiêu chí hội tụ của phương pháp; "
              "KL chỉ để kiểm tra giảm so với U = O.")
        print(f"  {'bước':>5} {'test acc':>9} {'giảm test':>10} {'retain acc':>11} {'giảm retain':>12} {'loss':>9} {'KL(R||U) F_test':>16}")
        for c in range(len(z["steps"])):
            kl = kl_full(R, z["logits_F"][c].astype(np.float64))[test].mean()
            print(f"  {int(z['steps'][c]):>5} {z['test_acc'][c]:>9.4f} {(z['test_acc'][0] - z['test_acc'][c]) * 100:>10.2f} "
                  f"{z['retain_acc'][c]:>11.4f} {(z['retain_acc'][0] - z['retain_acc'][c]) * 100:>12.2f} "
                  f"{z['loss'][c]:>9.4f} {kl:>16.4f}")
        cand[m] = hp
        json.dump(cand, open(cand_p, "w"), indent=1)
    print("\nĐã cập nhật hparams_candidate.json. Hài lòng thì chạy: python run_v3.py --freeze [--p2-margin 0.10]")


def run_cell(env, exp, method, hp, phases):
    from src.evaluate_v3 import cell_gate
    ctx = prepare(env, exp)
    p1, p2, ex = strategy_ids(env.extras)
    if 1 in phases:
        for sid in p1:
            execute(env, ctx, method, sid, hp)
        ok, msg = cell_gate(env.root, exp, method)
        print(("[cổng đạt] " if ok else "[cổng KHÔNG đạt] ") + msg)
        if not ok and not env.smoke:
            print("\nORACLE kém RAND (hoặc chưa đạt δ): dừng và báo, chưa chạy pha 2. Chỉ --force sau khi đã quyết định.")
            if not env.force:
                sys.exit(3)
    if 2 in phases:
        for sid in p2 + ex:
            execute(env, ctx, method, sid, hp)


STAGE_CELLS = {2: [("A", "neggrad", (1,))], 3: [("A", "neggrad", (2,))],
               4: [("A", "salun", (1, 2)), ("A", "scrub", (1, 2))],
               5: [("B", m, (1, 2)) for m in C.V3_METHODS]}


def run_stage(stage, env):
    if stage == 6:
        from src.evaluate_v3 import run_evaluation_v3
        run_evaluation_v3(env.root, smoke=env.smoke, extras=env.extras)
        return
    fr = load_frozen(env.root) if not env.smoke else dict(hp=C.V3_HP_DEFAULTS, p2_margin=C.V3_P2_MARGIN)
    if stage in (2, 3, 4, 5) and not env.smoke:
        gate = os.path.join(env.root, "A", "gate_ok_stage2.json")
        if stage >= 3 and not env.force and not os.path.exists(gate):
            stop("Chưa qua cổng ORACLE >= RAND của stage 2 (A, NegGrad). Chạy stage 2 trước.", 3)
    for exp, method, phases in STAGE_CELLS[stage]:
        banner(f"stage {stage}: {exp} / {method}, pha {list(phases)}")
        run_cell(env, exp, method, fr["hp"][method], phases)
        if stage == 2 and not env.smoke:
            open(os.path.join(env.root, "A", "gate_ok_stage2.json"), "w").write("{}")


def stage0(out, v2_dir, force, quota, extras):
    import tests_v3
    banner("stage 0a: tests")
    import torch
    tests_v3.run_all(device=torch.device("cpu") if C.DEV else None)
    banner("stage 0b: kiểm tra mục 1 trên output v2 thật")
    if os.path.isdir(os.path.join(v2_dir, "A")):
        check_inputs(v2_dir, smoke=False)
    else:
        print(f"(chưa có output v2 thật ở {v2_dir}: bỏ qua; stage 1-6 sẽ dừng nếu thiếu)")
    banner("stage 0c: smoke (vài bước, mô hình/dữ liệu smoke của v2), output riêng")
    v2s = os.path.join(os.path.dirname(v2_dir), "v2_smoke")
    if not os.path.isdir(os.path.join(v2s, "A")):
        stop(f"cần output smoke của v2 ở {v2s} (chạy `run_v2.py --stage 0` trước).")
    check_inputs(v2s, smoke=True)
    root = os.path.join(out, "v3_smoke")
    env = Env3(v2s, root, True, force, quota, extras)
    for exp in EXPS:
        for method in C.V3_METHODS:
            run_cell(env, exp, method, C.V3_HP_DEFAULTS[method], (1, 2))
    run_stage(6, env)
    tests_v3.check_outputs(root)
    banner("stage 0 xong: tất cả pass. KẾT QUẢ SMOKE KHÔNG DÙNG LÀM KẾT QUẢ.")


def resume_from(src, out):
    if not src:
        return
    base = os.path.join(src, "v3") if os.path.isdir(os.path.join(src, "v3")) else src
    n = 0
    for dp, dn, fn in os.walk(base):
        for f in fn:
            s = os.path.join(dp, f)
            d = os.path.join(out, "v3", os.path.relpath(s, base))
            if not os.path.exists(d):
                os.makedirs(os.path.dirname(d), exist_ok=True)
                shutil.copy2(s, d)
                n += 1
    print(f"resume-from {src}: đã copy {n} file")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", help="0..6, dải như 2-6, hoặc danh sách như 2,3,6")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--v2-dir", default="", help="thư mục output v2 (chứa A/ và B/); mặc định <out>/v2")
    ap.add_argument("--resume-from", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--freeze", action="store_true", help="chốt hparams_candidate.json và biên P2")
    ap.add_argument("--p2-margin", type=float, default=C.V3_P2_MARGIN)
    ap.add_argument("--methods", nargs="*", default=list(C.V3_METHODS), help="stage 1: phương pháp cần pilot")
    ap.add_argument("--hp", nargs="*", help="ghi đè siêu tham số cho pilot, ví dụ neggrad.lr=3e-4")
    ap.add_argument("--extras", action="store_true", help="thêm chiến lược phụ top-m (không thuộc 15 run chính)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gpu-quota-hours", type=float, default=C.DEFAULT_GPU_QUOTA_HOURS)
    a = ap.parse_args()
    out = a.out
    if C.DEV:
        print("!!! MU_DEV=1: dữ liệu giả, mạng hẹp, chỉ kiểm tra pipeline !!!")
        if os.path.basename(out.rstrip("/")) != "dev":
            out = os.path.join(out, "dev")
    v2_dir = a.v2_dir or os.path.join(out, "v2")
    root = os.path.join(out, "v3_smoke" if a.smoke else "v3")
    resume_from(a.resume_from, out)
    if a.freeze:
        freeze(os.path.join(out, "v3"), a.p2_margin, a.force)
        return
    if a.stage is None:
        raise SystemExit("cần --stage hoặc --freeze")
    stages = parse_stages(a.stage)
    print(f"SMOKE = {bool(a.smoke) or stages == [0]} (smoke chỉ để kiểm tra pipeline, không dùng làm kết quả)", flush=True)
    if stages == [0]:
        stage0(out, v2_dir, a.force, a.gpu_quota_hours, a.extras)
        return
    v2_use = os.path.join(os.path.dirname(v2_dir), "v2_smoke") if a.smoke else v2_dir
    if stages != [6]:
        check_inputs(v2_use, a.smoke)
    env = Env3(v2_use, root, a.smoke, a.force, a.gpu_quota_hours, a.extras, need_gpu=stages != [6])
    overrides = parse_hp(a.hp)
    for st in stages:
        if st == 1:
            pilot(env, a.methods, overrides)
        else:
            run_stage(st, env)


if __name__ == "__main__":
    main()
