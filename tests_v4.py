"""v4.1 tests. CPU-only design tests; optional CUDA/torch loop test (no scientific results)."""
import unittest
import importlib.util
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from src import v4_core as v


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.y=np.repeat(np.arange(100),500)
        self.noisy=self.y.copy(); self.noisy[::3]=(self.noisy[::3]+1)%100

    def test_splits(self):
        for exp,labels in (("A",self.y),("B",self.noisy)):
            s=v.make_split(self.y,labels,exp)
            self.assertEqual(len(s["D_all_ids"]),47500)
            self.assertEqual(len(s["D_r_ids"]),47000)
            np.testing.assert_array_equal(np.bincount(labels[s["V"]]),25)
            for k in v.KAPPAS:
                for seed in v.SEEDS:
                    S,H=v.proxy_split(s,k*500,seed)
                    self.assertEqual(len(S),k*500)
                    np.testing.assert_array_equal(np.bincount(labels[H]),50)
                    np.testing.assert_array_equal(np.bincount(labels[S]),k*5)
                    S2,H2=v.proxy_split(s,k*500,seed,1)
                    np.testing.assert_equal(S,S2)
                    self.assertFalse(np.array_equal(H,H2))

    def test_imbalanced_proxy_reserves_H(self):
        labels = np.repeat(np.arange(100), 500)
        # Mimic CIFAR-100N after V/F: class 45 has 193 available images.
        keep = np.ones(len(labels), dtype=bool)
        keep[np.flatnonzero(labels == 45)[193:]] = False
        dr = np.flatnonzero(keep)
        split = {"train_label": labels, "D_r_ids": dr,
                 "F_ids": np.array([], dtype=int), "V": np.array([], dtype=int)}
        for seed in v.SEEDS:
            S, H = v.proxy_split(split, 20000, seed)
            self.assertEqual(len(S), 20000)
            self.assertEqual(len(H), 5000)
            self.assertEqual(np.sum(labels[S] == 45), 143)
            np.testing.assert_array_equal(np.bincount(labels[H], minlength=100), 50)
            self.assertEqual(len(np.intersect1d(S, H)), 0)
            S2, H2 = v.proxy_split(split, 20000, seed)
            np.testing.assert_array_equal(S, S2)
            np.testing.assert_array_equal(H, H2)

    def test_impossible_reservation_fails(self):
        labels = np.repeat(np.arange(100), 60)
        split = {"train_label": labels, "D_r_ids": np.arange(len(labels)),
                 "F_ids": np.array([], dtype=int), "V": np.array([], dtype=int)}
        with self.assertRaisesRegex(ValueError, "capacity"):
            v.proxy_split(split, 1001, 0)

    def test_threshold(self):
        z=np.array([[4.,0.],[0.,5.],[.2,.3],[.6,.3],[0.,1.]])
        y=np.zeros(5,dtype=int)
        m=v.select(z,y,1.,2)
        np.testing.assert_array_equal(m,[0,1,0,0,1])
        self.assertEqual(v.select(z,y,1.,None).sum(),3)
        self.assertFalse(v.select(z,y,1.,1)[0])
        masks=v.masks(z,y,1.,np.array([.99,.1,.2,.5,.3]),0)
        self.assertEqual(masks["sel"].sum(),masks["RAND"].sum())
        self.assertEqual(masks["sel"].sum(),masks["conf_O"].sum())
        self.assertFalse(masks["conf_O"][0])

    def test_targets_reenter_and_exempt(self):
        po=np.array([.9,.4,.8]); prs=np.array([.2,.7,.3])
        tau,ex=v.targets(po,prs,.5)
        np.testing.assert_allclose(tau,[.55,.55,.55])
        np.testing.assert_array_equal(v.active_mask(np.array([.5,.8,.8]),tau,ex,[1,1,1],initial=True),[0,0,1])
        np.testing.assert_array_equal(v.active_mask(np.array([.6,.8,.5]),tau,ex,[1,1,1]),[1,1,0])
        with self.assertRaises(ValueError):v.targets(po,prs,2)

    def test_auc_and_boot(self):
        a=np.array([[.9,.8,.2,.1],[.8,.7,.2,.1],[.7,.6,.2,.1]])
        b=1-a; y=np.array([1,1,0,0],bool)
        self.assertEqual(v.auc(a[0],y),1)
        self.assertEqual(v.ap(a[0],y),1)
        self.assertEqual(v.paired_ci(a,b,v.auc,y,n_boot=100)["diff"],1)

    def test_temperature(self):
        z=np.array([[4.,0.],[4.,0.],[0.,4.],[0.,4.]])
        y=np.array([0,1,1,0])
        T=v.temperature(z,y); self.assertGreater(T,1)
        np.testing.assert_array_equal(z.argmax(1),(z/T).argmax(1))

    def test_plan(self):
        jobs=list(v.plan())
        self.assertEqual(len(jobs),414)
        for exp in v.DATASETS:
            for method in v.METHODS:
                cell=[x for x in jobs if x["exp"]==exp and x["method"]==method]
                self.assertEqual(sum(x["mode"]=="operational" for x in cell),48)
                self.assertEqual(sum(x["mode"]=="sweep" for x in cell),9)
                self.assertEqual(sum(x["mode"]=="static" for x in cell),12)

    def test_artifact_integrity(self):
        from run_v4 import mark,done,Stop
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); (d/"test.txt").write_text("test")
            mark(d); self.assertTrue(done(d))
            (d/"test.txt").write_text("other")
            with self.assertRaises(Stop): done(d)

    def test_migration_verifies_old_proxy_splits(self):
        from run_v4 import save_np, write, mark, digest, migrate_proxy_fix, Stop
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            y=np.repeat(np.arange(100),500)
            for exp in ("A", "B"):
                root=out/exp
                root.mkdir()
                split=v.make_split(y,y,"A")
                save_np(root/"split.npz",**split)
                ref=root/"ref"
                ref.mkdir()
                (ref/"model.pt").write_bytes(b"reference")
                mark(ref)
                write(root/"prep_manifest.json",{"split.npz":digest(root/"split.npz"),
                                                   "ref/DONE":digest(ref/"DONE")})
                d=root/"rs"/"oc50_k20_s0_h0"
                S,H=v.proxy_split(split,10000,0)
                save_np(d/"scores.npz",S=S,H=H)
                mark(d)
            old={"version":"4.1","commit":"1cb42e79b5178185d9dea0db85e786b2e7ab9168","dev":False}
            new={"version":"4.1","commit":"new","dev":False}
            migrate_proxy_fix(out,old,new)
            self.assertTrue((out/"migration_proxy_fix.json").exists())
            d=out/"B"/"rs"/"oc50_k20_s0_h0"
            a=np.load(d/"scores.npz")
            S=a["S"].copy(); H=a["H"].copy(); a.close()
            S[0]=H[0]
            save_np(d/"scores.npz",S=S,H=H)
            mark(d)
            with self.assertRaisesRegex(Stop,"proxy split changed"):
                migrate_proxy_fix(out,old,new)

    def test_report_partial_fixture(self):
        from run_v4 import save_np,write,mark,run_id
        from src.report_v4 import report
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); root=out/"A"; root.mkdir()
            g=np.random.default_rng(8); n=24
            y=np.arange(n)%3
            z=g.normal(size=(3,n,3)); mt=g.normal(size=(3,12,3)); mr=g.normal(size=(3,12,3))
            save_np(root/"reference.npz",logits_F=z,logits_mia_test=mt,logits_mia_retain=mr,
                    test_acc=np.array([.6,.5,.5]),retain_acc=np.array([.9,.8,.8]))
            save_np(root/"split.npz",F_ids=np.arange(n),train_label=y,y_clean=y,split=np.arange(n)%2)
            save_np(root/"need.npz",need=np.arange(n)%3==0)
            np.save(root/"mia_test_labels.npy",np.arange(12)%3)
            p=next(v.plan()); d=root/p["method"]/run_id(p)
            save_np(d/"curve.npz",steps=[0,1],train_seconds_cum=[0.,.1],selected=np.ones(n,bool),
                    logits_F=z[:2],logits_mia_test=mt[:2],logits_mia_retain=mr[:2],
                    test_acc=[.6,.5],retain_acc=[.9,.8],tune_test_acc=[.7,.68])
            write(d/"log.json",dict(**p,actual_steps=1,accepted_steps=1,stop_reason="target",
                rs_train_seconds=1.,rs_train_seconds_same_gpu_est=1.,calibration_seconds=.1,score_seconds=.1,
                seconds=.1,p_check_seconds=.1,v_check_seconds=.1,retrain_ref_seconds=10.,cost_ratio=.15,
                selected_count=n,T_O=1.,T_s=1.,T_star=5,T_max=10,gpu="fixture",hp={},tuning_flags=[]))
            mark(d); report(out)
            import json
            sm=json.loads((out/"summary_v4.json").read_text())
            self.assertEqual(sm["complete_runs"],1)
            self.assertIsNone(sm["P4"])


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class TorchLoopTests(unittest.TestCase):
    def test_modes_and_methods(self):
        import torch
        from unittest.mock import patch
        from src.unlearn_v4 import run_v4
        from src.data import predict
        from src import config as C
        dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(12)
        x=torch.randn(60,4,device=dev); y=torch.arange(60,device=dev)%100
        model=torch.nn.Linear(4,100).to(dev)
        state={k:w.clone() for k,w in model.state_dict().items()}
        def load(*args):
            m=torch.nn.Linear(4,100).to(dev); m.load_state_dict(state); return m
        data=SimpleNamespace(X=x,F_ids=torch.arange(8,device=dev),train_label=y,num_classes=100,
                            train_input=lambda ids,gen:x[ids],eval_input=lambda xx:xx)
        ctx=SimpleNamespace(data=data,device=dev,O_path="unused",V_ids_t=torch.arange(8,20,device=dev),
                           retain_ids_t=torch.arange(20,60,device=dev))
        def ev(m):
            z=predict(m,data,x[:8]); return dict(finite=bool(np.isfinite(z).all()),logits_F=z)
        with patch("src.unlearn_v4.load_model",side_effect=load):
            for method in v.METHODS:
                hp=dict(C.V3_HPARAMS[method]); hp["forget_bs"]=4; hp["retain_bs"]=8
                mask=np.ones(8,bool)
                static=run_v4(method,hp,ctx,mask,0,2,ev)
                self.assertEqual(static["actual_steps"],2)
                self.assertEqual(static["accepted_steps"],2)
                z=ev(load())["logits_F"]
                po=v.label_p(z,np.arange(8)); tau,ex=v.targets(po,np.ones(8),.5)
                op=run_v4(method,hp,ctx,mask,0,2,ev,tau,ex)
                self.assertEqual(op["stop_reason"],"target")
                self.assertEqual(op["accepted_steps"],0)
                # Active branch, with impossible near-zero targets, must run or hit the brake.
                op=run_v4(method,hp,ctx,mask,0,2,ev,np.zeros(8),np.zeros(8,bool))
                self.assertIn(op["stop_reason"],("budget","brake","target"))
                self.assertGreaterEqual(op["actual_steps"],1)


if __name__=="__main__": unittest.main()

