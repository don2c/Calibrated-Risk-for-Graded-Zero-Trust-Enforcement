"""Train and evaluate HTTA (or one of its ablations) on one dataset and seed.

Writes <ds>_<tag>_s<seed>.{json,log,_pred.npz} and model checkpoints to $HTTA_RESULTS.
See scripts/ for the exact command lines behind every number in the paper.
"""
import argparse, json, time, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import config
from htta import *
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, matthews_corrcoef, confusion_matrix

ap = argparse.ArgumentParser()
ap.add_argument("--ds", default="ddos"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--W", type=int, default=16); ap.add_argument("--flat", action="store_true")
ap.add_argument("--nodecay", action="store_true"); ap.add_argument("--nowce", action="store_true")
ap.add_argument("--ep1", type=int, default=6); ap.add_argument("--ep2", type=int, default=6)
ap.add_argument("--d", type=int, default=32); ap.add_argument("--tag", default="full")
ap.add_argument("--normal_train", type=int, default=200000)
ap.add_argument("--reuse_enc", default="", help="tag of a finished run whose Level-1 encoder is reused, e.g. full or ple")
ap.add_argument("--ple", type=int, default=0)
a = ap.parse_args()

OUT = config.RESULTS
logf = open(f"{OUT}/{a.ds}_{a.tag}_s{a.seed}.log", "w")
def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()

D = np.load(os.path.join(config.DATA, f"{a.ds}.npz")); meta = json.load(open(os.path.join(config.DATA, f"{a.ds}_meta.json")))
Xn, Xc, y, split, ctx = D["X"], D["C"], D["y"], D["split"], D["ctx"]
K = len(meta["classes"]); rng = np.random.default_rng(a.seed)

def anchors(s, cap):
    idx = np.where(split == s)[0]
    if cap is None: return idx
    att, nor = idx[y[idx] != 0], idx[y[idx] == 0]
    if len(nor) > cap: nor = rng.choice(nor, cap, replace=False)
    return np.sort(np.concatenate([att, nor]))

cap_tr = a.normal_train if a.ds == "unsw" else None
tr, va, te = anchors(0, cap_tr), anchors(1, 60000 if a.ds == "unsw" else None), anchors(2, None)
log(f"{a} train={len(tr)} val={len(va)} test={len(te)}")

t0 = time.time()
bins = None
if a.ple:
    qs = np.linspace(0, 1, a.ple + 1)
    E_ = []
    for f in range(Xn.shape[1]):
        e = np.quantile(Xn[tr, f], qs); e = np.maximum.accumulate(e + np.arange(len(e)) * 1e-4); E_.append(e)
    bins = np.stack(E_, 0)
enc = FlowEncoder(Xn.shape[1], meta["card"], assign_groups(meta["num"]), K, d=a.d, hier=not a.flat, bins=bins)
if a.reuse_enc:
    a.reuse_enc = os.path.join(OUT, f"{a.ds}_{a.reuse_enc}_s{a.seed}_enc.pt")
    if not os.path.exists(a.reuse_enc): sys.exit(f"missing encoder {a.reuse_enc}: run that configuration first")
if a.reuse_enc:
    enc.load_state_dict(torch.load(a.reuse_enc)); h1 = []; log("reused encoder " + os.path.basename(a.reuse_enc))
else:
    h1 = train_flow(enc, Xn, Xc, y, tr, va, K, epochs=a.ep1, seed=a.seed, log=log, wce=not a.nowce)
    torch.save(enc.state_dict(), f"{OUT}/{a.ds}_{a.tag}_s{a.seed}_enc.pt")
t1 = time.time()
need = np.unique(np.concatenate([ctx[np.concatenate([tr, va, te])][:, -32:].ravel()]))
need = need[need >= 0]
cache = (a.reuse_enc or f"{OUT}/{a.ds}_{a.tag}_s{a.seed}_enc.pt") + ".E.npy"
if a.reuse_enc and os.path.exists(cache):
    E = np.load(cache); t_embed = float(open(cache + ".t").read())
else:
    E = np.zeros((len(Xn), enc.d), dtype=np.float32)
    E[need] = embed_all(enc, Xn[need], Xc[need]); t_embed = time.time() - t1
    t_embed = t_embed / len(need) * len(E)  # report per-flow cost scaled to all flows
    np.save(cache, E); open(cache + ".t", "w").write(str(t_embed))
log(f"embedded {len(need)} needed flows; scaled full-pass time {t_embed:.1f}s")

if a.W == 1:
    # flow-level only
    P_va = predict_flow(enc, Xn, Xc, va); P_te = predict_flow(enc, Xn, Xc, te); h2 = []; T = 1.0; th = None
else:
    th = TemporalHead(a.d, K, decay=not a.nodecay, W=a.W)
    h2 = train_temporal(th, E, ctx, y, tr, va, K, a.W, epochs=a.ep2, seed=a.seed, log=log, wce=not a.nowce)
    T = fit_temperature(logits_temporal(th, E, ctx, va, a.W), y[va])
    t2 = time.time(); P_te = predict_temporal(th, E, ctx, te, a.W, T=T); t_inf = time.time() - t2
    torch.save(th.state_dict(), f"{OUT}/{a.ds}_{a.tag}_s{a.seed}_th.pt")
    P_va = predict_temporal(th, E, ctx, va, a.W, T=T)
train_time = time.time() - t0

yt = y[te]; yp = P_te.argmax(1)
risk = 1 - P_te[:, 0]; yb = (yt != 0).astype(int); ybp = (yp != 0).astype(int)
cm = confusion_matrix(yb, ybp)
res = dict(val_macro_f1=f1_score(y[va], P_va.argmax(1), average="macro"), ple=a.ple, d=a.d, ep1=a.ep1, ds=a.ds, tag=a.tag, seed=a.seed, W=a.W, flat=a.flat, nodecay=a.nodecay, nowce=a.nowce, T=T,
           n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(te)),
           n_numeric=int(Xn.shape[1]), n_categorical=int(Xc.shape[1]), classes=meta["classes"],
           acc=accuracy_score(yt, yp), macro_f1=f1_score(yt, yp, average="macro"),
           macro_p=precision_score(yt, yp, average="macro", zero_division=0), macro_r=recall_score(yt, yp, average="macro"),
           weighted_f1=f1_score(yt, yp, average="weighted"), mcc=matthews_corrcoef(yt, yp),
           bin_acc=accuracy_score(yb, ybp), dr=recall_score(yb, ybp), fpr=cm[0, 1] / cm[0].sum(),
           bin_f1=f1_score(yb, ybp), auc=roc_auc_score(yb, risk),
           per_class_f1=f1_score(yt, yp, average=None).tolist(), train_time=train_time,
           n_params=sum(p.numel() for p in enc.parameters()) + (sum(p.numel() for p in th.parameters()) if th else 0),
           hist1=h1, hist2=h2)
if a.W > 1: res["infer_ms_per_1k"] = (t_embed / len(E) * 1000 + t_inf / len(te)) * 1000
log(json.dumps({k: v for k, v in res.items() if k not in ("hist1", "hist2")}))
json.dump(res, open(f"{OUT}/{a.ds}_{a.tag}_s{a.seed}.json", "w"))
np.savez_compressed(
    f"{OUT}/{a.ds}_{a.tag}_s{a.seed}_pred.npz",
    P=P_te.astype(np.float16), te=te, y=yt, yhat=yp,
)
