"""Baselines: LR, RF, XGBoost, MLP (single flows) and CNN-BiLSTM (same W=16 destination windows as HTTA)."""
import argparse, json, time, os, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, math
sys.path.insert(0, os.path.dirname(__file__))
import config
from htta import class_weights
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, matthews_corrcoef, confusion_matrix
import xgboost as xgb
torch.set_num_threads(int(os.environ.get("HTTA_THREADS", "2")))

ap = argparse.ArgumentParser(); ap.add_argument("--ds", default="ddos"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--only", default="")
a = ap.parse_args()
OUT = config.RESULTS
D = np.load(os.path.join(config.DATA, f"{a.ds}.npz")); meta = json.load(open(os.path.join(config.DATA, f"{a.ds}_meta.json")))
Xn, Xc, y, split, ctx = D["X"], D["C"], D["y"], D["split"], D["ctx"]
K = len(meta["classes"]); rng = np.random.default_rng(a.seed)
def anchors(s, cap):
    idx = np.where(split == s)[0]
    if cap is None: return idx
    att, nor = idx[y[idx] != 0], idx[y[idx] == 0]
    if len(nor) > cap: nor = rng.choice(nor, cap, replace=False)
    return np.sort(np.concatenate([att, nor]))
tr, va, te = anchors(0, 200000 if a.ds == "unsw" else None), anchors(1, 60000 if a.ds == "unsw" else None), anchors(2, None)
X = np.concatenate([Xn, Xc.astype(np.float32)], 1)

def metrics(name, P, t):
    yt = y[te]; yp = P.argmax(1); yb = (yt != 0).astype(int); ybp = (yp != 0).astype(int); cm = confusion_matrix(yb, ybp)
    r = dict(ds=a.ds, tag=name, seed=a.seed, acc=accuracy_score(yt, yp), macro_f1=f1_score(yt, yp, average="macro"),
             macro_p=precision_score(yt, yp, average="macro", zero_division=0), macro_r=recall_score(yt, yp, average="macro"),
             weighted_f1=f1_score(yt, yp, average="weighted"), mcc=matthews_corrcoef(yt, yp), bin_acc=accuracy_score(yb, ybp),
             dr=recall_score(yb, ybp), fpr=cm[0, 1] / cm[0].sum(), bin_f1=f1_score(yb, ybp), auc=roc_auc_score(yb, 1 - P[:, 0]),
             per_class_f1=f1_score(yt, yp, average=None).tolist(), train_time=t)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "per_class_f1"}), flush=True)
    json.dump(r, open(f"{OUT}/{a.ds}_{name}_s{a.seed}.json", "w"))
    np.savez_compressed(
        f"{OUT}/{a.ds}_{name}_s{a.seed}_pred.npz",
        P=P.astype(np.float16), te=te, y=yt, yhat=yp,
    )


def aligned_proba(model, Xeval):
    """Map scikit-learn probability columns back to the dataset label space.

    Estimators omit classes that are absent from the training split.  This occurs
    in the cross-day experiment, where Portmap is intentionally unseen.  Treating
    the resulting seven columns as labels 0..6 shifts every class after Portmap.
    """
    raw = model.predict_proba(Xeval)
    out = np.zeros((len(Xeval), K), dtype=raw.dtype)
    out[:, np.asarray(model.classes_, dtype=np.int64)] = raw
    return out

sw = class_weights(y[tr], K).numpy()[y[tr]]
todo = a.only.split(",") if a.only else ["LR", "RF", "XGB", "MLP", "CNNBiLSTM"]

if "LR" in todo:
    t = time.time(); m = LogisticRegression(max_iter=300, C=1.0).fit(X[tr], y[tr], sample_weight=sw); metrics("LR", aligned_proba(m, X[te]), time.time() - t)
if "RF" in todo:
    t = time.time(); m = RandomForestClassifier(150, n_jobs=2, random_state=a.seed, min_samples_leaf=2, class_weight="balanced_subsample").fit(X[tr], y[tr])
    metrics("RF", aligned_proba(m, X[te]), time.time() - t)
if "XGB" in todo:
    t = time.time(); m = xgb.XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=a.seed, early_stopping_rounds=30)
    present = np.unique(y[tr]); remap = -np.ones(K, dtype=int); remap[present] = np.arange(len(present))
    m.fit(X[tr], remap[y[tr]], sample_weight=sw, eval_set=[(X[va], remap[y[va]])], verbose=False)
    Pp = np.zeros((len(te), K)); Pp[:, present] = m.predict_proba(X[te]); metrics("XGB", Pp, time.time() - t)

def torch_fit(model, getb, epochs=6, bs=1024, lr=2e-3):
    torch.manual_seed(a.seed); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(len(tr) / bs), pct_start=0.15)
    cw = class_weights(y[tr], K)
    for ep in range(epochs):
        model.train(); p = rng.permutation(tr)
        for i in range(0, len(p), bs):
            b = p[i:i + bs]; loss = F.cross_entropy(model(getb(b)), torch.from_numpy(y[b]), weight=cw, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(te), 8192): out.append(model(getb(te[i:i + 8192])).softmax(-1).numpy())
    return np.concatenate(out)

if "MLP" in todo:
    t = time.time(); m = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, K))
    metrics("MLP", torch_fit(m, lambda b: torch.from_numpy(X[b])), time.time() - t)

class CNNBiLSTM(nn.Module):
    def __init__(s, f, k):
        super().__init__(); s.c = nn.Sequential(nn.Conv1d(f, 64, 3, padding=1), nn.ReLU()); s.l = nn.LSTM(64, 64, batch_first=True, bidirectional=True); s.o = nn.Linear(128, k)
    def forward(s, x):
        h = s.c(x.transpose(1, 2)).transpose(1, 2); o, _ = s.l(h); return s.o(o[:, -1])
if "CNNBiLSTM" in todo:
    W = 16
    def gw(b):
        c = ctx[b, -W:]; z = X[np.where(c < 0, 0, c)]; z[c < 0] = 0; return torch.from_numpy(z)
    t = time.time(); metrics("CNNBiLSTM", torch_fit(CNNBiLSTM(X.shape[1], K), gw, epochs=5), time.time() - t)
