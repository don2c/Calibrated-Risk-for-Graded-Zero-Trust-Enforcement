"""Robustness of HTTA (PLE, seed 0) and XGBoost on UNSW-NB15 test flows under feature noise and missing feature groups."""
import json, sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import config
from htta import *
from sklearn.metrics import f1_score
import xgboost as xgb
R = config.RESULTS; ds = sys.argv[1] if len(sys.argv) > 1 else "unsw"
D = np.load(os.path.join(config.DATA, f"{ds}.npz")); meta = json.load(open(os.path.join(config.DATA, f"{ds}_meta.json")))
Xn, Xc, y, split, ctx = D["X"], D["C"], D["y"], D["split"], D["ctx"]; K = len(meta["classes"]); W = 16
rng = np.random.default_rng(0)
def anchors(s, cap):
    idx = np.where(split == s)[0]
    if cap is None: return idx
    att, nor = idx[y[idx] != 0], idx[y[idx] == 0]
    if len(nor) > cap: nor = rng.choice(nor, cap, replace=False)
    return np.sort(np.concatenate([att, nor]))
cap = ds == "unsw"
tr, va, te = anchors(0, 200000 if cap else None), anchors(1, 60000 if cap else None), anchors(2, None)
groups = assign_groups(meta["num"])
qs = np.linspace(0, 1, 17); bins = np.stack([np.maximum.accumulate(np.quantile(Xn[tr, f], qs) + np.arange(17) * 1e-4) for f in range(Xn.shape[1])])
enc = FlowEncoder(Xn.shape[1], meta["card"], groups, K, bins=bins); enc.load_state_dict(torch.load(f"{R}/{ds}_ple_s0_enc.pt")); enc.eval()
th = TemporalHead(32, K, W=W); th.load_state_dict(torch.load(f"{R}/{ds}_ple_s0_th.pt")); th.eval()
T = json.load(open(f"{R}/{ds}_ple_s0.json"))["T"]
need = np.unique(ctx[te][:, -W:].ravel()); need = need[need >= 0]
X = np.concatenate([Xn, Xc.astype(np.float32)], 1)
cw = class_weights(y[tr], K).numpy()[y[tr]]
gb = xgb.XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=0, early_stopping_rounds=30)
gb.fit(X[tr], y[tr], sample_weight=cw, eval_set=[(X[va], y[va])], verbose=False)
out = json.load(open(f"{R}/robust_{ds}.json")) if os.path.exists(f"{R}/robust_{ds}.json") else {}
settings = [("clean", None)] + [(f"noise{s}", ("noise", s)) for s in (0.1, 0.3, 0.5)] + [(f"drop_{n}", ("drop", g)) for g, n in enumerate(["volume", "timing", "protocol", "context"])]
for name, st in settings:
    if name in out: continue
    Xp = Xn.copy()
    if st and st[0] == "noise":
        r2 = np.random.default_rng(1); Xp[need] = Xp[need] + st[1] * r2.standard_normal(Xp[need].shape).astype(np.float32)
    if st and st[0] == "drop":
        cols = np.where(groups == st[1])[0]; Xp[np.ix_(need, cols)] = 0
    E = np.zeros((len(Xp), 32), dtype=np.float32); E[need] = embed_all(enc, Xp[need], Xc[need])
    P = predict_temporal(th, E, ctx, te, W, T=T)
    Xg = np.concatenate([Xp, Xc.astype(np.float32)], 1)
    Pg = gb.predict_proba(Xg[te])
    out[name] = dict(htta=f1_score(y[te], P.argmax(1), average="macro"), xgb=f1_score(y[te], Pg.argmax(1), average="macro"))
    print(name, {k: round(v, 4) for k, v in out[name].items()}, flush=True)
    json.dump(out, open(f"{R}/robust_{ds}.json", "w"), indent=1)
json.dump(out, open(f"{R}/robust_{ds}.json", "w"), indent=1)
