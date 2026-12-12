"""Seed statistics, bootstrap CIs and McNemar tests from saved predictions."""
import json, glob, os, numpy as np, sys
sys.path.insert(0, os.path.dirname(__file__))
import config, predio
from scipy.stats import chi2
from sklearn.metrics import f1_score
R = config.RESULTS
quiet = "--quiet" in sys.argv
out = {}
for ds in ["unsw", "ddos", "ddosx"]:
    main = predio.load(f"{ds}_ple_s0_pred.npz", ds)
    if main is None: continue
    seeds = sorted(glob.glob(f"{R}/{ds}_ple_s*.json"))
    if not seeds: continue
    rs = [json.load(open(f)) for f in seeds]
    agg = {k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))) for k in ["acc", "macro_f1", "macro_p", "macro_r", "weighted_f1", "mcc", "dr", "fpr", "auc"]}
    agg["n_seeds"] = len(rs)
    te, pa, yt = main
    rng = np.random.default_rng(0); bs = []
    for _ in range(300):
        i = rng.integers(0, len(te), len(te)); bs.append(f1_score(yt[i], pa[i], average="macro"))
    agg["macro_f1_ci95"] = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    mc = {}
    for b in ["XGB", "CNNBiLSTM", "RF", "flatW1", "pleW1"]:
        B = predio.load(f"{ds}_{b}_s0_pred.npz", ds)
        if B is None: continue
        teb, pb, ytb = B
        if not np.array_equal(te, teb) or not np.array_equal(yt, ytb):
            raise ValueError(f"prediction alignment mismatch: {ds}_ple_s0 vs {ds}_{b}_s0")
        ca, cb = pa == yt, pb == yt
        n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        stat = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1)
        mc[b] = dict(htta_only=n01, base_only=n10, chi2=float(stat), p=float(chi2.sf(stat, 1)))
    agg["mcnemar"] = mc
    out[ds] = agg
    if not quiet:
        print(ds, json.dumps(agg, indent=0)[:1500])
json.dump(out, open(f"{R}/stats.json", "w"), indent=1)
