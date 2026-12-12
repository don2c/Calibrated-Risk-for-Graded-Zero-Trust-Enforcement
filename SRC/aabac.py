"""Adaptive ABAC policy decision point (A-ABAC) replayed over the time-ordered test stream.
Decisions: 0=Permit (L3 scoped grant), 1=Restrict (L2 step-up/throttle), 2=Deny (L1 micro-segment drop)."""
import numpy as np, json, sys, time, os
sys.path.insert(0, os.path.dirname(__file__))
import config

HIGH = {21, 22, 23, 25, 53, 88, 111, 123, 135, 137, 138, 139, 161, 389, 445, 636, 1433, 1434, 3306, 3389, 5432}

def criticality(dport):
    c = np.zeros(len(dport)); c[(dport >= 0) & (dport < 1024)] = 0.5
    c[np.isin(dport, list(HIGH))] = 1.0
    return c

DEFAULT = dict(w=(0.55, 0.25, 0.10, 0.10), th_r=0.35, th_d=0.60, bc=0.05, be=0.10, tau0=0.5, a_dn=0.30, a_up=0.01, aE=0.001)

def replay(P, src, c, mode="full", delta=0.0, cfg=DEFAULT):
    n, K = P.shape
    r = 1 - P[:, 0].astype(np.float64)
    u = -(P * np.log(np.clip(P, 1e-9, 1))).sum(1) / np.log(K)
    dec = np.zeros(n, dtype=np.int8)
    if mode == "argmax":
        dec[P.argmax(1) != 0] = 2; return dec, 0.0
    if mode == "static":
        dec[r >= cfg["th_r"] + delta] = 1; dec[r >= cfg["th_d"] + delta] = 2; return dec, 0.0
    w = np.array(cfg["w"], dtype=float)
    if mode == "notrust": w[1] = 0; w = w / w.sum()
    tau = {}; E = 0.0; t0 = time.perf_counter()
    for i in range(n):
        s = src[i]; ts = tau.get(s, cfg["tau0"])
        R = w[0] * r[i] + w[1] * (1 - ts) + w[2] * u[i] + w[3] * c[i]
        adj = cfg["bc"] * c[i] + cfg["be"] * E - delta
        if R >= cfg["th_d"] - adj: dec[i] = 2
        elif R >= cfg["th_r"] - adj: dec[i] = 1
        g = 1 - r[i]
        ts += (cfg["a_dn"] if g < ts else cfg["a_up"]) * (g - ts)
        tau[s] = ts
        E += cfg["aE"] * (float(r[i] > 0.5) - E)
    lat = (time.perf_counter() - t0) / n * 1e6
    return dec, lat

def metrics(dec, y, src):
    m, b = y != 0, y == 0
    out = dict(ACR=float((dec[m] >= 1).mean()), ADR=float((dec[m] == 2).mean()),
               BFR=float((dec[b] >= 1).mean()), BDR=float((dec[b] == 2).mean()))
    # requests a malicious source issues before its first Deny
    ttc = []
    for s in np.unique(src[m]):
        idx = np.where((src == s) & m)[0]
        dd = np.where(dec[idx] == 2)[0]
        ttc.append(dd[0] if len(dd) else len(idx))
    out["MTTC_median"] = float(np.median(ttc)); out["n_mal_src"] = int(len(ttc))
    return out

if __name__ == "__main__":
    ds, tag = sys.argv[1], sys.argv[2]
    D = np.load(os.path.join(config.DATA, f"{ds}.npz")); A = np.load(os.path.join(config.DATA, f"{ds}_aux.npz"), allow_pickle=True)
    R = np.load(os.path.join(config.RESULTS, f"{ds}_{tag}_s0_pred.npz")); P, te = R["P"].astype(np.float64), R["te"]
    y = D["y"][te]; src = A["src"][te]; c = criticality(A["dport"][te])
    res = {}
    for mode in ["argmax", "static", "notrust", "full"]:
        dec, lat = replay(P, src, c, mode)
        res[mode] = metrics(dec, y, src); res[mode]["lat_us"] = lat
        print(ds, tag, mode, json.dumps({k: round(v, 4) for k, v in res[mode].items()}), flush=True)
    sweep = {}
    for mode in ["static", "notrust", "full"]:
        sweep[mode] = []
        for dl in np.linspace(-0.25, 0.45, 15):
            dec, _ = replay(P, src, c, mode, delta=dl); mm = metrics(dec, y, src); sweep[mode].append((float(dl), mm["ACR"], mm["BFR"], mm["ADR"], mm["BDR"]))
    res["sweep"] = sweep
    json.dump(res, open(os.path.join(config.RESULTS, f"aabac_{ds}_{tag}.json"), "w"), indent=1)
