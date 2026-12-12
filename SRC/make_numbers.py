"""Write figures/numbers.tex: one LaTeX macro per number reported in the paper, read from the result files."""
"""Write paper/numbers.tex with \\newcommand macros for every reported number (all from result JSON files)."""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import config
R = config.RESULTS; out = []
NUMS = os.path.join(config.FIGURES, "numbers.tex")
def J(ds, tag, s=0):
    f = f"{R}/{ds}_{tag}_s{s}.json"
    return json.load(open(f)) if os.path.exists(f) else None
def cmd(name, val): out.append(f"\\newcommand{{\\{name}}}{{{val}}}")
def pct(x, nd=2): return f"{100*x:.{nd}f}"
L = {"unsw": "U", "ddos": "D", "ddosx": "X"}
MAIN = {"unsw": "ple", "ddos": "ple", "ddosx": "ple"}
metrics = ["acc", "macro_p", "macro_r", "macro_f1", "weighted_f1", "mcc", "dr", "fpr", "auc"]
abbrev = {"acc": "Acc", "macro_p": "MP", "macro_r": "MR", "macro_f1": "MF", "weighted_f1": "WF", "mcc": "MCC", "dr": "DR", "fpr": "FPR", "auc": "AUC"}
for ds, l in L.items():
    seeds = [J(ds, MAIN[ds], s) for s in range(3)]; seeds = [s for s in seeds if s]
    if not seeds: continue
    cmd(f"nseeds{l}", len(seeds))
    for m in metrics:
        v = np.array([s[m] for s in seeds])
        cmd(f"H{l}{abbrev[m]}", pct(v.mean()) if m != "mcc" else f"{v.mean():.4f}")
        cmd(f"H{l}{abbrev[m]}sd", pct(v.std()) if m != "mcc" else f"{v.std():.4f}")
    for tag, nm in [("LR", "LR"), ("RF", "RF"), ("XGB", "XGB"), ("MLP", "MLP"), ("CNNBiLSTM", "CNN"), ("flatW1", "FLAT"), ("full", "LIN"), ("W1", "LINWone"), ("pleW1", "PLEWone"), ("flat", "FLATW"), ("nodecay", "NODECAY"), ("nowce", "NOWCE"), ("W4", "LINWfour"), ("W8", "LINWeight"), ("W32", "LINWtt")]:
        r = J(ds, tag)
        if not r: continue
        for m in metrics:
            cmd(f"{nm}{l}{abbrev[m]}", pct(r[m]) if m != "mcc" else f"{r[m]:.4f}")
        if "train_time" in r: cmd(f"{nm}{l}time", f"{r['train_time']:.0f}")
        if "n_params" in r: cmd(f"{nm}{l}params", f"{r['n_params']:,}".replace(",", "{,}"))
        if "infer_ms_per_1k" in r: cmd(f"{nm}{l}inf", f"{r['infer_ms_per_1k']/1000*1e3:.1f}")
    r = J(ds, MAIN[ds])
    for k, v in enumerate(r["per_class_f1"]): cmd(f"H{l}pc{chr(65+k)}", pct(v, 1))
    x = J(ds, "XGB")
    if x:
        for k, v in enumerate(x["per_class_f1"]): cmd(f"XGB{l}pc{chr(65+k)}", pct(v, 1))
    c = J(ds, "CNNBiLSTM")
    if c:
        for k, v in enumerate(c["per_class_f1"]): cmd(f"CNN{l}pc{chr(65+k)}", pct(v, 1))
    cmd(f"H{l}params", f"{r['n_params']:,}".replace(",", "{,}"))
    cmd(f"H{l}inf", f"{r['infer_ms_per_1k']:.1f}")
    cmd(f"H{l}time", f"{r['train_time']:.0f}")
    cmd(f"H{l}T", f"{r['T']:.2f}")
    a = f"{R}/aabac_{ds}_{MAIN[ds]}.json"
    if os.path.exists(a):
        A = json.load(open(a))
        for mode, nm in [("argmax", "ARG"), ("static", "STA"), ("notrust", "NOT"), ("full", "AAB")]:
            for m in ["ACR", "ADR", "BFR", "BDR"]: cmd(f"{nm}{l}{m}", pct(A[mode][m]))
            cmd(f"{nm}{l}lat", f"{A[mode]['lat_us']:.2f}")
        for mode, nm in [("static", "STA"), ("notrust", "NOT"), ("full", "AAB")]:
            for s in A["sweep"][mode]:
                d = int(round(s[0] * 100))
                if d in (30, 35, 40, 45):
                    tag = {30: "thirty", 35: "tfive", 40: "forty", 45: "ffive"}[d]
                    for m, j in [("ACR", 1), ("BFR", 2), ("ADR", 3), ("BDR", 4)]: cmd(f"{nm}{l}{m}{tag}", pct(s[j]))
st = f"{R}/stats.json"
if os.path.exists(st):
    S = json.load(open(st))
    for ds, l in L.items():
        if ds not in S: continue
        lo, hi = S[ds]["macro_f1_ci95"]; cmd(f"H{l}ciLo", pct(lo)); cmd(f"H{l}ciHi", pct(hi))
        for b, nm in [("XGB", "XGB"), ("CNNBiLSTM", "CNN"), ("RF", "RF"), ("pleW1", "PLEWone"), ("flatW1", "FLAT")]:
            if b in S[ds]["mcnemar"]:
                m = S[ds]["mcnemar"][b]; p = m["p"]
                cmd(f"Mc{nm}{l}chi", f"{m['chi2']:.1f}"); cmd(f"Mc{nm}{l}p", ("<10^{-4}" if p < 1e-4 else f"={p:.3f}"))
                cmd(f"Mc{nm}{l}a", str(m["htta_only"])); cmd(f"Mc{nm}{l}b", str(m["base_only"]))
print(len(out), "macros (detector, A-ABAC, statistics)")

# robustness
f = f"{R}/robust_unsw.json"
if os.path.exists(f):
    rb = json.load(open(f)); nm = {"clean": "clean", "noise0.1": "nA", "noise0.3": "nB", "noise0.5": "nC", "drop_volume": "dVol", "drop_timing": "dTim", "drop_protocol": "dPro", "drop_context": "dCtx"}
    for k, v in rb.items():
        cmd(f"RobH{nm[k]}", pct(v["htta"])); cmd(f"RobX{nm[k]}", pct(v["xgb"]))
# A-ABAC parameter sensitivity: macros Sens<param><A|B|C><ADR|BDR>, A/B/C = order within that parameter's grid
f = f"{R}/abac_sens_unsw.json"
if os.path.exists(f):
    seen = {}
    for e in json.load(open(f)):
        p = e["param"].replace("_", "").replace("2", "two"); i = seen.get(p, 0); seen[p] = i + 1
        for m in ["ADR", "BDR"]: cmd(f"Sens{p}{'ABC'[i]}{m}", pct(e[m]))
# cross-day CICDDoS2019
from sklearn.metrics import f1_score, accuracy_score
import predio
if predio.path("ddosx_ple_s0_pred.npz"):
    classes = predio.meta("ddosx")["classes"]; PM = classes.index("Portmap")
    KNOWN = [k for k in range(len(classes)) if k != PM]
    for tag, nm in [("ple", "H"), ("pleW1", "HWone"), ("RF", "RF"), ("XGB", "XGB"), ("CNNBiLSTM", "CNN")]:
        L = predio.load(f"ddosx_{tag}_s0_pred.npz", "ddosx")
        if L is None: continue
        _, yp, yt = L; known = yt != PM
        cmd(f"X{nm}acc", pct(accuracy_score(yt[known], yp[known])))
        cmd(f"X{nm}mf", pct(f1_score(yt[known], yp[known], labels=KNOWN, average="macro")))
        cmd(f"X{nm}pm", pct((yp[yt == PM] != 0).mean()))
        cmd(f"X{nm}fpr", pct((yp[yt == 0] != 0).mean()))
open(NUMS, "w").write("\n".join(out) + "\n")
print(len(out), "macros written to", NUMS)
