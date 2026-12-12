"""Paper figures: training curve, window-size sensitivity, ablation (fig_results) and the A-ABAC deny-rate trade-off."""
import json, glob, os, sys, numpy as np, matplotlib
sys.path.insert(0, os.path.dirname(__file__))
import config
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = config.RESULTS; OUT = config.FIGURES
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888888",
                     "axes.labelcolor": "#222222", "xtick.color": "#444444", "ytick.color": "#444444", "legend.frameon": False,
                     "pdf.fonttype": 42})
def J(ds, tag, s=0):
    f = f"{R}/{ds}_{tag}_s{s}.json"
    return json.load(open(f)) if os.path.exists(f) else None
def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# 4) A-ABAC operating curves: benign deny rate vs attack deny rate as the band offset delta varies
for ds in ["unsw", "ddos", "ddosx"]:
    f = f"{R}/aabac_{ds}_ple.json"          # final detector (piecewise-linear tokens), seed 0
    if not os.path.exists(f): continue
    a = json.load(open(f))
    fig, ax = plt.subplots(figsize=(3.4, 1.75))
    for mode, lab, col in [("static", "Static bands on r", C2), ("notrust", "A-ABAC w/o trust", C3), ("full", "A-ABAC", C1)]:
        s = np.array(a["sweep"][mode]); s = s[(s[:, 0] >= -1e-9) & (s[:, 3] > 0.5)]   # delta >= 0, ADR above 50%
        ax.plot(s[:, 4] * 100, s[:, 3] * 100, color=col, lw=2, marker="o", ms=3.5, label=lab)
    ax.plot(a["argmax"]["BDR"] * 100, a["argmax"]["ADR"] * 100, "s", color="#333333", ms=5, label="IDS-gated (arg-max)")
    ax.set_xlabel("Benign deny rate BDR (%)"); ax.set_ylabel("Attack deny rate ADR (%)")
    ax.legend(loc="lower right", fontsize=6.5)
    save(fig, f"fig_tradeoff_{ds}")

# Figure 5 (fig_results): (a) training curve, (b) gain from temporal context vs window size,
# (c) ablation as a dot plot with one facet per dataset (own x-range, so small differences are visible).
UNSW_C, DDOS_C, REF_GREY = "#2a6fdb", "#e3622b", "#8c8c8c"
DS = [("unsw", "UNSW-NB15", UNSW_C), ("ddos", "CICDDoS2019", DDOS_C)]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
                     "xtick.direction": "out", "ytick.direction": "out"})

def mf(ds, tag):
    r = J(ds, tag); return r["macro_f1"] * 100 if r else np.nan

fig = plt.figure(figsize=(7.2, 2.45))
axa = fig.add_axes([0.085, 0.19, 0.19, 0.62]); axb = fig.add_axes([0.375, 0.19, 0.18, 0.62])
axc1 = fig.add_axes([0.755, 0.19, 0.105, 0.62]); axc2 = fig.add_axes([0.875, 0.19, 0.105, 0.62], sharey=axc1)

# (a) validation loss over both stages, HTTA seed 0 on UNSW-NB15
r = J("unsw", "ple"); h1, h2 = r["hist1"], r["hist2"]
x1 = np.arange(1, len(h1) + 1); x2 = np.arange(len(h1) + 1, len(h1) + len(h2) + 1)
axa.axvspan(len(h1) + 0.5, len(h1) + len(h2) + 0.6, color="#f0f0f0", lw=0, zorder=0)
axa.plot(x1, [h[2] for h in h1], color=UNSW_C, lw=1.6, marker="o", ms=3.5, zorder=3)
axa.plot(x2, [h[2] for h in h2], color=UNSW_C, lw=1.6, marker="o", ms=3.5, zorder=3)
axa.plot([x1[-1], x2[0]], [h1[-1][2], h2[0][2]], color=UNSW_C, lw=1.0, ls=":", zorder=2)
axa.set_xticks([1, 3, 5, 7, 9, 11]); axa.set_xlim(0.4, len(h1) + len(h2) + 0.6)
axa.set_xlabel("Epoch"); axa.set_ylabel("Validation cross-entropy")
axa.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
axa.margins(y=0.12)
ylo, yhi = axa.get_ylim(); yhi = yhi + (yhi - ylo) * 0.25
axa.text(len(h1) / 2 + 0.5, yhi, "Stage 1", ha="center", va="top", fontsize=7, color="#555555")
axa.text(len(h1) + len(h2) / 2 + 0.5, yhi, "Stage 2", ha="center", va="top", fontsize=7, color="#555555")
axa.set_ylim(ylo, yhi)
axa.set_title("Context lowers the loss")
axa.grid(False)

# (b) macro-F1 gained over the single-flow model (W=1), linear-token model, seed 0
Ws = [1, 4, 8, 16, 32]
for ds, lab, col in DS:
    base = mf(ds, "W1")
    vals = [mf(ds, "full") if W == 16 else mf(ds, f"W{W}") for W in Ws]
    gain = [v - base for v in vals]
    axb.plot(Ws, gain, color=col, lw=1.6, marker="o", ms=3.5)
    axb.text(8, gain[2] + 0.9, lab, color=col, va="bottom", ha="center", fontsize=8)
axb.axhline(0, color=REF_GREY, lw=0.7, zorder=0)
axb.set_xscale("log", base=2); axb.set_xticks(Ws); axb.set_xticklabels([str(w) for w in Ws])
axb.minorticks_off(); axb.set_xlim(0.85, 32 * 1.08)
axb.set_xlabel("Context window W (flows)"); axb.set_ylabel("Macro-F1 gain over W = 1\n(percentage points)")
axb.set_ylim(-1, 14.5); axb.grid(False)
axb.set_title("Gain levels off by W = 4")

# (c) ablation: one facet per dataset, rows shared
rows = [("ple", "HTTA (final)", 0), ("full", "Linear tokens (ref.)", 0), ("nodecay", "w/o decay bias", 1),
        ("nowce", "w/o class weights", 1), ("flat", "w/o feature groups", 1), ("W1", "w/o temporal level", 1),
        ("flatW1", "w/o groups + temporal", 1)]
y = np.arange(len(rows))
for ax, (ds, lab, col) in zip([axc1, axc2], DS):
    v = np.array([mf(ds, t) for t, _, _ in rows])
    ref = v[1]
    ax.axvline(ref, color=REF_GREY, lw=0.7, ls="--", zorder=0)
    for yy, vv, (tag, _, ind) in zip(y, v, rows):
        if np.isnan(vv):
            ax.text(ref, yy, "n/a", ha="center", va="center", fontsize=7, color="#555555", bbox=dict(fc="white", ec="none", pad=0.6))
            continue
        ax.plot([ref, vv], [yy, yy], color=col, lw=1.0, alpha=0.45, zorder=1)
        final = tag == "ple"
        ax.plot(vv, yy, "o", ms=5.5 if final else 4.5, color=col, mfc=col if (final or ind) else "white", mew=1.2, zorder=3)
    lo, hi = np.nanmin(v), np.nanmax(v); pad = (hi - lo) * 0.14
    ax.set_xlim(lo - pad, hi + pad)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
    ax.set_title(lab, color=col, loc="center", fontsize=8, pad=8)
    ax.grid(False); ax.tick_params(axis="y", length=0)
    ax.text(v[0], 0 - 0.38, f"{v[0]:.1f}", ha="center", va="bottom", fontsize=7, color=col, bbox=dict(fc="white", ec="none", pad=0.4), zorder=4)
axc1.set_yticks(y)
axc1.set_yticklabels([("    " if ind else "") + name for _, name, ind in rows])
for tl, (_, _, ind) in zip(axc1.get_yticklabels(), rows):
    if not ind: tl.set_fontweight("bold")
axc1.set_ylim(len(rows) - 0.4, -0.85)
plt.setp(axc2.get_yticklabels(), visible=False)
axc2.spines["left"].set_visible(False)
fig.text((0.755 + 0.98) / 2, 0.035, "Test macro-F1 (%)", ha="center", va="bottom", fontsize=8)
fig.text(0.6, 0.965, "Ablation vs. linear-token reference (dashed)", ha="left", va="top", fontsize=8)
for x, letter in [(0.005, "a"), (0.295, "b"), (0.58, "c")]:
    fig.text(x, 0.965, letter, fontsize=9, fontweight="bold", va="top")
save(fig, "fig_results")
print("plots done")
