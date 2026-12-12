#!/usr/bin/env bash
# End-to-end check on synthetic data (about 2-4 minutes on 2 CPU cores). Writes only to a temporary folder.
set -euo pipefail
cd "$(dirname "$0")/.."
TMP=$(mktemp -d)
export HTTA_DATA=$TMP/data HTTA_RESULTS=$TMP/results HTTA_FIGURES=$TMP/figures
PY=${PYTHON:-python3}
$PY tests/make_synthetic.py
for s in 0 1; do $PY src/train_htta.py --ds ddos --tag ple --ple 16 --ep1 3 --ep2 2 --seed $s > /dev/null; done
$PY src/train_htta.py --ds ddos --tag pleW1 --ple 16 --W 1 --reuse_enc ple > /dev/null
$PY src/train_baselines.py --ds ddos > /dev/null
$PY src/aabac.py ddos ple > /dev/null
$PY src/stats.py > /dev/null
$PY - <<'PYEOF'
import json, os
R = os.environ["HTTA_RESULTS"]
for f in ["ddos_ple_s0.json", "ddos_ple_s1.json", "ddos_pleW1_s0.json", "ddos_XGB_s0.json", "ddos_CNNBiLSTM_s0.json", "aabac_ddos_ple.json", "stats.json"]:
    assert os.path.exists(os.path.join(R, f)), f
r = json.load(open(os.path.join(R, "ddos_ple_s0.json")))
a = json.load(open(os.path.join(R, "aabac_ddos_ple.json")))
print(f"OK  HTTA macro-F1 {r['macro_f1']:.3f}  params {r['n_params']}  A-ABAC ADR {a['full']['ADR']:.3f} BDR {a['full']['BDR']:.3f}")
PYEOF
rm -rf "$TMP"
echo "smoke test passed"
