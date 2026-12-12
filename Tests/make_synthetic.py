"""Write a small synthetic dataset in the processed format (as dataset name 'ddos') so the whole
pipeline can be exercised in a few minutes without downloading anything. The numbers it gives
mean nothing; it only checks that the code runs end to end."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import config
from prep import W

rng = np.random.default_rng(0)
n, F, K = 6000, 20, 4
dst = rng.integers(0, 60, n)
y = rng.choice(K, n, p=[0.55, 0.2, 0.15, 0.1])
y[dst < 6] = 1                                   # a few destinations under sustained attack
X = (rng.standard_normal((n, F)) + y[:, None] * 1.5).astype(np.float32)
C = rng.integers(1, 4, (n, 1)).astype(np.int64)
split = np.zeros(n, dtype=np.int64)
for k in range(K):
    idx = np.where(y == k)[0]; m = len(idx)
    split[idx[int(.7 * m):int(.8 * m)]] = 1; split[idx[int(.8 * m):]] = 2
ctx = np.full((n, W), -1, dtype=np.int64); ctx[:, -1] = np.arange(n)
for d in np.unique(dst):
    idx = np.where(dst == d)[0]
    for lag in range(1, W):
        if len(idx) <= lag: break
        ctx[idx[lag:], W - 1 - lag] = idx[:-lag]
src = rng.integers(0, 40, n)
names = ["Flow Duration", "Total Fwd Packets", "Fwd IAT Mean", "Init_Win_bytes_forward"] + [f"Packet Length Mean {i}" for i in range(F - 4)]
np.savez_compressed(os.path.join(config.DATA, "ddos.npz"), X=X, C=C, y=y, split=split, ctx=ctx, src=src)
json.dump({"num": names, "cat": ["Protocol"], "card": [4], "classes": ["BENIGN", "A", "B", "C"]}, open(os.path.join(config.DATA, "ddos_meta.json"), "w"))
np.savez_compressed(os.path.join(config.DATA, "ddos_aux.npz"), dport=rng.choice([53, 80, 443, 445, 8080], n), t=np.arange(n, dtype=float),
                    src=np.array([f"10.0.0.{s}" for s in src]), dst=np.array([f"10.0.1.{d}" for d in dst]))
print("synthetic dataset written to", config.DATA)
