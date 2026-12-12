"""Build the CICDDoS2019 subsets used in the paper from the official CSV archives.

The official CSVs total about 31 GB. Each file is streamed once in chunks.

  --mode exact  (default) keep exactly the rows used in the paper, identified by the
                 row manifests in data/manifests/ (a hash of original index column, Flow ID,
                 Source Port, Timestamp and Label). No data are redistributed, only row hashes.
  --mode fresh   draw a new sample with the paper's rule: keep every BENIGN flow and a
                 uniform 1% of attack flows; on 11 March keep all UDPLag flows (otherwise
                 only ~19 would survive). Results will differ slightly from the paper.

Usage:
  python src/sample_cicddos2019.py --day 0311 [--mode exact|fresh] [--seed 0]
  python src/sample_cicddos2019.py --day 0112
"""
import argparse, glob, gzip, hashlib, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import config

KEY = ["Unnamed: 0", "Flow ID", " Source Port", " Timestamp", " Label"]

# output file name -> official file name (03-11 day, then 01-12 day)
FILES = {
    "0311": {"LDAP.csv": "LDAP.csv", "MSSQL.csv": "MSSQL.csv", "NetBIOS.csv": "NetBIOS.csv", "Portmap.csv": "Portmap.csv",
             "Syn.csv": "Syn.csv", "UDP.csv": "UDP.csv", "UDPLag.csv": "UDPLag.csv"},
    "0112": {"DrDoS_LDAP.csv": "DrDoS_LDAP.csv", "DrDoS_MSSQL.csv": "DrDoS_MSSQL.csv", "DrDoS_NetBIOS.csv": "DrDoS_NetBIOS.csv",
             "DrDoS_UDP.csv": "DrDoS_UDP.csv", "Syn.csv": "Syn.csv", "UDPLag.csv": "UDPLag.csv"},
}


def keyframe(df):
    """One 16-hex-digit BLAKE2b hash per row of (index, Flow ID, Source Port, Timestamp, Label).
    Hashing keeps the manifests free of addresses (Flow IDs embed IPs)."""
    k = df[KEY].copy()
    for c in KEY:
        k[c] = k[c].astype(str).str.strip()
    raw = k.agg("\x1f".join, axis=1)
    return raw.map(lambda s: hashlib.blake2b(s.encode(), digest_size=8).hexdigest())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", choices=["0311", "0112"], required=True)
    ap.add_argument("--mode", choices=["exact", "fresh"], default="exact")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunksize", type=int, default=500_000)
    a = ap.parse_args()
    src_dir = config.DDOS_FULL_0311 if a.day == "0311" else config.DDOS_FULL_0112
    out_dir = config.DDOS_0311 if a.day == "0311" else config.DDOS_0112
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for out_name, src_name in FILES[a.day].items():
        src = os.path.join(src_dir, src_name)
        if not os.path.exists(src):
            sys.exit(f"missing {src}: download the official CICDDoS2019 CSVs (see data/README.md)")
        keep_keys = None
        if a.mode == "exact":
            man = os.path.join(config.MANIFESTS, f"cicddos2019_{a.day}", out_name + ".keys.gz")
            with gzip.open(man, "rt") as f:
                keep_keys = set(line.rstrip("\n") for line in f)
        parts = []
        for ch in pd.read_csv(src, chunksize=a.chunksize, low_memory=False):
            if a.mode == "exact":
                m = keyframe(ch).isin(keep_keys).values
            else:
                lab = ch[" Label"].astype(str).str.strip()
                benign = (lab == "BENIGN").values
                keep_all = (a.day == "0311" and out_name == "UDPLag.csv") & (lab == "UDPLag").values
                m = benign | keep_all | (rng.random(len(ch)) < 0.01)
            parts.append(ch[m])
        d = pd.concat(parts, ignore_index=True)
        d.to_csv(os.path.join(out_dir, out_name), index=False)
        msg = f"{a.day}/{out_name}: kept {len(d)} rows"
        if keep_keys is not None:
            msg += f" (manifest lists {len(keep_keys)} keys)"
        print(msg, flush=True)


if __name__ == "__main__":
    main()
