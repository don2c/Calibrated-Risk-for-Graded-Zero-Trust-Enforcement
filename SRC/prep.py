"""Build model-ready arrays for UNSW-NB15, CICDDoS2019 (11 March) and the cross-day split
(train on 12 January, test on 11 March).

For every dataset this writes to $HTTA_DATA:
  <ds>.npz       X (standardised numeric features), C (categorical codes), y (labels),
                 split (0 train / 1 val / 2 test), ctx (causal destination-centric context
                 indices, -1 = padding), src (factorised source address, used by A-ABAC)
  <ds>_meta.json feature names, categorical cardinalities, class names
  <ds>_aux.npz   destination port, timestamp, source and destination address per flow
                 (used only by the A-ABAC replay and never fed to the detector)

Shortcut features removed: addresses, ports, timestamps, flow identifiers and, for UNSW-NB15,
the TTL features sttl, dttl and ct_state_ttl.

Usage: python src/prep.py unsw ddos ddosx      (ddosx needs ddos to be built first)
"""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import config

W = 32  # longest context stored (anchor + 31 previous flows); shorter windows use the last W entries


def ctx_index(order_df, key):
    """For each row (rows already sorted by time), indices of the previous W-1 rows sharing `key`; -1 pads."""
    n = len(order_df); C = np.full((n, W), -1, dtype=np.int64)
    C[:, W - 1] = np.arange(n)
    g = order_df.groupby(key, sort=False).indices
    for k, idx in g.items():
        idx = np.sort(idx)
        for lag in range(1, W):
            if len(idx) <= lag: break
            C[idx[lag:], W - 1 - lag] = idx[:-lag]
    return C


def finish(name, d, num, cat, ycol, split, gkey):
    X = d[num].astype(np.float64).replace([np.inf, -np.inf], np.nan).fillna(0).values
    X = np.sign(X) * np.log1p(np.abs(X))
    tr = split == 0
    mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-6          # training statistics only
    X = ((X - mu) / sd).clip(-10, 10).astype(np.float32)
    Cats = []; card = []
    for c in cat:
        v = d[c].astype(str).values
        vocab = {k: i + 1 for i, k in enumerate(pd.Series(v[tr]).value_counts().index[:200])}
        Cats.append(np.array([vocab.get(x, 0) for x in v], dtype=np.int64)); card.append(len(vocab) + 1)
    Cc = np.stack(Cats, 1) if cat else np.zeros((len(d), 0), dtype=np.int64)
    classes = sorted(d[ycol].unique(), key=lambda s: (s != ('Normal' if name == 'unsw' else 'BENIGN'), s))
    cmap = {c: i for i, c in enumerate(classes)}; y = d[ycol].map(cmap).values.astype(np.int64)
    C = ctx_index(d, gkey)
    np.savez_compressed(os.path.join(config.DATA, f"{name}.npz"), X=X, C=Cc, y=y, split=split, ctx=C, src=pd.factorize(d['_src'])[0])
    json.dump({"num": num, "cat": cat, "card": card, "classes": classes}, open(os.path.join(config.DATA, f"{name}_meta.json"), "w"), indent=1)
    print(name, X.shape, len(classes), classes)
    for s in [0, 1, 2]: print(' split', s, np.bincount(y[split == s], minlength=len(classes)))


def aux(name, dport, t, src, dst):
    np.savez_compressed(os.path.join(config.DATA, f"{name}_aux.npz"), dport=dport, t=t, src=src, dst=dst)


def load_unsw():
    B = config.UNSW_DIR
    names = pd.read_csv(os.path.join(B, "NUSW-NB15_features.csv"), encoding="latin1")["Name"].str.strip().str.lower().tolist()
    dfs = [pd.read_csv(os.path.join(B, f"UNSW-NB15_{i}.csv"), header=None, names=names, low_memory=False, encoding="latin1") for i in range(1, 5)]
    d = pd.concat(dfs, ignore_index=True)
    d["attack_cat"] = d["attack_cat"].fillna("Normal").astype(str).str.strip().replace({"Backdoors": "Backdoor", "": "Normal"})
    num = [c for c in d.columns if c not in ["srcip", "dstip", "proto", "state", "service", "attack_cat"]]
    for c in num: d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.sort_values('stime', kind='stable').reset_index(drop=True)


def load_ddos_dir(path):
    fs = sorted(glob.glob(os.path.join(path, "*.csv")))
    if not fs: sys.exit(f"no CSVs in {path}: run src/sample_cicddos2019.py first")
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
    d.columns = [c.strip() for c in d.columns]
    return d


DDOS_DROP = ['Unnamed: 0', 'Flow ID', 'Source IP', 'Source Port', 'Destination IP', 'Destination Port', 'Timestamp', 'SimillarHTTP', 'Label', 'ts', 'Inbound']

if __name__ == "__main__":
    if 'unsw' in sys.argv:
        d = load_unsw()
        aux('unsw', d['dsport'].fillna(-1).astype(np.int64).values, d['stime'].values.astype(np.float64), d['srcip'].astype(str).values, d['dstip'].astype(str).values)
        drop = ['srcip', 'sport', 'dstip', 'dsport', 'stime', 'ltime', 'attack_cat', 'label', 'sttl', 'dttl', 'ct_state_ttl']
        cat = ['proto', 'state', 'service']
        num = [c for c in d.columns if c not in drop + cat]
        dec = (np.arange(len(d)) * 10) // len(d)                     # chronological 70/10/20 split
        split = np.where(dec <= 6, 0, np.where(dec == 7, 1, 2))
        d['_src'] = d['srcip']
        finish('unsw', d, num, cat, 'attack_cat', split, 'dstip')

    if 'ddos' in sys.argv:
        d = load_ddos_dir(config.DDOS_0311)
        d = d.drop_duplicates(subset=['Flow ID', 'Timestamp', 'Source Port', 'Label'])
        d['ts'] = pd.to_datetime(d['Timestamp'])
        d = d.sort_values('ts', kind='stable').reset_index(drop=True)
        print(d.Label.value_counts())
        aux('ddos', d['Destination Port'].astype(np.int64).values, (d.ts.astype('int64') / 1e9).values, d['Source IP'].astype(str).values, d['Destination IP'].astype(str).values)
        cat = ['Protocol']
        num = [c for c in d.columns if c not in DDOS_DROP + cat and d[c].dtype != object]
        num = [c for c in num if d[c].nunique() > 1]
        split = np.zeros(len(d), dtype=np.int64)                      # per attack type: first 70% train, next 10% val, last 20% test
        for lab, idx in d.groupby('Label').indices.items():
            idx = np.sort(idx); n = len(idx)
            split[idx[int(.7 * n):int(.8 * n)]] = 1; split[idx[int(.8 * n):]] = 2
        d['_src'] = d['Source IP']
        finish('ddos', d, num, cat, 'Label', split, 'Destination IP')

    if 'ddosx' in sys.argv:
        a = load_ddos_dir(config.DDOS_0112); b = load_ddos_dir(config.DDOS_0311)
        a['Label'] = a['Label'].replace({'DrDoS_LDAP': 'LDAP', 'DrDoS_MSSQL': 'MSSQL', 'DrDoS_NetBIOS': 'NetBIOS', 'DrDoS_UDP': 'UDP', 'UDP-lag': 'UDPLag'})
        a = a[a.Label != 'WebDDoS']
        for d in (a, b):
            d.drop_duplicates(subset=['Flow ID', 'Timestamp', 'Source Port', 'Label'], inplace=True)
            d['ts'] = pd.to_datetime(d['Timestamp'])
        a = a.sort_values('ts', kind='stable'); b = b.sort_values('ts', kind='stable')
        split_a = np.zeros(len(a), dtype=np.int64); lab = a.Label.values
        for l in np.unique(lab):                                    # last 10% of each 12-January class -> validation
            idx = np.where(lab == l)[0]; n = len(idx); split_a[idx[int(.9 * n):]] = 1
        d = pd.concat([a, b], ignore_index=True); split = np.concatenate([split_a, np.full(len(b), 2)])
        print(d.groupby([split, 'Label']).size().unstack(0))
        meta = json.load(open(os.path.join(config.DATA, 'ddos_meta.json')))
        num = [c for c in meta['num'] if c in d.columns]
        d['_src'] = d['Source IP']
        finish('ddosx', d, num, ['Protocol'], 'Label', split, 'Destination IP')
        aux('ddosx', d['Destination Port'].astype(np.int64).values, (d.ts.astype('int64') / 1e9).values, d['Source IP'].astype(str).values, d['Destination IP'].astype(str).values)
