"""Hierarchical Temporal-Attention Transformer (HTTA) for flow-level intrusion detection.
Level 1: feature tokens -> feature-group tokens -> flow token (group-masked attention).
Level 2: causal destination-centric window of flow tokens with learnable per-head distance decay.
"""
import json, math, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

# The paper's runs used 2 CPU threads; other thread counts can change results in the last digits.
torch.set_num_threads(int(os.environ.get("HTTA_THREADS", "2")))

GROUP_RULES = [
    ("volume",  ["byte", "pkt", "packet", "len", "size", "meansz", "load", "loss", "bdy", "depth", "subflow", "seg", "bulk", "avg", "mean", "max", "min", "std", "variance"]),
    ("timing",  ["dur", "jit", "intpkt", "iat", "rtt", "synack", "ackdat", "active", "idle", "/s"]),
    ("protocol", ["win", "tcpb", "flag", "header", "proto", "state"]),
    ("context", ["^ct_", "^is_", "service", "ftp", "http", "down/up"]),
]


def assign_groups(names):
    g = []
    for n in names:
        low = n.lower(); gid = None
        # context / application first (more specific), then protocol, timing, volume
        for gi in [3, 1, 2, 0]:
            if any((low.startswith(k[1:]) if k.startswith('^') else k in low) for k in GROUP_RULES[gi][1]):
                gid = gi; break
        g.append(0 if gid is None else gid)
    return np.array(g)


class Block(nn.Module):
    def __init__(self, d, h, ff=2, p=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Dropout(p), nn.Linear(ff * d, d))
        self.dp = nn.Dropout(p)

    def forward(self, x, mask=None, kpm=None):
        y = self.ln1(x)
        a, _ = self.att(y, y, y, attn_mask=mask, key_padding_mask=kpm, need_weights=False)
        x = x + self.dp(a)
        return x + self.dp(self.ff(self.ln2(x)))


class FlowEncoder(nn.Module):
    """Level-1: hierarchical feature-group transformer. hier=False -> flat FT-Transformer."""
    def __init__(self, n_num, cards, groups_num, n_cls, d=32, h=4, hier=True, layers=1, bins=None):
        super().__init__()
        self.n_num, self.hier, self.d = n_num, hier, d
        self.ple = bins is not None
        if self.ple:  # piecewise-linear encoding of numeric features (bins: F x (B+1) quantile edges)
            self.register_buffer("edges", torch.tensor(bins, dtype=torch.float32))
            B = bins.shape[1] - 1
            self.wp = nn.Parameter(torch.randn(n_num, B, d) * (1.0 / math.sqrt(B)))
        self.w = nn.Parameter(torch.randn(n_num, d) * 0.1); self.b = nn.Parameter(torch.zeros(n_num, d))
        self.embs = nn.ModuleList([nn.Embedding(c, d) for c in cards])
        cat_groups = [2 if i == 0 else (3 if i == 2 else 2) for i in range(len(cards))]  # proto/state->protocol, service->context
        self.tok_group = torch.tensor(list(groups_num) + cat_groups[:len(cards)], dtype=torch.long)
        self.G = 4
        self.gemb = nn.Embedding(self.G, d)
        self.gcls = nn.Parameter(torch.randn(self.G, d) * 0.02)
        self.fcls = nn.Parameter(torch.randn(1, d) * 0.02)
        self.l1 = nn.ModuleList([Block(d, h) for _ in range(layers)])
        self.l2 = Block(d, h)
        T = len(self.tok_group)
        if hier:
            # tokens: [features (T), group cls (G)] ; feature/group-cls attend only within own group
            grp = torch.cat([self.tok_group, torch.arange(self.G)])
            m = grp[:, None] != grp[None, :]
            self.register_buffer("mask", m)
        else:
            self.register_buffer("mask", torch.zeros(T + 1, T + 1, dtype=torch.bool))
        self.head = nn.Linear(d, n_cls)
        self.norm = nn.LayerNorm(d)

    def tokens(self, xn, xc):
        if self.ple:
            lo, hi = self.edges[:, :-1], self.edges[:, 1:]
            z = ((xn.unsqueeze(-1) - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1)  # B x F x Bins
            t = torch.einsum("bfk,fkd->bfd", z, self.wp) + self.b
        else:
            t = xn.unsqueeze(-1) * self.w + self.b
        if len(self.embs):
            t = torch.cat([t] + [e(xc[:, i]).unsqueeze(1) for i, e in enumerate(self.embs)], 1)
        return t + self.gemb(self.tok_group.to(t.device))

    def embed(self, xn, xc):
        t = self.tokens(xn, xc); B = t.shape[0]
        if self.hier:
            x = torch.cat([t, self.gcls.expand(B, -1, -1)], 1)
            for blk in self.l1: x = blk(x, self.mask)
            g = x[:, -self.G:]
            z = torch.cat([self.fcls.expand(B, -1, -1), g], 1)
            z = self.l2(z)
            return self.norm(z[:, 0])
        x = torch.cat([self.fcls.expand(B, -1, -1), t], 1)
        for blk in self.l1: x = blk(x)
        x = self.l2(x)
        return self.norm(x[:, 0])

    def forward(self, xn, xc):
        return self.head(self.embed(xn, xc))


class DecayBlock(nn.Module):
    """Self-attention with learnable per-head distance decay bias  -softplus(lam_h)*|i-j|."""
    def __init__(self, d, h, p=0.1, decay=True):
        super().__init__()
        self.h, self.dk, self.decay = h, d // h, decay
        self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.lam = nn.Parameter(torch.linspace(-3, 0, h))
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))
        self.dp = nn.Dropout(p)
        self.last_attn = None

    def forward(self, x, kpm):
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        if self.decay:
            pos = torch.arange(L, device=x.device)
            dist = (pos[:, None] - pos[None, :]).abs().float()
            s = s - F.softplus(self.lam)[None, :, None, None] * dist
        s = s.masked_fill(kpm[:, None, None, :], -1e4)
        a = s.softmax(-1); self.last_attn = a.detach()
        y = (self.dp(a) @ v).transpose(1, 2).reshape(B, L, d)
        x = x + self.dp(self.o(y))
        return x + self.dp(self.ff(self.ln2(x)))


class TemporalHead(nn.Module):
    def __init__(self, d, n_cls, h=4, layers=2, decay=True, W=16):
        super().__init__()
        self.pad = nn.Parameter(torch.zeros(d))
        self.pos = nn.Embedding(W, d)
        self.blocks = nn.ModuleList([DecayBlock(d, h, decay=decay) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, n_cls))
        self.W = W

    def forward(self, E, kpm):
        B, L, d = E.shape
        x = torch.where(kpm[..., None], self.pad.expand(B, L, d), E) + self.pos(torch.arange(L, device=E.device) + self.W - L)
        for b in self.blocks: x = b(x, kpm)
        return self.out(torch.cat([x[:, -1], E[:, -1]], -1))


def class_weights(y, n):
    c = np.bincount(y, minlength=n).astype(float)
    w = (c + 1) ** -0.5; w[c == 0] = 0.0  # classes absent from training get no loss mass (incl. label smoothing)
    w = w / (w * c).sum() * c.sum()
    return torch.tensor(w, dtype=torch.float32)


def train_flow(enc, Xn, Xc, y, idx_tr, idx_va, n_cls, epochs=6, bs=1024, lr=2e-3, seed=0, log=None, wce=True):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(idx_tr) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    cw = class_weights(y[idx_tr], n_cls) if wce else None
    hist = []
    for ep in range(epochs):
        enc.train(); t0 = time.time(); p = rng.permutation(idx_tr); tot = 0
        for i in range(0, len(p), bs):
            b = p[i:i + bs]
            out = enc(torch.from_numpy(Xn[b]), torch.from_numpy(Xc[b]))
            loss = F.cross_entropy(out, torch.from_numpy(y[b]), weight=cw, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt.step(); sch.step()
            tot += loss.item() * len(b)
        va = eval_loss(lambda b: enc(torch.from_numpy(Xn[b]), torch.from_numpy(Xc[b])), y, idx_va, cw)
        hist.append((ep, tot / len(p), va))
        if log: log(f"  flow ep{ep} train_loss={tot/len(p):.4f} val_loss={va:.4f} {time.time()-t0:.0f}s")
    return hist


@torch.no_grad()
def eval_loss(fn, y, idx, cw, bs=8192):
    tot = 0
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        tot += F.cross_entropy(fn(b), torch.from_numpy(y[b]), weight=cw, reduction="sum").item()
    return tot / len(idx)


@torch.no_grad()
def embed_all(enc, Xn, Xc, bs=8192):
    enc.eval(); out = np.zeros((len(Xn), enc.d), dtype=np.float32)
    for i in range(0, len(Xn), bs):
        out[i:i + bs] = enc.embed(torch.from_numpy(Xn[i:i + bs]), torch.from_numpy(Xc[i:i + bs])).numpy()
    return out


def window_batch(E, ctx, b, W):
    c = ctx[b, -W:]
    kpm = c < 0
    e = E[np.where(kpm, 0, c)]
    return torch.from_numpy(e), torch.from_numpy(kpm)


def train_temporal(th, E, ctx, y, idx_tr, idx_va, n_cls, W, epochs=6, bs=1024, lr=2e-3, seed=0, log=None, wce=True):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(th.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(idx_tr) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    cw = class_weights(y[idx_tr], n_cls) if wce else None
    hist = []
    for ep in range(epochs):
        th.train(); t0 = time.time(); p = rng.permutation(idx_tr); tot = 0
        for i in range(0, len(p), bs):
            b = p[i:i + bs]; e, k = window_batch(E, ctx, b, W)
            loss = F.cross_entropy(th(e, k), torch.from_numpy(y[b]), weight=cw, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(th.parameters(), 1.0); opt.step(); sch.step()
            tot += loss.item() * len(b)
        th.eval()
        va = eval_loss(lambda b: th(*window_batch(E, ctx, b, W)), y, idx_va, cw)
        hist.append((ep, tot / len(p), va))
        if log: log(f"  temporal ep{ep} train_loss={tot/len(p):.4f} val_loss={va:.4f} {time.time()-t0:.0f}s")
    return hist


@torch.no_grad()
def predict_temporal(th, E, ctx, idx, W, bs=8192, T=1.0):
    th.eval(); out = []
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]; out.append((th(*window_batch(E, ctx, b, W)) / T).softmax(-1).numpy())
    return np.concatenate(out)


@torch.no_grad()
def logits_temporal(th, E, ctx, idx, W, bs=8192):
    th.eval(); out = []
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]; out.append(th(*window_batch(E, ctx, b, W)).numpy())
    return np.concatenate(out)


@torch.no_grad()
def predict_flow(enc, Xn, Xc, idx, bs=8192):
    enc.eval(); out = []
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]; out.append(enc(torch.from_numpy(Xn[b]), torch.from_numpy(Xc[b])).softmax(-1).numpy())
    return np.concatenate(out)


def fit_temperature(logits, y):
    T = torch.ones(1, requires_grad=True); L = torch.from_numpy(logits); Y = torch.from_numpy(y)
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=100)
    def cl():
        opt.zero_grad(); l = F.cross_entropy(L / T.clamp(min=0.05), Y); l.backward(); return l
    opt.step(cl)
    return float(T.clamp(min=0.05).item())
