"""Read saved test predictions. Full files hold class probabilities P; the compact files shipped in
results/predictions/ hold only the predicted label (yhat) and the true test label (y), which is all the
statistics and tables need, so they can be regenerated without the datasets."""
import os, numpy as np
import config

SHIPPED = os.path.join(config.ROOT, "results", "predictions")


def _dirs():
    # Fall back to the shipped predictions only when results are read from the default location,
    # so runs written elsewhere (e.g. the smoke test) are never mixed with the paper's results.
    return (config.RESULTS,) if "HTTA_RESULTS" in os.environ else (config.RESULTS, SHIPPED)


def path(name):
    for d in _dirs():
        p = os.path.join(d, name)
        if os.path.exists(p): return p
    return None


def load(name, ds=None):
    """Return (te, yhat, ytrue) for a prediction file, or None if it does not exist."""
    p = path(name)
    if p is None: return None
    with np.load(p) as A:
        te = A["te"].astype(np.int64)
        yhat = A["yhat"].astype(np.int64) if "yhat" in A else A["P"].astype(np.float32).argmax(1)
        if "y" in A:
            yt = A["y"].astype(np.int64)
        else:
            with np.load(os.path.join(config.DATA, f"{ds}.npz")) as D:
                yt = D["y"][te].astype(np.int64)
    if not (len(te) == len(yhat) == len(yt)):
        raise ValueError(f"length mismatch in {p}: te={len(te)}, yhat={len(yhat)}, y={len(yt)}")
    return te, yhat, yt


def meta(ds):
    """Dataset metadata (feature names, class names); falls back to the copy shipped with the results."""
    for d in (config.DATA, SHIPPED):
        p = os.path.join(d, f"{ds}_meta.json")
        if os.path.exists(p):
            import json
            return json.load(open(p))
    raise FileNotFoundError(f"{ds}_meta.json")
