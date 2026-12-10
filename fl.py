"""Federated path: FedAvg, FedProx, FSHTI-FL (clip + robust aggregation), DP variants, poisoning."""
import numpy as np, nn
from data import Y


def clip(v, C):
    n = np.linalg.norm(v); return v * min(1.0, C / (n + 1e-12))


def aggregate(D, rule='mean', beta=0.2):
    D = np.stack(D)
    if rule == 'mean':
        return D.mean(0)
    if rule == 'median':
        return np.median(D, 0)
    if rule == 'trimmed':
        k = int(beta * len(D)); s = np.sort(D, 0)
        return s[k:len(D) - k].mean(0)
    raise ValueError(rule)


def alie(honest, n_mal, n_tot):
    """'A little is enough' (Baruch et al. 2019): colluders send mean - z*std of honest deltas."""
    from scipy.stats import norm
    s = n_tot // 2 + 1 - n_mal
    z = norm.ppf((n_tot - s) / n_tot) if n_tot > s else 1.0
    H = np.stack(honest); return H.mean(0) - z * H.std(0)


def run(homes, rounds, seed, rule='mean', C=None, sigma_local=0.0, prox=0.0, epochs=1,
        malicious=(), attack=None, boost=10.0, w0=None, idx=None, central_sigma=0.0, n_virtual=None,
        dp_sigma=None, dp_clip=1.0, callback=None, lr=1e-3):
    """One federation. Per home: local training -> delta -> optional L2 clip C -> optional local
    Gaussian noise (sigma_local*C). central_sigma: household-level DP-FedAvg noise added once to the
    clipped SUM by the aggregator (needs secure aggregation; std central_sigma*C). n_virtual: divide the
    sum by n_virtual instead of len(homes) to emulate the noise-to-signal ratio of a larger federation.
    dp_sigma: record-level DP-SGD inside every home."""
    rng = np.random.default_rng(seed + 7)
    w = nn.init(seed=seed)[0] if w0 is None else w0.copy()
    for r in range(rounds):
        deltas, hon = [], []
        for h, hm in enumerate(homes):
            if h in malicious and attack == 'alie':
                continue
            ix = hm['tr'] if idx is None else idx[h]
            wl = nn.train(w, ix, epochs, seed * 1000 + r * 50 + h, flip=(h in malicious and attack == 'flip'),
                          prox=prox, w0=w, dp_sigma=dp_sigma, dp_clip=dp_clip, lr=lr)
            d = wl - w
            if h in malicious and attack == 'flip':
                d = d * boost
            if h in malicious and attack == 'signflip':
                d = -d * boost
            if C is not None:
                d = clip(d, C)
                if sigma_local > 0:
                    d = d + rng.standard_normal(len(d)).astype(np.float32) * sigma_local * C
            deltas.append(d)
            if h not in malicious:
                hon.append(d)
        if attack == 'alie' and malicious:
            a = alie(hon, len(malicious), len(homes))
            a = clip(a, C) if C is not None else a
            deltas += [a] * len(malicious)
        if central_sigma > 0:
            nv = n_virtual or len(deltas)
            agg = (np.sum(deltas, 0) + rng.standard_normal(len(w)).astype(np.float32) * central_sigma * C) / nv
            agg = agg * (nv / len(deltas)) if n_virtual else agg
            # n_virtual emulation: honest signal per home is unchanged, noise shrinks as 1/n_virtual
            if n_virtual:
                agg = np.mean(deltas, 0) + rng.standard_normal(len(w)).astype(np.float32) * central_sigma * C / nv
        else:
            agg = aggregate(deltas, rule)
        w = w + agg
        if callback:
            callback(r, w)
    return w


def eval_global(w, homes, extra=None):
    from data import metrics, avg
    out = []
    for h in homes:
        p = nn.predict(w, h['te'])
        if extra is not None:
            p = p | extra(h)
        out.append(metrics(p, h['te'], h['seen']))
    return avg(out)
