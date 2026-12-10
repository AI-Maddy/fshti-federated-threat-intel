import numpy as np, data as D, nn, abstraction as A, cloud, fl
S_SIG = 0.5   # default signature noise multiplier (record-level, see e4_dp.py)


def home_signatures(h, s, rng, classes=None, epoch=0, extra_idx=None):
    """signatures a home emits for its labelled attack windows (one abstraction per device and class)"""
    out = []
    classes = h['seen'] if classes is None else classes
    for c in classes:
        for d in h['devs']:
            ix = h['shards'][(d, c)][h['shard'][d]]
            out += A.abstract(ix, s, rng, kind=c, dclass=A.devclass(D.DEV[d]), epoch=epoch)
    if extra_idx is not None and len(extra_idx):          # false alarms abstracted as 'unknown'
        for d in h['devs']:
            ix = extra_idx[D.DV[extra_idx] == d]
            out += A.abstract(ix, s, rng, kind=0xFF, dclass=A.devclass(D.DEV[d]), epoch=epoch)
    return out


def isolated(H, seed, epochs=15):
    return [nn.train(nn.init(seed=seed * 100 + i)[0], h['tr'], epochs, seed * 100 + i) for i, h in enumerate(H)]


def ae_local(idx, seed, w=None, epochs=30, k=3.0):
    rng = np.random.default_rng(seed); b = idx[D.Y[idx] == 0].copy(); rng.shuffle(b)
    nv = len(b) // 5; val, tr = b[:nv], b[nv:]
    w = nn.init(nn.AE_SIZES, seed)[0] if w is None else w
    w = nn.ae_train(w, tr, epochs, seed)
    e = nn.ae_err(w, val); return w, float(e.mean() + k * e.std())


def fed_ae(H, rounds, seed, epochs=1):
    """federated autoencoder on benign windows (label-free federated baseline, as in DIoT / Rey et al.)"""
    w = nn.init(nn.AE_SIZES, seed)[0]
    ben = [h['tr'][D.Y[h['tr']] == 0] for h in H]
    for r in range(rounds):
        w = w + np.mean([nn.ae_train(w, b, epochs, seed * 1000 + r * 50 + i) - w for i, b in enumerate(ben)], 0)
    thr = []
    for b in ben:                                     # each home sets its own threshold locally
        e = nn.ae_err(w, b); thr.append(float(e.mean() + 3 * e.std()))
    return w, thr
