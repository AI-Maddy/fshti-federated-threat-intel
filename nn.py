"""NumPy MLP / autoencoder with Adam, flat parameter vectors and per-example gradients (for DP-SGD).
Detector: NF-32-16-1 MLP (binary attack/benign). No deep-learning framework needed."""
import numpy as np
from data import X, Y, NF

SIZES = (NF, 32, 16, 1)
AE_SIZES = (NF, 32, 8, 32, NF)


def init(sizes=SIZES, seed=0):
    rng = np.random.default_rng(seed); p = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        p += [rng.uniform(-1, 1, (a, b)).astype(np.float32) / np.sqrt(a), np.zeros(b, np.float32)]
    return flat(p), sizes


def flat(p):
    return np.concatenate([q.ravel() for q in p]).astype(np.float32)


def unflat(w, sizes):
    p, i = [], 0
    for a, b in zip(sizes[:-1], sizes[1:]):
        p.append(w[i:i + a * b].reshape(a, b)); i += a * b
        p.append(w[i:i + b]); i += b
    return p


def nparams(sizes=SIZES):
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def forward(w, x, sizes=SIZES):
    p = unflat(w, sizes); hs = [x]
    for l in range(0, len(p), 2):
        z = hs[-1] @ p[l] + p[l + 1]
        hs.append(np.maximum(z, 0) if l < len(p) - 2 else z)
    return hs


def logits(w, x):
    return forward(w, x)[-1][:, 0]


def _backprop(w, x, dout, sizes, per_example=False):
    p = unflat(w, sizes); hs = forward(w, x, sizes); g = [None] * len(p); d = dout
    for l in range(len(p) - 2, -1, -2):
        a = hs[l // 2]
        if per_example:
            g[l] = a[:, :, None] * d[:, None, :]; g[l + 1] = d
        else:
            g[l] = a.T @ d; g[l + 1] = d.sum(0)
        if l > 0:
            d = (d @ p[l].T) * (hs[l // 2] > 0)
    if per_example:
        return np.concatenate([q.reshape(len(x), -1) for q in g], 1)
    return flat(g)


def bce_grad(w, idx, pw, per_example=False, labels=None):
    x = X[idx]; y = (Y[idx] > 0).astype(np.float32) if labels is None else labels
    z = logits(w, x); s = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    wt = np.where(y > 0, pw, 1.0)
    dz = (wt * (s - y))[:, None].astype(np.float32)
    if not per_example:
        dz = dz / len(idx)
    return _backprop(w, x, dz, SIZES, per_example)


class Adam:
    def __init__(self, n, lr=1e-3):
        self.m = np.zeros(n, np.float32); self.v = np.zeros(n, np.float32); self.t = 0; self.lr = lr

    def step(self, w, g):
        self.t += 1; self.m = .9 * self.m + .1 * g; self.v = .999 * self.v + .001 * g * g
        mh = self.m / (1 - .9 ** self.t); vh = self.v / (1 - .999 ** self.t)
        return w - self.lr * mh / (np.sqrt(vh) + 1e-8)


def pos_weight(idx, labels=None):
    y = (Y[idx] > 0) if labels is None else labels > 0
    p = np.clip(y.mean(), 1e-3, 1 - 1e-3)
    return float(min((1 - p) / p, 20.0))


def train(w, idx, epochs, seed, lr=1e-3, bs=64, flip=False, prox=0.0, w0=None,
          dp_sigma=None, dp_clip=1.0):
    """Local training. flip: label-flip poisoning (all attacks labelled benign).
    prox: FedProx proximal coefficient mu (penalty mu/2 ||w-w0||^2).
    dp_sigma: DP-SGD with Poisson-free fixed-size batches of `bs`, per-example clip dp_clip and
    Gaussian noise sigma*dp_clip on the summed gradient (Abadi et al. 2016)."""
    rng = np.random.default_rng(seed); w = w.copy(); opt = Adam(len(w), lr)
    labels = np.zeros(len(idx), np.float32) if flip else None
    pw = pos_weight(idx, labels)
    for _ in range(epochs):
        perm = rng.permutation(len(idx))
        for b in range(0, len(idx), bs):
            j = perm[b:b + bs]; lab = None if labels is None else labels[j]
            if dp_sigma is None:
                g = bce_grad(w, idx[j], pw, labels=lab)
            else:
                G = bce_grad(w, idx[j], pw, per_example=True, labels=lab)
                nrm = np.linalg.norm(G, axis=1, keepdims=True)
                G = G * np.minimum(1.0, dp_clip / (nrm + 1e-12))
                g = (G.sum(0) + rng.standard_normal(G.shape[1]).astype(np.float32) * dp_sigma * dp_clip) / bs
            if prox > 0 and w0 is not None:
                g = g + prox * (w - w0)
            w = opt.step(w, g)
    return w


def predict(w, idx, thr=0.0):
    return logits(w, X[idx]) > thr


# ------------------------------------------------------------------ autoencoder (label-free baseline)
def ae_train(w, idx, epochs, seed, lr=1e-3, bs=64):
    rng = np.random.default_rng(seed); w = w.copy(); opt = Adam(len(w), lr)
    for _ in range(epochs):
        perm = rng.permutation(len(idx))
        for b in range(0, len(idx), bs):
            x = X[idx[perm[b:b + bs]]]
            out = forward(w, x, AE_SIZES)[-1]
            w = opt.step(w, _backprop(w, x, (2 * (out - x) / x.size).astype(np.float32), AE_SIZES))
    return w


def ae_err(w, idx):
    x = X[idx]; return ((forward(w, x, AE_SIZES)[-1] - x) ** 2).mean(1)
