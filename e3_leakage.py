"""E3: measured inference attacks by the honest-but-curious cloud (leakage model, Sec. IV of the paper).
 (a) membership inference on a home's released model delta (loss-difference attack)
 (b) device-inventory (property) inference from deltas, attacker trains on shadow homes built from public data
 (c) device-model inference from signature centroids (devclass header removed), shadow-trained kNN
Defences: record-level DP-SGD (sigma), household-level noise on the clipped delta, aggregate-only release."""
import json, time, numpy as np, data as D, nn, fl, abstraction as A
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score
out = {}

def bce(w, idx):
    z = nn.logits(w, D.X[idx]); y = (D.Y[idx] > 0).astype(np.float32)
    return np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))

# ---------------- (a) membership inference
H = D.make_households(0); w0 = fl.run(H, 10, 0, rule='trimmed', C=1.0, lr=3e-3)
rng = np.random.default_rng(0); res = []
for dp in [None, 0.6, 1.0, 2.0]:
    for ep in [1, 5]:
        aucs = []
        for i, h in enumerate(H[:12]):
            wl = nn.train(w0, h['tr'], ep, 50 + i, lr=3e-3, dp_sigma=dp)
            # non-members: same devices and classes, other homes' shards
            non = np.concatenate([h['shards'][(d, c)][(h['shard'][d] + 1) % 8] for d in h['devs'] for c in [0] + h['seen']])
            mem = h['tr']; k = min(len(mem), len(non)); mem = rng.choice(mem, k, False); non = rng.choice(non, k, False)
            sc = np.concatenate([bce(w0, mem) - bce(wl, mem), bce(w0, non) - bce(wl, non)])
            aucs.append(roc_auc_score(np.r_[np.ones(k), np.zeros(k)], sc))
        res.append(dict(dp_sigma=dp, local_epochs=ep, auc=float(np.mean(aucs)), auc_sd=float(np.std(aucs))))
        print('MIA', res[-1], flush=True)
out['mia'] = res

# ---------------- (b) device-inventory inference from one round's delta
def deltas(seeds, defence, sig):
    Xd, Yd = [], []
    for sd in seeds:
        Hs = D.make_households(sd); rr = np.random.default_rng(sd)
        for i, h in enumerate(Hs):
            if defence == 'dpsgd':
                d = nn.train(w0, h['tr'], 1, sd * 100 + i, lr=3e-3, dp_sigma=sig) - w0
            else:
                d = fl.clip(nn.train(w0, h['tr'], 1, sd * 100 + i, lr=3e-3) - w0, 1.0)
                if defence == 'hh_noise':
                    d = d + rr.standard_normal(len(d)).astype(np.float32) * sig
            Xd.append(d); y = np.zeros(len(D.DEV)); y[h['devs']] = 1; Yd.append(y)
    return np.array(Xd), np.array(Yd)
res = []
conds = [('none', 0), ('dpsgd', 1.0), ('dpsgd', 2.0), ('hh_noise', 0.01), ('hh_noise', 0.05), ('hh_noise', 0.2)]
for defence, sig in conds:
    Xs, Ys = deltas(range(100, 110), defence, sig); Xt, Yt = deltas([0, 1, 2], defence, sig)
    accs = []; aucs = []
    for d in range(len(D.DEV)):
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(Xs, Ys[:, d])
        p = clf.predict_proba(Xt)[:, 1]; aucs.append(roc_auc_score(Yt[:, d], p))
    res.append(dict(defence=defence, sigma=sig, auc=float(np.mean(aucs)), auc_per_device=dict(zip(D.DEV, map(float, aucs)))))
    print('PROP', defence, sig, round(res[-1]['auc'], 3), flush=True)
# aggregate-only: the attacker sees the mean of all homes' deltas -> per-home label is not identifiable;
# report the chance level explicitly
out['property'] = res

# ---------------- (c) device-model inference from signature centroids
def sigset(seeds, s):
    Z, yd = [], []
    for sd in seeds:
        Hs = D.make_households(sd); rr = np.random.default_rng(sd)
        for h in Hs:
            for c in h['seen'] + [0]:                   # 0: false-alarm-like signatures of benign traffic
                for d in h['devs']:
                    ix = h['shards'][(d, c)][h['shard'][d]]
                    for g in A.abstract(ix, s, rr):
                        Z.append(A.centroid(g)); yd.append(d)
    return np.array(Z), np.array(yd)
res = []
for s in [0.0, 0.5, 1.0, 2.0, 4.0]:
    Zs, ys = sigset(range(100, 106), s); Zt, yt = sigset([0, 1, 2], s)
    knn = KNeighborsClassifier(5).fit(Zs, ys); acc = float((knn.predict(Zt) == yt).mean())
    cls = np.array([A.devclass(D.DEV[v]) for v in yt]); clsp = np.array([A.devclass(D.DEV[v]) for v in knn.predict(Zt)])
    prior = float(np.bincount(yt).max() / len(yt))
    res.append(dict(s=s, n_test=len(yt), device_acc=acc, devclass_acc=float((cls == clsp).mean()), majority=prior))
    print('SIG', res[-1], flush=True)
out['signature'] = res
json.dump(out, open('results/res_e3.json', 'w'), indent=1)
