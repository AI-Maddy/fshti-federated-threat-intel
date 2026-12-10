"""FSHTI v3 data layer. Real N-BaIoT traffic (Meidan et al. 2018, UCI #442, CC BY 4.0).

We use the 59,000-row per-device sample `nbaiot_small.npz` (9 devices; up to 3,000 benign rows and
400 rows per attack subtype per device, sampled uniformly over each capture file). The sample was
stored as float16, which overflowed the 40 variance/covariance statistics; those columns are dropped,
leaving 75 of the 115 Kitsune statistics. Each row is one damped-window statistic vector.
Train/test split is temporal per file: position in file < 0.7 -> train pool, >= 0.7 -> test pool.
"""
import os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
_CAND = [os.path.join(HERE, 'data', 'nbaiot_small.npz')]
PATH = os.environ.get('NBAIOT_SMALL') or next((c for c in _CAND if os.path.exists(c)), _CAND[0])

_D = np.load(PATH)
_X = _D['X'].astype(np.float32)
KEEP = np.isfinite(_X).all(0)
DEV = [str(s) for s in _D['devices']]
CLS = [str(s) for s in _D['classes']]
ATT = list(range(1, len(CLS)))
MIRAI = [i for i, c in enumerate(CLS) if c.startswith('mirai')]
GAFGYT = [i for i, c in enumerate(CLS) if c.startswith('gafgyt')]


def tf(x):  # stateless signed-log transform: no normalisation statistics leave a home
    return np.sign(x) * np.log1p(np.abs(x))


X = tf(_X[:, KEEP]).astype(np.float32)
Y = _D['y'].astype(np.int64)
DV = _D['d'].astype(np.int64)
POS = _D['pos'].astype(np.float32)
NF = X.shape[1]
TR = np.where(POS < 0.7)[0]
TE = np.where(POS >= 0.7)[0]
NO_MIRAI_DEV = [d for d in range(len(DEV)) if not np.any((DV == d) & np.isin(Y, MIRAI))]


def make_households(seed, H=24, dev_per_home=3, att_per_home=2, att_pool=None):
    """Each home owns 3 distinct device types (each type in H*3/9 homes, disjoint shards of that
    device's train pool). Each home has observed (labelled) only `att_per_home` attack subtypes that
    its devices actually exhibit (non-IID label skew). Test set = test pool of the home's devices."""
    rng = np.random.default_rng(seed)
    nd = len(DEV); per_dev = H * dev_per_home // nd
    homes_dev = np.concatenate([rng.permutation(nd).reshape(3, 3) for _ in range(H // 3)])
    pool = ATT if att_pool is None else att_pool
    shards = {}
    for d in range(nd):
        for c in range(len(CLS)):
            idx = TR[(DV[TR] == d) & (Y[TR] == c)].copy(); rng.shuffle(idx)
            shards[(d, c)] = np.array_split(idx, per_dev)
    ptr = {d: 0 for d in range(nd)}
    homes = []
    for h in range(H):
        devs = [int(x) for x in homes_dev[h]]
        avail = [c for c in pool if any(len(shards[(d, c)][0]) for d in devs)]
        seen = sorted(rng.choice(avail, min(att_per_home, len(avail)), replace=False).tolist()) if att_per_home else []
        sh = {}
        for d in devs:
            sh[d] = ptr[d]; ptr[d] += 1
        tr = np.concatenate([shards[(d, 0)][sh[d]] for d in devs] + [shards[(d, c)][sh[d]] for d in devs for c in seen])
        te = TE[np.isin(DV[TE], devs)]
        homes.append(dict(id=h, devs=devs, seen=seen, tr=tr, te=te, shard=sh, shards=shards))
    return homes


def home_idx(home, classes):
    """train indices of the home's own devices for the given classes"""
    return np.concatenate([home['shards'][(d, c)][home['shard'][d]] for d in home['devs'] for c in classes])


def metrics(pred, idx, seen):
    y = Y[idx]; ben = y == 0; att = y > 0
    unseen = att & ~np.isin(y, seen); seen_m = np.isin(y, seen)
    tp = (pred & att).sum(); fp = (pred & ben).sum(); fn = (~pred & att).sum()
    return dict(f1=float(2 * tp / max(2 * tp + fp + fn, 1)), fpr=float(pred[ben].mean()),
                tpr=float(pred[att].mean()),
                tpr_seen=float(pred[seen_m].mean()) if seen_m.any() else np.nan,
                tpr_unseen=float(pred[unseen].mean()) if unseen.any() else np.nan)


def avg(ms):
    return {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}

# operation / evaluation halves of the test pool, for closed-loop experiments: alerts raised during the
# operation period (file position 0.70-0.85) drive the loop; detection is scored on 0.85-1.0 only.
TE_OP = TE[POS[TE] < 0.85]
TE_EV = TE[POS[TE] >= 0.85]
