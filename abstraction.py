"""Knowledge Abstraction Layer of FSHTI v3: the exact signature schema and abstraction function.

Abstraction function A (run on the gateway once per epoch e, default epoch = 1 day):
  input  W = feature windows the local detector flagged during epoch e (attack or false alarm)
  1. project   z = clip_B(P x),  P = public NF x 16 Gaussian matrix / sqrt(NF), ||z|| <= B
  2. bucket    b(z) = first BUCKET_BITS bits of SimHash(z) under public hyperplanes Q  (data-independent)
  3. release   per bucket: S_b = sum z + N(0, (s B)^2 I),  n_b = count + N(0, s^2)   (Gaussian mechanism)
               emit bucket iff n_b >= T_EMIT; centroid c_b = S_b / max(n_b, 1)
  4. encode    INT8 quantisation of c_b at step QSCALE; 32-bit SimHash of c_b (post-processing)
  Under add/remove-one-window adjacency one window touches exactly one bucket, so one epoch's release is
  a Gaussian mechanism with L2 sensitivity sqrt(B^2 + 1) * (1/s) per unit noise: noise multiplier s.
  Everything after step 3 is post-processing; the bucket id and SimHash add no privacy cost.
"""
import struct, hashlib, numpy as np
from data import X, NF, DEV as DEVNAMES, DV as DVX

PROJ_DIM = 16
P = (np.random.default_rng(12345).standard_normal((NF, PROJ_DIM)) / np.sqrt(NF)).astype(np.float32)
Q = np.random.default_rng(777).standard_normal((PROJ_DIM, 32)).astype(np.float32)   # SimHash hyperplanes
BUCKET_BITS = 8
B_CLIP = 8.0           # clip norm of projected windows
QSCALE = 0.1           # public INT8 quantisation step
T_EMIT = 5.0           # minimum noisy support for a bucket to be released
R0 = 0.75              # public match radius (picked on calibration seed 99 only, results/calib.json)

# ------------------------------------------------------------------ wire format
# ver u8 | kind u8 | devclass u8 | proto u8 | epoch u16 | support u8 | radius u8 | simhash u32 |
# bucket u8 | flags u8 | centroid 16 x i8 | pseudonym 8B | Ed25519 signature 64B (over all previous)
FMT = '<BBBBHBBIBB16b8s'
SIG_BODY = struct.calcsize(FMT)
SIG_WIRE = SIG_BODY + 64
DEVCLASS = {'Danmini_Doorbell': 1, 'Ennio_Doorbell': 1, 'Ecobee_Thermostat': 2, 'Philips_B120N10_Baby_Monitor': 3}


def devclass(name):
    return DEVCLASS.get(name, 4)  # 4 = camera / webcam


def project(x):
    z = x @ P
    n = np.linalg.norm(z, axis=1, keepdims=True)
    return z * np.minimum(1.0, B_CLIP / (n + 1e-12))


def simhash(z, bits=32):
    s = (z @ Q[:, :bits]) > 0
    return (s * (1 << np.arange(bits))).sum(-1).astype(np.uint64)


def bucket(z):
    return (simhash(z, BUCKET_BITS)).astype(np.int64)


def abstract(idx, s, rng, kind=0xFF, dclass=4, epoch=0, pseud=b'\0' * 8, exact=False):
    """A(W) for the windows `idx`. s = noise multiplier (0 = no DP). exact=True reproduces the v1/v2
    behaviour (k-means-free exact bucket centroids, no noise). Returns list of signature dicts."""
    if len(idx) == 0:
        return []
    z = project(X[idx]); b = bucket(z); out = []
    for bb in np.unique(b):
        m = z[b == bb]; S = m.sum(0); n = float(len(m))
        if s > 0:
            S = S + rng.standard_normal(PROJ_DIM) * s * B_CLIP
            n = n + rng.standard_normal() * s
        if n < T_EMIT:
            continue
        c = S / max(n, 1.0)
        cq = np.clip(np.round(c / QSCALE), -127, 127).astype(np.int8)
        out.append(dict(kind=kind, dclass=dclass, epoch=epoch, support=int(min(255, max(0, round(np.log2(max(n, 1)) * 16)))),
                        radius=int(round(R0 / QSCALE / 2)), simhash=int(simhash(cq[None].astype(np.float32) * QSCALE)[0]),
                        bucket=int(bb), cq=cq, pseud=pseud))
    return out


def encode(sig, flags=0):
    return struct.pack(FMT, 1, sig['kind'], sig['dclass'], 6, sig['epoch'] & 0xFFFF, sig['support'], sig['radius'],
                       sig['simhash'] & 0xFFFFFFFF, sig['bucket'], flags, *sig['cq'].tolist(), sig['pseud'])


def decode(buf):
    f = struct.unpack(FMT, buf[:SIG_BODY])
    return dict(ver=f[0], kind=f[1], dclass=f[2], proto=f[3], epoch=f[4], support=f[5], radius=f[6],
                simhash=f[7], bucket=f[8], flags=f[9], cq=np.array(f[10:26], np.int8), pseud=f[26])


def centroid(sig):
    return sig['cq'].astype(np.float32) * QSCALE


_ZALL = None
_WCLS = None


def _cache():
    global _ZALL, _WCLS
    if _ZALL is None:
        _ZALL = project(X).astype(np.float32)
        _WCLS = np.array([devclass(n) for n in DEVNAMES])[DVX]
    return _ZALL, _WCLS


def match(sigs, idx, radius=R0, by_class=True):
    """does each window fall within `radius` of an accepted signature? by_class: a signature applies
    only to windows of devices in the same coarse device class (header field devclass)."""
    if not sigs or len(idx) == 0:
        return np.zeros(len(idx), bool)
    Z, W = _cache(); z = Z[idx]; C = np.stack([centroid(s) for s in sigs])
    d = ((z * z).sum(1)[:, None] - 2 * z @ C.T + (C * C).sum(1)[None]) <= radius * radius
    if by_class:
        wc = W[idx]; sc = np.array([s['dclass'] for s in sigs])
        d &= wc[:, None] == sc[None]
    return d.any(1)


def hamming(a, b):
    return bin(int(a) ^ int(b)).count('1')


def pseudonym(home_key, epoch=None):
    """long-term pseudonym (needed for trust scoring): H(home public key). epoch-rotating variant
    is offered for deployments that drop trust scoring."""
    m = home_key if epoch is None else home_key + struct.pack('<H', epoch)
    return hashlib.sha256(m).digest()[:8]
