"""Export an INT8-quantised FSHTI detector, the public projection, test windows, accepted signatures and an
Ed25519-signed bundle to mcu/model.h for the MCU kit. Also writes the float reference predictions."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import data as D, nn, abstraction as A, cloud
from common import isolated, home_signatures, S_SIG
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization

H = D.make_households(0)
w = isolated(H[:1], 0)[0]
p = nn.unflat(w, nn.SIZES)


def q(a):
    s = float(np.abs(a).max() / 127) or 1.0
    return np.clip(np.round(a / s), -127, 127).astype(np.int8), s


XS = 8.0 / 127                                 # public input scale: signed-log features lie in [-8, 8]
_te = H[0]['te']                               # 128 benign + 128 attack test windows of home 0 (seeded)
_r = np.random.default_rng(1)
te = np.sort(np.concatenate([_r.choice(_te[D.Y[_te] == 0], 128, replace=False),
                             _r.choice(_te[D.Y[_te] != 0], 128, replace=False)]))
xq = np.clip(np.round(D.X[te] / XS), -127, 127).astype(np.int8)
rng = np.random.default_rng(0)
sigs, own = [], []
for i, h in enumerate(H):
    g = home_signatures(h, S_SIG, rng); sigs += g; own += [i] * len(g)
acc = cloud.corroborate(sigs, own, m=2)[0][:32]
L = []


def arr(name, a, t):
    a = np.asarray(a)
    vals = ','.join((repr(float(v)) + 'f') if t == 'float' else str(int(v)) for v in a.ravel())
    L.append(f'static const {t} {name}[{a.size}] = {{{vals}}};')


for k in range(3):
    wq, ws = q(p[2 * k])
    arr(f'W{k}', wq.T.copy(), 'int8_t')        # row-major [out][in]
    arr(f'B{k}', p[2 * k + 1], 'float')
    L.append(f'static const float WS{k} = {ws!r}f;')
Pq, ps = q(A.P)
arr('PROJ', Pq.T.copy(), 'int8_t')
L.append(f'static const float PS = {ps!r}f;')
L.append(f'static const float XS = {XS!r}f; static const float QSCALE = {A.QSCALE!r}f; static const float R0 = {A.R0!r}f;')
arr('XTEST', xq, 'int8_t')
L.append(f'#define NTEST {len(te)}')
arr('SIGC', np.stack([g['cq'] for g in acc]), 'int8_t')
arr('SIGCLS', np.array([g['dclass'] for g in acc]), 'uint8_t')
L.append(f'#define NSIG {len(acc)}')
k = Ed25519PrivateKey.generate()
body = bytes(rng.integers(0, 256, 8 + A.SIG_BODY * len(acc), dtype=np.uint8))
sig = k.sign(body)
pub = k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
arr('BUNDLE', np.frombuffer(body, np.uint8), 'uint8_t')
arr('BSIG', np.frombuffer(sig, np.uint8), 'uint8_t')
arr('CPUB', np.frombuffer(pub, np.uint8), 'uint8_t')
L.append(f'#define BUNDLE_LEN {len(body)}')
open(os.path.join(HERE, 'model.h'), 'w').write('#include <stdint.h>\n' + '\n'.join(L) + '\n')
ref = (nn.logits(w, xq.astype(np.float32) * XS) > 0).astype(int)
np.savetxt(os.path.join(HERE, 'ref_pred.txt'), ref, fmt='%d')
open(os.path.join(HERE, 'board', 'ref_pred.h'), 'w').write(
    '/* Float-reference predictions for the 256 test windows in model.h (generated from ref_pred.txt by export.py). */\n'
    f'#define FSHTI_NREF {len(ref)}\nstatic const uint8_t REF_PRED[{len(ref)}] = {{' + ','.join(map(str, ref)) + '};\n')
print('exported', len(acc), 'signatures; bundle', len(body), 'B')
