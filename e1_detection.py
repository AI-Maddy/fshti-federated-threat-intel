"""E1: detection under non-IID exposure: isolated, established federated baselines, FSHTI (5 seeds)."""
import json, time, sys, numpy as np, data as D, nn, fl, abstraction as A, cloud
from common import *
SEEDS = [0, 1, 2, 3, 4]; R = 30
res = {}
def add(k, v): res.setdefault(k, []).append(v)
for seed in SEEDS:
    t = time.time(); H = D.make_households(seed); rng = np.random.default_rng(seed)
    iso = isolated(H, seed)
    add('Isolated MLP', D.avg([D.metrics(nn.predict(w, h['te']), h['te'], h['seen']) for w, h in zip(iso, H)]))
    aes = [ae_local(h['tr'], seed * 100 + i) for i, h in enumerate(H)]
    add('Isolated AE [N-BaIoT]', D.avg([D.metrics(nn.ae_err(w, h['te']) > th, h['te'], h['seen']) for (w, th), h in zip(aes, H)]))
    wa, tha = fed_ae(H, R, seed)
    add('FedAvg-AE [DIoT-style]', D.avg([D.metrics(nn.ae_err(wa, h['te']) > th, h['te'], h['seen']) for th, h in zip(tha, H)]))
    wf = fl.run(H, R, seed, rule='mean', lr=3e-3); add('FedAvg-MLP [Rey et al.]', fl.eval_global(wf, H))
    wp = fl.run(H, R, seed, rule='mean', prox=0.01, lr=3e-3); add('FedProx-MLP', fl.eval_global(wp, H))
    ws = fl.run(H, R, seed, rule='trimmed', C=1.0, lr=3e-3); add('FSHTI-FL (clip+trim)', fl.eval_global(ws, H))
    sigs, own = [], []
    for i, h in enumerate(H):
        g = home_signatures(h, S_SIG, rng); sigs += g; own += [i] * len(g)
    acc, _ = cloud.corroborate(sigs, own, m=2)
    add('Isolated MLP + signatures', D.avg([D.metrics(nn.predict(w, h['te']) | A.match(acc, h['te']), h['te'], h['seen']) for w, h in zip(iso, H)]))
    add('FSHTI full (FL + signatures)', fl.eval_global(ws, H, extra=lambda h: A.match(acc, h['te'])))
    # receiving-gateway benign-consistency check against the home's own benign training windows
    ck = {h['id']: [g for g in acc if A.match([g], h['tr'][D.Y[h['tr']] == 0]).mean() < 0.01] for h in H}
    add('Isolated MLP + signatures + check', D.avg([D.metrics(nn.predict(w, h['te']) | A.match(ck[h['id']], h['te']), h['te'], h['seen']) for w, h in zip(iso, H)]))
    add('FSHTI full + check', fl.eval_global(ws, H, extra=lambda h: A.match(ck[h['id']], h['te'])))
    wc = nn.train(nn.init(seed=seed)[0], np.concatenate([h['tr'] for h in H]), 10, seed)
    add('Centralised (raw export)', fl.eval_global(wc, H))
    add('_sig', dict(emitted=len(sigs), accepted=len(acc), per_home=len(sigs) / len(H)))
    print(seed, round(time.time() - t), {k: round(v[-1].get('tpr_unseen', 0), 3) for k, v in res.items() if k[0] != '_'}, flush=True)
json.dump(res, open('results/res_e1.json', 'w'), indent=1)
for k, v in res.items():
    if k[0] == '_': print(k, v); continue
    print(f"{k:32s}", '  '.join(f"{m}={np.mean([x[m] for x in v]):.4f}±{np.std([x[m] for x in v]):.4f}" for m in v[0]))
