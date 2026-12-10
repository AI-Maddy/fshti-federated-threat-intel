"""E2: closed loop on an operation stream with a novel Mirai campaign.
Homes have only ever labelled Gafgyt subtypes. The enforcing local detector is the isolated MLP; a local
autoencoder (label-free) acts as an anomaly sensor whose alerts, together with the MLP's, feed the abstraction
layer, so the shared alerts include false alarms. During the operation period (file position .70-.85) every home streams its own
benign windows; the n 'reporting' homes are also hit by all Mirai subtypes. Every home abstracts its alert
windows (no labels) into signatures; the cloud corroborates them (m=1 provisional tier, m=2 enforced tier) and
distributes them. Scored on position .85-1.0 in the NON-reporting homes: Mirai TPR, benign FPR, and the
false-positive amplification factor FPR(with signatures)/FPR(local only)."""
import json, time, numpy as np, data as D, nn, fl, abstraction as A, cloud
from common import *
SEEDS = [0, 1, 2]; NS = [0, 1, 2, 3, 4, 6]; R0 = 30
out = []
def ev(pred_fn, homes, H):
    t, f = [], []
    for i in homes:
        te = H[i]['te_ev']; y = D.Y[te]; p = pred_fn(i, te); mm = np.isin(y, D.MIRAI)
        if mm.sum() == 0: continue
        t.append(p[mm].mean()); f.append(p[y == 0].mean())
    return float(np.mean(t)), float(np.mean(f))
for seed in SEEDS:
    t0 = time.time(); H = D.make_households(seed, att_pool=D.GAFGYT); rng = np.random.default_rng(seed + 1)
    for h in H:
        h['te_ev'] = D.TE_EV[np.isin(D.DV[D.TE_EV], h['devs'])]
        h['op_ben'] = D.TE_OP[np.isin(D.DV[D.TE_OP], h['devs']) & (D.Y[D.TE_OP] == 0)]
        h['op_mirai'] = D.TE_OP[np.isin(D.DV[D.TE_OP], h['devs']) & np.isin(D.Y[D.TE_OP], D.MIRAI)]
    iso = isolated(H, seed); aes = [ae_local(h['tr'], seed * 100 + i) for i, h in enumerate(H)]
    alert = lambda i, ix: nn.predict(iso[i], ix) | (nn.ae_err(aes[i][0], ix) > aes[i][1])
    loc = lambda i, ix: nn.predict(iso[i], ix)
    def checked(sigs, i):
        # local benign-consistency check at the receiving gateway: drop a signature that matches >= 1% of the
        # home's own recent windows that its local detector considers benign (no data leaves the home)
        ob = H[i]['op_ben']; ob = ob[~loc(i, ob)]
        return [g for g in sigs if A.match([g], ob).mean() < 0.01]
    g0 = fl.run(H, R0, seed, rule='trimmed', C=1.0, lr=3e-3)
    order = [i for i in np.random.default_rng(seed + 99).permutation(len(H)) if len(H[i]['op_mirai'])]
    for n in NS:
        rep = set(order[:n]); rest = [i for i in range(len(H)) if i not in rep and len(H[i]['op_mirai'])]
        sigs, own, alerts = [], [], {}
        for i, h in enumerate(H):
            stream = np.concatenate([h['op_ben'], h['op_mirai']]) if i in rep else h['op_ben']
            al = stream[alert(i, stream)]; alerts[i] = al
            for d in h['devs']:
                g = A.abstract(al[D.DV[al] == d], S_SIG, rng, dclass=A.devclass(D.DEV[d])); sigs += g; own += [i] * len(g)
        enf, prov = cloud.corroborate(sigs, own, m=2, provisional=True)
        row = dict(seed=seed, n=n, emitted=len(sigs), enforced=len(enf), provisional=len(prov),
                   fp_alert_rate=float(np.mean([len(alerts[i]) / max(len(H[i]['op_ben']), 1) for i in range(len(H)) if i not in rep])))
        row['local'] = ev(loc, rest, H)
        row['local+enf'] = ev(lambda i, ix: loc(i, ix) | A.match(enf, ix), rest, H)
        row['local+prov'] = ev(lambda i, ix: loc(i, ix) | A.match(enf + prov, ix), rest, H)
        ck = {i: checked(enf, i) for i in rest}; ckp = {i: checked(enf + prov, i) for i in rest}
        row['local+enf+check'] = ev(lambda i, ix: loc(i, ix) | A.match(ck[i], ix), rest, H)
        row['local+prov+check'] = ev(lambda i, ix: loc(i, ix) | A.match(ckp[i], ix), rest, H)
        row['fl_pre'] = ev(lambda i, ix: nn.predict(g0, ix), rest, H)
        row['fl_pre+enf+check'] = ev(lambda i, ix: nn.predict(g0, ix) | A.match(ck[i], ix), rest, H)
        if n:
            # federated path: reporters add their alert windows as pseudo-labelled attacks; k more rounds
            lab = {}
            idx = [np.concatenate([h['tr'], alerts[i]]) if i in rep else h['tr'] for i, h in enumerate(H)]
            for k in [1, 5]:
                gk = fl_cont = None
                yb = D.Y  # pseudo labels: alert windows of reporters are treated as attacks
                Yorig = D.Y.copy()
                for i in rep: D.Y[alerts[i]] = np.where(D.Y[alerts[i]] == 0, 1, D.Y[alerts[i]])
                gk = fl.run(H, k, seed, rule='trimmed', C=1.0, w0=g0, idx=idx, lr=3e-3)
                D.Y[:] = Yorig
                row[f'fl_k{k}'] = ev(lambda i, ix: nn.predict(gk, ix), rest, H)
        out.append(row); print(row, flush=True)
    print('seed', seed, round(time.time() - t0), flush=True)
json.dump(out, open('results/res_e2.json', 'w'), indent=1)
