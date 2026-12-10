"""Pick the public signature constants (R0, LINK) on calibration seed 99 only."""
import numpy as np, json, data as D, nn, abstraction as A, cloud
H = D.make_households(99)
base = D.avg([D.metrics(nn.predict(w, h['te']), h['te'], h['seen']) for w, h in zip(iso, H)]) if False else None
iso = [nn.train(nn.init(seed=i)[0], h['tr'], 15, 9900 + i) for i, h in enumerate(H)]
rng = np.random.default_rng(0)
rows = []
for s in [0.0, 0.25, 0.5, 1.0]:
    sigs, own = [], []
    for i, h in enumerate(H):
        for c in h['seen']:
            ix = h['tr'][D.Y[h['tr']] == c]
            for d in h['devs']:
              for g in A.abstract(ix[D.DV[ix]==d], s, rng, kind=c, dclass=A.devclass(D.DEV[d])):
                sigs.append(g); own.append(i)
    for link in [1.5]:
        cloud.LINK = link
        acc, _ = cloud.corroborate(sigs, own, m=2)
        for r0 in [0.5, 0.75, 1.0]:
            ms = [D.metrics(nn.predict(w, h['te']) | A.match(acc, h['te'], r0), h['te'], h['seen']) for w, h in zip(iso, H)]
            a = D.avg(ms); rows.append(dict(s=s, link=link, r0=r0, n=len(sigs), acc=len(acc), **a))
            print({k:(round(v,4) if isinstance(v,float) else v) for k,v in rows[-1].items()}, flush=True)
json.dump(rows, open('results/calib.json', 'w'), indent=1)

print('iso',D.avg([D.metrics(nn.predict(w, h['te']), h['te'], h['seen']) for w, h in zip(iso, H)]))
