"""E7: event-rate / timing side channel (SIMULATED occupancy; the false-alarm rate is the measured one).
N-BaIoT has no occupancy labels, so occupancy and traffic volume are simulated: 60 days per home, occupied
hours follow a weekday routine (away 08-18 with prob. 0.85, else home) plus 10% random away-days. Benign windows
per hour = 60 + 240*occupied (devices are busier when people are home). Each window raises a false alarm with
the measured operation-period alert rate of the local detectors (res_e2.json, fp_alert_rate).
Releases seen by the honest-but-curious cloud:
  'v1 per-event'   : one timestamped signature per alert (the rejected design)
  'slot D, DP'     : one release per fixed slot of D hours; a bucket is emitted iff noisy count >= T_EMIT
                     (Gaussian noise multiplier s), so the cloud sees only how many buckets were emitted per slot.
Attacker: knows the whole model (strongest case); picks the per-hour (or per-day) threshold that maximises
balanced accuracy on 20 shadow homes and applies it to 20 target homes. Chance = 0.5."""
import json, numpy as np
FP = float(np.mean([r['fp_alert_rate'] for r in json.load(open('results/res_e2.json'))]))
T_EMIT = 5.0; BUCKETS = 6   # alerts spread over a few LSH buckets (measured median in E2 is ~2-3 per device)
def home(rng, days=60):
    occ = np.ones((days, 24), bool)
    for d in range(days):
        if d % 7 < 5 and rng.random() < 0.85: occ[d, 8:18] = False
        if rng.random() < 0.10: occ[d, :] = False
    lam = 60 + 240 * occ
    return occ, rng.poisson(lam * FP)
CAP = 4   # padded mode: exactly CAP entries per slot (real ones first, the rest indistinguishable dummies)
DROPPED = []
def release(al, slot, s, rng, pad=False):
    days = al.shape[0]; flat = al.ravel(); n = int(np.ceil(flat.size / slot))
    cnt = np.array([flat[k * slot:(k + 1) * slot].sum() for k in range(n)])
    if s is None:
        return cnt                                   # per-event: exact counts (and times) are visible
    em = np.zeros(n)
    for k in range(n):
        split = rng.multinomial(cnt[k], np.ones(BUCKETS) / BUCKETS)
        em[k] = ((split + rng.standard_normal(BUCKETS) * s) >= T_EMIT).sum()
    if pad:
        DROPPED.append(float(np.maximum(em - CAP, 0).sum() / max(em.sum(), 1)))
        return np.full(n, CAP)
    return em
def feats(obs, slot, hours):
    return np.repeat(obs, slot)[:hours]
def best_thr(x, y):
    best = (0.5, 0)
    for t in np.unique(x):
        p = x >= t; ba = 0.5 * (p[y].mean() + (~p[~y]).mean())
        best = max(best, (ba, t), key=lambda z: z[0]); 
    return best
out = []
rng = np.random.default_rng(0)
for name, slot, s, pad in [('v1 per-event', 1, None, False), ('slot 1 h, DP', 1, 2.0, False), ('slot 6 h, DP', 6, 2.0, False),
                           ('slot 24 h, DP', 24, 2.0, False), ('slot 1 h, DP, padded', 1, 2.0, True)]:
    DROPPED.clear()
    res = {}
    for task in ['hourly occupancy', 'away day']:
        X = {}; Y = {}
        for part in ['shadow', 'target']:
            xs, ys = [], []
            for _ in range(20):
                occ, al = home(rng); obs = release(al, slot, s, rng, pad)
                f = feats(obs, slot, occ.size)
                if task == 'hourly occupancy':
                    xs.append(f); ys.append(occ.ravel())
                else:
                    xs.append(f.reshape(-1, 24).sum(1)); ys.append(~occ.any(1))
            X[part] = np.concatenate(xs); Y[part] = np.concatenate(ys)
        ba, t = best_thr(X['shadow'], Y['shadow'] if task == 'hourly occupancy' else ~Y['shadow'])
        p = X['target'] >= t; yt = Y['target'] if task == 'hourly occupancy' else ~Y['target']
        res[task] = float(0.5 * (p[yt].mean() + (~p[~yt]).mean()))
    out.append(dict(release=name, slot_h=slot, s=s, padded=pad, dropped_frac=float(np.mean(DROPPED)) if DROPPED else 0.0,
                    uplink_entries_per_day=24 / slot * CAP if pad else None, **res)); print(out[-1], flush=True)
json.dump(dict(fp_alert_rate=FP, cap=CAP, rows=out), open('results/res_e7.json', 'w'), indent=1)
