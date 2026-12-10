"""E4: explicit DP specification, composed budgets, and utility.
Record-level adjacency: add/remove ONE feature window from a home's data. Mechanisms touching a window:
  (i) DP-SGD inside the home in every FL round while the window is in the rolling training set
      (clip 1.0, batch 64, noise multiplier sigma, q = 64/n, Poisson-sampling accountant approximation);
  (ii) the signature release of the slot in which the window raised an alert: one Gaussian mechanism with
      effective multiplier s/sqrt(2) (sum clipped to B, count scaled by B). Slots are disjoint in time, so a
      window enters at most one release (parallel composition across slots).
Household-level adjacency: add/remove a whole home. DP-FedAvg with clipping C=1, home sampling q_h, central
Gaussian noise z*C on the clipped sum (requires secure aggregation, which rules out trimmed mean / median)."""
import json, numpy as np, dp_accounting as dpa, data as D, fl
from common import *
DELTA = 1e-5
def eps_record(sigma, s, n, rounds, epochs=1, bs=64):
    acc = dpa.rdp.RdpAccountant()
    steps = rounds * epochs * int(np.ceil(n / bs))
    if sigma:
        acc.compose(dpa.PoissonSampledDpEvent(bs / n, dpa.GaussianDpEvent(sigma)), steps)
    if s:
        acc.compose(dpa.GaussianDpEvent(s / np.sqrt(2)))
    return float(acc.get_epsilon(DELTA))
def eps_household(z, q, rounds):
    acc = dpa.rdp.RdpAccountant(); acc.compose(dpa.PoissonSampledDpEvent(q, dpa.GaussianDpEvent(z)), rounds)
    return float(acc.get_epsilon(DELTA))
def z_for(eps, q, rounds):
    lo, hi = 0.3, 200.0
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if eps_household(m, q, rounds) > eps else (lo, m)
    return hi
out = {}
H = D.make_households(0); n = int(np.median([len(h['tr']) for h in H]))
# deployment schedule (stated in the paper): 4 FL rounds/day, 7-day rolling training set -> 28 rounds/window
rec = []
for sigma in [0.0, 0.6, 1.0, 2.0]:
    for s in [0.0, 0.5, 2.0, 8.0]:
        rec.append(dict(sigma=sigma, s=s, n=n, rounds=28, eps=eps_record(sigma, s, n, 28) if (sigma or s) else float('inf')))
        print(rec[-1], flush=True)
out['record_budget'] = rec
# record-level DP-SGD utility (30 rounds, as in E1)
ut = []
for sigma in [0.6, 1.0, 2.0]:
    m = []
    for seed in [0, 1]:
        Hs = D.make_households(seed); w = fl.run(Hs, 30, seed, rule='trimmed', C=1.0, lr=3e-3, dp_sigma=sigma)
        m.append(fl.eval_global(w, Hs))
    ut.append(dict(sigma=sigma, eps_30rounds=eps_record(sigma, 0, n, 30), **{k: float(np.mean([x[k] for x in m])) for k in m[0]}))
    print(ut[-1], flush=True)
out['record_utility'] = ut
# household-level: noise multiplier needed and emulated utility for federations of N homes
hh = []
for N in [24, 1000, 10000, 100000]:
    q = 1.0 if N == 24 else 0.1
    for eps in [3.0, 8.0]:
        z = z_for(eps, q, 30); m = []
        for seed in [0, 1]:
            Hs = D.make_households(seed)
            w = fl.run(Hs, 30, seed, C=1.0, lr=3e-3, central_sigma=z, n_virtual=max(int(q * N), 24))
            m.append(fl.eval_global(w, Hs))
        hh.append(dict(N=N, q=q, eps=eps, z=z, noise_to_clip=z / max(q * N, 24), **{k: float(np.mean([x[k] for x in m])) for k in m[0]}))
        print(hh[-1], flush=True)
out['household'] = hh
json.dump(out, open('results/res_e4.json', 'w'), indent=1)
