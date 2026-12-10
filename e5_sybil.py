"""E5: Sybil and coordinated poisoning.
(A) signature injection: K attacker identities upload signatures built from BENIGN windows of a target device
    (taken from public data), aiming to make honest homes block their own benign traffic.
    D0 unauthenticated pseudonyms (Sybils are free) | D1 enrolled identities, corroboration m=2 |
    D2 D1 + trust weighting (new identities weigh 0.25; +0.25 per epoch in which they echo a corroborated
    signature, i.e. an adaptive attacker farms trust) | D3 D2 + receiving-gateway benign-consistency check
    (cumulative: newly received signatures are applied only while their union matches < 1% of the home's own
    benign windows) with complaint-based revocation (>= 2 complaining homes revoke and punish supporters).
(B) model poisoning with K colluding clients (label-flip x10, ALIE) against trimmed mean and median."""
import json, numpy as np, data as D, nn, fl, abstraction as A, cloud
from common import *
out = {'inject': [], 'fl': []}
SEEDS = [0, 1, 2]
for seed in SEEDS:
    H = D.make_households(seed); rng = np.random.default_rng(seed + 3)
    iso = isolated(H, seed)
    honest, own = [], []  # owners as strings
    for i, h in enumerate(H):
        g = home_signatures(h, S_SIG, rng); honest += g; own += [f'h{i}'] * len(g)
    for tgt in range(len(D.DEV)):
        victims = [i for i, h in enumerate(H) if tgt in h['devs']]
        # attacker material: benign windows of the target device from a shard no victim owns (public data)
        pub = D.TR[(D.DV[D.TR] == tgt) & (D.Y[D.TR] == 0)]
        for K in [1, 2, 4, 8, 16]:
            mal, mown = [], []
            for k in range(K):
                sub = rng.choice(pub, 120, replace=False)
                g = A.abstract(sub, S_SIG, rng, dclass=A.devclass(D.DEV[tgt])); mal += g; mown += [f'm{k}'] * len(g)
            allsig = honest + mal
            allown = own + mown
            res = dict(seed=seed, target=D.DEV[tgt], K=K)
            def fpr_with(acc_list, check):
                f = []
                for i in victims:
                    h = H[i]; te = h['te'][(D.DV[h['te']] == tgt) & (D.Y[h['te']] == 0)]
                    sigs = acc_list
                    if check:
                        ben = h['tr'][D.Y[h['tr']] == 0]; keep = []
                        for g in sigs:
                            if A.match(keep + [g], ben).mean() < 0.01: keep.append(g)
                        sigs = keep
                    f.append(float((nn.predict(iso[i], te) | A.match(sigs, te)).mean()))
                return float(np.mean(f))
            res['fpr_none'] = fpr_with([], False)
            res['fpr_honest_only_check'] = fpr_with(cloud.corroborate(honest, own, m=2)[0], True)
            # D0: Sybils are free, so a single compromised home can present m identities -> always accepted
            res['D0_accepted'] = True
            acc1 = cloud.corroborate(allsig, allown, m=2)[0]
            mal_acc1 = [g for g in acc1 if any(g is x for x in mal)]
            res['D1_accepted'] = len(mal_acc1) > 0; res['D1_fpr'] = fpr_with(acc1, False)
            for epochs_farmed in [0, 3]:
                tw = {f'm{k}': min(1.0, 0.25 + 0.25 * epochs_farmed) for k in range(K)}
                acc2 = cloud.corroborate(allsig, allown, m=2, trust=tw)[0]
                mal2 = [g for g in acc2 if any(g is x for x in mal)]
                res[f'D2_farm{epochs_farmed}_accepted'] = len(mal2) > 0
                res[f'D2_farm{epochs_farmed}_fpr'] = fpr_with(acc2, False)
                res[f'D3_farm{epochs_farmed}_fpr'] = fpr_with(acc2, True)
            out['inject'].append(res)
        print(seed, D.DEV[tgt], [(r['K'], r['D1_accepted'], round(r['D1_fpr'], 3), r['D2_farm0_accepted'], round(r['D3_farm3_fpr'], 3)) for r in out['inject'][-5:]], flush=True)
for seed in SEEDS[:2]:
    H = D.make_households(seed)
    for attack in ['flip', 'alie']:
        for K in [0, 2, 4, 6, 8, 12]:
            # K colluders are extra clients (Sybils) or compromised homes; clients = 24 honest + K
            Hs = H + [H[j % 24] for j in range(K)]; mal = set(range(24, 24 + K))
            for rule in ['mean', 'trimmed', 'median']:
                w = fl.run(Hs, 20, seed, rule=rule, C=1.0, malicious=mal, attack=attack, lr=3e-3)
                r = dict(seed=seed, attack=attack, K=K, frac=K / (24 + K), rule=rule, **fl.eval_global(w, H))
                out['fl'].append(r); print('FL', attack, K, rule, round(r['tpr'], 3), round(r['fpr'], 3), flush=True)
json.dump(out, open('results/res_e5.json', 'w'), indent=1)
