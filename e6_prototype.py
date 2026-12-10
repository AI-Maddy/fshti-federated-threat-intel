"""E6: closed-loop prototype under outages. A Mirai campaign starts at t=0 in one home and reaches 5 more
homes at random times within 2 h; all other Mirai-susceptible homes are hit at uniform random times within
48 h. We measure, per release slot length and outage regime:
  propagation delay = time from first infection until a recipient holds an enforced signature covering >= 50%
  of its Mirai windows; fraction of homes infected before they were protected; uplink/downlink bytes;
  rejected (replayed/tampered) bundles. Baselines: isolated detection (never protected) and a federated-only
  loop (protection at the first 6-hourly FL round after >= 2 homes report, model download included)."""
import json, time, numpy as np, data as D, nn, fl, abstraction as A
from common import *
from proto import *
HOR = 48.0
MIRAI_PER_H = 400   # Mirai windows per infected home per hour (resampled from the operation-period pool)
out = []
import sys
SEEDS = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
for seed in SEEDS:
    H = D.make_households(seed, att_pool=D.GAFGYT); rng0 = np.random.default_rng(seed)
    iso = isolated(H, seed); aes = [ae_local(h['tr'], seed * 100 + i) for i, h in enumerate(H)]
    sus = [i for i, h in enumerate(H) if any(np.isin(D.Y[h['te']], D.MIRAI))]
    ev_m = {i: D.TE_EV[np.isin(D.DV[D.TE_EV], H[i]['devs']) & np.isin(D.Y[D.TE_EV], D.MIRAI)] for i in sus}
    op_m = {i: D.TE_OP[np.isin(D.DV[D.TE_OP], H[i]['devs']) & np.isin(D.Y[D.TE_OP], D.MIRAI)] for i in sus}
    op_b = {i: D.TE_OP[np.isin(D.DV[D.TE_OP], H[i]['devs']) & (D.Y[D.TE_OP] == 0)] for i in range(len(H))}
    for slot_h in [0.25, 1.0, 6.0, 24.0]:
        for p_out, cloud_out in [(0.0, False), (0.05, False), (0.2, False), (0.05, True)]:
            rng = np.random.default_rng(seed * 7 + int(slot_h * 60) + int(p_out * 100) + cloud_out)
            homes = [Home(h, iso[i], aes[i], rng) for i, h in enumerate(H)]
            C = Cloud({hm.pseud: hm.pub for hm in homes}); net = Net(rng)
            outs = [outage_schedule(rng, HOR + 24, p_out) for _ in homes]
            cdown = [(0.0, 6.0)] if cloud_out else []
            order = list(rng.permutation(sus)); first = order[0]
            t_inf = {first: 0.0}
            for j in order[1:6]: t_inf[j] = float(rng.uniform(0, 2))
            for j in order[6:]: t_inf[j] = float(rng.uniform(0, HOR))
            # each slot: homes stream benign windows (+ Mirai once infected), raise alerts, upload at slot end
            nslots = int(np.ceil(HOR / slot_h)); up = 0; down = 0; t0 = time.time(); prot = {}
            bpw = max(1, len(op_b[0]) // nslots)
            ttl = max(1, int(np.ceil(24 / slot_h)))
            pending_up = {i: [] for i in range(len(homes))}; pending_down = {i: [] for i in range(len(homes))}
            n_reporting = 0
            for k in range(nslots):
                t_end = (k + 1) * slot_h
                for i, hm in enumerate(homes):
                    ob = op_b[i]; s0 = (k * bpw) % max(len(ob), 1)
                    stream = ob[s0:s0 + bpw]
                    if i in t_inf and t_inf[i] < t_end and i in op_m:
                        mm = op_m[i]; stream = np.concatenate([stream, mm[rng.choice(len(mm), int(MIRAI_PER_H * slot_h), True)]])
                    hm.alerts += stream[hm.alert(stream)].tolist()
                    msgs = hm.make_upload(k)
                    pending_up[i] += msgs
                    if online(outs[i], t_end) and online(cdown, t_end):
                        for m in pending_up[i]:
                            C.receive(m); up += len(m) + FRAME
                        pending_up[i] = []
                if online(cdown, t_end):
                    blob, ne, npv = C.bundle(ttl, k)
                    for i in range(len(homes)):
                        pending_down[i].append(blob)      # gateway store-and-forward: all missed deltas, in order
                for i, hm in enumerate(homes):
                    if pending_down[i] and online(outs[i], t_end):
                        hm.epoch_now, hm.ttl = k, ttl
                        for b in pending_down[i]:
                            hm.apply_bundle(b, C.pub); down += len(b) + FRAME
                        pending_down[i] = []
                        if i in sus and i not in prot and i != first:
                            cov = A.match(hm.enforced, ev_m[i]).mean() if hm.enforced else 0.0  # coverage of its Mirai windows
                            if cov >= 0.5: prot[i] = t_end + net.delay() / 3600
            rec = [i for i in sus if i != first]
            delays = [prot[i] for i in rec if i in prot]
            before = np.mean([(i not in prot) or (prot[i] > t_inf[i]) for i in rec])
            # replay and tamper tests on one home
            hm = homes[rec[0]]; old = C.bundle(ttl, nslots)[0]; new = C.bundle(ttl, nslots)[0]; hm.epoch_now = nslots
            hm.apply_bundle(new, C.pub); r0 = hm.rejected; hm.apply_bundle(old, C.pub)
            bad = bytearray(new); bad[20] ^= 1; hm.apply_bundle(bytes(bad), C.pub)
            row = dict(seed=seed, slot_h=slot_h, p_out=p_out, cloud_outage=cloud_out, n_recipients=len(rec),
                       protected=len(delays) / len(rec), delay_median_h=float(np.median(delays)) if delays else None,
                       delay_p90_h=float(np.percentile(delays, 90)) if delays else None,
                       infected_before_protected=float(before), up_bytes_per_home_day=up / len(homes) / (HOR / 24),
                       down_bytes_per_home_day=down / len(homes) / (HOR / 24), rejected_replay_tamper=hm.rejected - r0,
                       wall_s=round(time.time() - t0, 1))
            out.append(row); print(row, flush=True)
json.dump(out, open(f'results/res_e6_{"_".join(map(str, SEEDS))}.json', 'w'), indent=1)
