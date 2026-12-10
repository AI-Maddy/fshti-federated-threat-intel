# FSHTI: federated threat intelligence for smart homes (evaluation code and MCU kit)

Code for a federated threat-intelligence loop in which smart-home gateways share two bounded abstractions,
compact attack signatures and clipped model deltas, and receive signed signature bundles back. It contains
the full trace-driven evaluation on N-BaIoT, a closed-loop prototype, and the device-side C kernel with an
on-board benchmark for Arm Cortex-M.

NumPy only (no deep-learning framework). Every result file in `results/` is produced by the scripts below.

## Layout

| Path | Contents |
|---|---|
| `data.py` | loading, signed-log transform, temporal split, non-IID households |
| `nn.py` | MLP / autoencoder, Adam, per-example gradients (DP-SGD) |
| `abstraction.py` | signature wire format and abstraction function (projection, SimHash buckets, Gaussian noisy sum/count, INT8) |
| `cloud.py` | LSH corroboration, trust, provisional/enforced tiers |
| `fl.py` | FedAvg / FedProx / clip + trimmed mean / median, ALIE, DP-FedAvg emulation |
| `common.py` | shared helpers (signatures per home, isolated and federated autoencoder baselines) |
| `proto.py` | closed-loop prototype: Ed25519-signed uploads and incremental bundles, enrolment, rollback protection, store-and-forward |
| `calib.py` | picks the matching radius and link distance on calibration seed 99 only |
| `e1_detection.py` | isolated vs federated baselines vs FSHTI (5 seeds) |
| `e2_novel.py` | novel Mirai campaign, provisional/enforced tiers, false-positive amplification (3 seeds) |
| `e3_leakage.py` | membership, device-inventory and device-model inference attacks by the cloud |
| `e4_dp.py` | composed record-level epsilon, DP-SGD utility, household-level DP emulation |
| `e5_sybil.py` | Sybil signature injection and colluding FL poisoning (label flip, ALIE) |
| `e6_prototype.py SEED...` | prototype under outages: delay, protection, bytes, replay/tamper rejection |
| `e7_timing.py` | timing side channel with simulated occupancy |
| `make_tables.py` | summarises `results/*.json` into LaTeX tables and macros in `tables/` |
| `mcu/` | INT8 device kernel in C, Cortex-M footprint, and a vendor-neutral on-board benchmark (see `mcu/README.md`) |
| `data/` | N-BaIoT sample (CC BY 4.0, see `data/README.md`) |
| `results/` | result JSON files as used for the reported numbers |

## Reproduce

Python 3.10 or later (tested with 3.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.10).

```sh
pip install -r requirements.txt
python3 calib.py
python3 e1_detection.py; python3 e2_novel.py; python3 e3_leakage.py; python3 e4_dp.py
python3 e5_sybil.py; python3 e7_timing.py
python3 e6_prototype.py 0 & python3 e6_prototype.py 1 & python3 e6_prototype.py 2; wait
sh mcu/build.sh          # needs gcc and arm-none-eabi-gcc
python3 make_tables.py   # writes tables/
```

Approximate times on 4 CPU cores: e1 2 min, e2 1 min, e3 5 min, e4 5 min, e5 45 min, e6 30-40 min per seed.

**Real:** N-BaIoT traffic statistics of nine commercial devices (benign and infected by Mirai and BASHLITE),
the trained detectors, the abstraction, wire format and Ed25519 signatures, the MCU kernel.
**Simulated:** households (partition of the devices), federation, clock, network latency, outages,
campaign schedule, occupancy (e7 only).

## MCU kit

`mcu/` builds on a PC, under QEMU, and on any Cortex-M board without a vendor SDK dependency. Step-by-step
instructions, including Ed25519 verification with Monocypher and reading the DWT cycle counter, are in
[`mcu/README.md`](mcu/README.md).

## Licence

Code: MIT (`LICENSE`). Data in `data/`: CC BY 4.0 (N-BaIoT, Meidan et al. 2018). Monocypher, fetched by
`mcu/fetch_monocypher.sh`, is BSD-2-Clause or CC0 and is not redistributed here.
