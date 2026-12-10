"""Cloud validation layer: LSH-bucketed clustering, cross-household corroboration over authenticated
identities, trust weighting, and the two-tier (provisional / enforced) release policy."""
import numpy as np
import abstraction as A

LINK = 1.5        # centroid distance for two signatures to describe the same pattern
HAM = 6           # SimHash Hamming prefilter (32-bit)


def neighbours(sigs):
    """adjacency between signatures: LSH prefilter, then distance on de-quantised centroids"""
    if not sigs:
        return np.zeros((0, 0), bool)
    C = np.stack([A.centroid(s) for s in sigs])
    h = np.array([s['simhash'] for s in sigs], np.uint64)
    x = h[:, None] ^ h[None]
    ham = np.unpackbits(x.view(np.uint8).reshape(len(sigs), len(sigs), 8), axis=2).sum(2)
    d = np.linalg.norm(C[:, None] - C[None], axis=2)
    return (ham <= HAM) & (d <= LINK)


def corroborate(sigs, owners, m=2, trust=None, provisional=False):
    """sigs: list of signature dicts; owners: identity of the household that uploaded each one.
    A signature is ENFORCED if the trust-weighted number of DISTINCT identities with a neighbouring
    signature (itself included) is >= m. trust: dict identity -> weight in [0,1] (default 1).
    Returns (enforced, provisional) lists; provisional = supported by >= 1 identity but below m."""
    N = neighbours(sigs); owners = np.asarray(owners)
    enf, prov = [], []
    for i in range(len(sigs)):
        ids = set(owners[N[i]].tolist())
        wsum = sum((trust or {}).get(j, 1.0) for j in ids)
        (enf if wsum >= m - 1e-9 else prov).append(sigs[i])
    return enf, (prov if provisional else [])


class Trust:
    """Reputation per enrolled identity. New identities start at w0 and gain `up` each epoch in which
    one of their signatures was independently corroborated by other identities; they lose `down` when
    a signature they supported is later revoked (benign-traffic complaint from >= m homes)."""
    def __init__(self, w0=0.25, up=0.25, down=0.5):
        self.w = {}; self.w0, self.up, self.down = w0, up, down

    def get(self, i):
        return self.w.get(i, self.w0)

    def as_dict(self, ids):
        return {i: self.get(i) for i in ids}

    def reward(self, i):
        self.w[i] = min(1.0, self.get(i) + self.up)

    def punish(self, i):
        self.w[i] = max(0.0, self.get(i) - self.down)
