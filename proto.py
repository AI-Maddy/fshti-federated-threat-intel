"""Minimal closed-loop FSHTI prototype (discrete-event; one process).
Real components: N-BaIoT feature windows, the trained local detectors, the abstraction function and wire format
(abstraction.py), Ed25519 signatures on every upload and every downlink bundle (python `cryptography`),
enrolment check, LSH corroboration with two tiers, versioned rollback-protected bundles, gateway store-and-forward
buffers. Simulated: the clock, network latency, home and cloud outages, and the campaign's spreading schedule."""
import heapq, struct, time, numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.exceptions import InvalidSignature
import data as D, nn, abstraction as A, cloud
from common import S_SIG

FRAME = 8   # transport framing per message (length + type + sequence)


class Net:
    def __init__(self, rng, lat_med=0.08):
        self.rng = rng; self.lat = lat_med

    def delay(self):
        return float(self.rng.lognormal(np.log(self.lat), 0.5))


def outage_schedule(rng, horizon_h, p_per_h, mean_h=2.0):
    """list of (start, end) offline intervals in hours"""
    iv, t = [], 0.0
    while t < horizon_h:
        if rng.random() < p_per_h:
            d = rng.exponential(mean_h); iv.append((t, t + d)); t += d
        t += 1.0
    return iv


def online(iv, t):
    return not any(a <= t < b for a, b in iv)


def next_online(iv, t):
    for a, b in iv:
        if a <= t < b:
            return b
    return t


class Home:
    def __init__(self, h, det, ae, rng):
        self.h = h; self.det = det; self.ae = ae; self.key = Ed25519PrivateKey.generate()
        self.pub = self.key.public_key(); self.pseud = A.pseudonym(self.pub.public_bytes_raw())
        self.version = 0; self.enforced = []; self.provisional = []; self.alerts = []
        self.epoch_now = 0; self.ttl = 1 << 30
        self.rng = rng; self.rejected = 0; self.up_bytes = 0; self.down_bytes = 0; self.protected_at = None

    def alert(self, ix):
        return nn.predict(self.det, ix) | (nn.ae_err(self.ae[0], ix) > self.ae[1])

    def make_upload(self, epoch):
        al = np.array(self.alerts, dtype=np.int64); self.alerts = []; msgs = []
        for d in self.h['devs']:
            for g in A.abstract(al[D.DV[al] == d], S_SIG, self.rng, dclass=A.devclass(D.DEV[d]), epoch=epoch, pseud=self.pseud):
                body = A.encode(g); msgs.append(body + self.key.sign(body))
        return msgs

    def apply_bundle(self, blob, cloud_pub):
        body, sig = blob[:-64], blob[-64:]
        try:
            cloud_pub.verify(sig, body)
        except InvalidSignature:
            self.rejected += 1; return False
        ver, ne, npv = struct.unpack('<IHH', body[:8])
        if ver <= self.version:                    # rollback / replay protection
            self.rejected += 1; return False
        self.version = ver; off = 8
        if not hasattr(self, 'store'):
            self.store, self.pstore = {}, {}
        for k in range(ne + npv):
            g = A.decode(body[off:off + A.SIG_BODY]); off += A.SIG_BODY
            key = g['cq'].tobytes() + bytes([g['dclass']])
            (self.store if k < ne else self.pstore)[key] = g
        # incremental bundles: drop expired entries locally (epoch field + TTL)
        for st in (self.store, self.pstore):
            for key in [k for k, g in st.items() if self.epoch_now - g['epoch'] >= self.ttl]:
                del st[key]
        enf, prov = list(self.store.values()), list(self.pstore.values())
        # receiving-gateway benign-consistency check (cumulative 1% rule), on the home's own benign windows
        if not hasattr(self, '_ben'):
            self._ben = self.h['tr'][D.Y[self.h['tr']] == 0]; self._hit = {}
        keep = []; covered = np.zeros(len(self._ben), bool)
        for g in enf:
            key = g['cq'].tobytes() + bytes([g['dclass']])
            if key not in self._hit:
                self._hit[key] = A.match([g], self._ben)
            new = covered | self._hit[key]
            if new.mean() < 0.01:
                keep.append(g); covered = new
        self.enforced = keep; self.provisional = prov
        return True


class Cloud:
    def __init__(self, enrolled):
        self.key = Ed25519PrivateKey.generate(); self.pub = self.key.public_key()
        self.enrolled = enrolled; self.pool = []; self.version = 0; self.bad = 0

    def receive(self, msg):
        body, sig = msg[:-64], msg[-64:]
        g = A.decode(body); pk = self.enrolled.get(g['pseud'])
        if pk is None:
            self.bad += 1; return
        try:
            pk.verify(sig, body)
        except InvalidSignature:
            self.bad += 1; return
        self.pool.append(g)

    def bundle(self, ttl_epochs, epoch):
        """incremental corroboration + incremental bundle: new uploads are linked (LSH prefilter + centroid
        distance, same rule as cloud.corroborate) only against the live pool; each entry keeps its set of
        supporting pseudonyms; the bundle carries entries that became enforced / provisional since last time."""
        if not hasattr(self, 'live'):
            self.live = []; self.sent = set(); self.new = []
        self.live = [e for e in self.live if epoch - e['g']['epoch'] < ttl_epochs]
        fresh = self.pool; self.pool = []
        for g in fresh:
            e = dict(g=g, sup={g['pseud']}, c=A.centroid(g), h=int(g['simhash']))
            if self.live:
                C = np.stack([x['c'] for x in self.live]); H = np.array([x['h'] for x in self.live], np.uint64)
                ham = np.unpackbits((H ^ np.uint64(e['h'])).astype('<u8').view(np.uint8).reshape(-1, 8), axis=1).sum(1)
                link = (ham <= cloud.HAM) & (np.linalg.norm(C - e['c'], axis=1) <= cloud.LINK)
                for j in np.where(link)[0]:
                    self.live[j]['sup'].add(g['pseud']); e['sup'].add(self.live[j]['g']['pseud'])
            self.live.append(e)
        enf = [x['g'] for x in self.live if len(x['sup']) >= 2]
        prov = [x['g'] for x in self.live if len(x['sup']) < 2]
        key = lambda g, t: (t, g['cq'].tobytes(), g['dclass'], g['epoch'], g['pseud'])
        enf = [g for g in enf if key(g, 1) not in self.sent]; prov = [g for g in prov if key(g, 0) not in self.sent]
        self.sent |= {key(g, 1) for g in enf} | {key(g, 0) for g in prov}
        self.version += 1
        body = struct.pack('<IHH', self.version, len(enf), len(prov)) + b''.join(
            A.encode(dict(g, radius=g['radius'])) for g in enf + prov)
        return body + self.key.sign(body), len(enf), len(prov)
