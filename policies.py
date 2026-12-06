"""Decision policies evaluated on identical logged detector outputs.

Every policy exposes run(seq) -> dict with keys
  alerts: list of (t_min, tile_idx, tile_label_at_alert_frame, mode)   mode in {"auto","human"}
  n_mon, n_ver: number of monitor-tier / verify-tier inferences executed
  ms: total inference milliseconds (measured per-call latencies from the logs)
  gate_t: first time (min) the shift gate fired, or None
  n_human: number of human-review requests
Policies only read quantities an edge device would have observed at that time step.
"""
import numpy as np
from scipy.special import expit


def _res():
    return dict(alerts=[], n_mon=0, n_ver=0, ms=0.0, gate_t=None, n_human=0)


def _latch(res, latched, t, idx, y_row, mode="auto"):
    for j in idx:
        if not latched[j]:
            latched[j] = True
            res["alerts"].append((float(t), int(j), int(y_row[j]), mode))


# ---------------------------------------------------------------------------------------------
class SafeEdge:
    """SAFE-EDGE controller: EMA evidence -> calibrated posterior -> VoI-gated verification ->
    naive-Bayes fusion -> LTT-certified escalation threshold with persistence k; optional monitor
    duty-cycling and shift gate with conservative fallback."""

    def __init__(self, platt_e, vlik, scheduler, tau_e, k=1, beta=0.6, duty=None, gate=None, fallback_tau=None,
                 fallback_topk=3, use_voi=True, use_temporal=True, use_verify=True, gamma=0.0):
        self.platt_e, self.vlik, self.sched = platt_e, vlik, scheduler
        self.gamma = gamma               # forgetting factor of the accumulated verify log-likelihood ratio
        self.tau_e, self.k, self.beta = tau_e, k, beta
        self.duty = duty                 # (tau_sleep, r): monitor every r-th frame while max posterior < tau_sleep
        self.gate = gate
        self.fallback_tau = fallback_tau if fallback_tau is not None else tau_e
        self.fallback_topk = fallback_topk
        self.use_voi, self.use_temporal, self.use_verify = use_voi, use_temporal, use_verify
        self.trace = None                # set to [] to record (posterior, verified-mask) per frame for figures

    def run(self, seq):
        T, K = seq.m.shape
        e = np.zeros(K); streak = np.zeros(K, int); latched = np.zeros(K, bool); zv = np.zeros(K)
        res = _res(); gated = False; last_p_max = 0.0
        if self.gate is not None:
            self.gate.reset()
        band = self.sched.band if self.sched is not None else None
        for t in range(T):
            run_mon = True
            if self.duty is not None and not gated:
                tau_s, r = self.duty
                if last_p_max < tau_s and (t % r) != 0:
                    run_mon = False
            if run_mon:
                res["n_mon"] += 1; res["ms"] += float(seq.lat_m[t])
                e = self.beta * e + (1 - self.beta) * seq.m[t] if self.use_temporal else seq.m[t].astype(float)
                if self.gate is not None and self.gate.update(seq.q[t]) and not gated:
                    gated = True; res["gate_t"] = float(seq.t_min[t])
            zv *= self.gamma                                  # verification evidence ages when not refreshed
            le = self.platt_e.logit(e); p = expit(le + zv); last_p_max = float(p.max())   # posterior incl. prior verifications
            if gated:
                cand = [j for j in np.argsort(-p)[: self.fallback_topk] if not latched[j]]
                for j in cand:
                    res["n_ver"] += 1; res["ms"] += float(seq.lat_v[t, j])
                    pf = expit(le[j] + self.vlik.llr(seq.v[t, j]))
                    if pf >= self.fallback_tau:
                        res["n_human"] += 1
                        _latch(res, latched, seq.t_min[t], [j], seq.y[t], mode="human")
                continue
            if not self.use_verify:
                streak = np.where(p >= self.tau_e, streak + 1, 0)
                _latch(res, latched, seq.t_min[t], np.where((streak >= self.k) & ~latched)[0], seq.y[t])
                continue
            if band is None:
                ver = np.zeros(K, bool)
            elif self.use_voi:
                ver = (p >= band[0]) & (p <= band[1])
            else:
                ver = p >= band[0]
            ver &= ~latched & run_mon
            direct = (p >= self.tau_e) & ~ver & ~latched & ((band is None) or (p > band[1]))
            if ver.any():
                idx = np.where(ver)[0]
                res["n_ver"] += len(idx); res["ms"] += float(seq.lat_v[t, idx].sum())
                zv[idx] += self.vlik.llr(seq.v[t, idx])
            pf = expit(le + zv)                               # fused posterior with accumulated verify evidence
            hit = (ver & (pf >= self.tau_e)) | direct
            streak = np.where(hit, streak + 1, 0)
            _latch(res, latched, seq.t_min[t], np.where((streak >= self.k) & ~latched)[0], seq.y[t])
            if self.trace is not None:
                self.trace.append((pf.copy(), ver.copy()))
        return res


# ---------------------------------------------------------------------------------------------
class FullRes:
    """Fixed full-resolution inference: every native tile verified every frame; alert if v >= tau (k persistence)."""
    def __init__(self, tau, k=1):
        self.tau, self.k = tau, k

    def run(self, seq):
        T, K = seq.v.shape
        latched = np.zeros(K, bool); streak = np.zeros(K, int); res = _res()
        for t in range(T):
            res["n_ver"] += K; res["ms"] += float(seq.lat_v[t].sum())
            streak = np.where(seq.v[t] >= self.tau, streak + 1, 0)
            _latch(res, latched, seq.t_min[t], np.where(streak >= self.k)[0], seq.y[t])
        return res


class MonitorPersistence:
    """Original proposal's dual-threshold rule: alert when the monitor-tier score exceeds tau in k of the last n frames."""
    def __init__(self, tau, k=3, n=5):
        self.tau, self.k, self.n = tau, k, n

    def run(self, seq):
        T, K = seq.m.shape
        latched = np.zeros(K, bool); hist = []; res = _res()
        for t in range(T):
            res["n_mon"] += 1; res["ms"] += float(seq.lat_m[t])
            hist.append(seq.m[t] >= self.tau); hist = hist[-self.n:]
            cnt = np.sum(hist, axis=0)
            _latch(res, latched, seq.t_min[t], np.where(cnt >= self.k)[0], seq.y[t])
        return res


class ConfidenceOnly(MonitorPersistence):
    def __init__(self, tau):
        super().__init__(tau, k=1, n=1)


class EMAOnly:
    """Temporal smoothing of the monitor score without verification."""
    def __init__(self, tau, beta=0.6):
        self.tau, self.beta = tau, beta

    def run(self, seq):
        T, K = seq.m.shape
        latched = np.zeros(K, bool); e = np.zeros(K); res = _res()
        for t in range(T):
            res["n_mon"] += 1; res["ms"] += float(seq.lat_m[t])
            e = self.beta * e + (1 - self.beta) * seq.m[t]
            _latch(res, latched, seq.t_min[t], np.where(e >= self.tau)[0], seq.y[t])
        return res


class PeriodicVerify:
    """Monitor every frame; additionally verify ALL tiles every P frames; alert if v >= tau."""
    def __init__(self, tau, period=5):
        self.tau, self.P = tau, period

    def run(self, seq):
        T, K = seq.v.shape
        latched = np.zeros(K, bool); res = _res()
        for t in range(T):
            res["n_mon"] += 1; res["ms"] += float(seq.lat_m[t])
            if t % self.P == 0:
                res["n_ver"] += K; res["ms"] += float(seq.lat_v[t].sum())
                _latch(res, latched, seq.t_min[t], np.where(seq.v[t] >= self.tau)[0], seq.y[t])
        return res


class UncertaintyTriggered:
    """Verify a tile when its monitor score is in an uncertainty band [a, b); alert directly if m >= b;
    after verification alert if v >= tau. No temporal evidence, no calibration."""
    def __init__(self, tau, a=0.05, b=0.5):
        self.tau, self.a, self.b = tau, a, b

    def run(self, seq):
        T, K = seq.m.shape
        latched = np.zeros(K, bool); res = _res()
        for t in range(T):
            res["n_mon"] += 1; res["ms"] += float(seq.lat_m[t])
            m = seq.m[t]
            _latch(res, latched, seq.t_min[t], np.where((m >= self.b) & ~latched)[0], seq.y[t])
            idx = np.where((m >= self.a) & (m < self.b) & ~latched)[0]
            if len(idx):
                res["n_ver"] += len(idx); res["ms"] += float(seq.lat_v[t, idx].sum())
                _latch(res, latched, seq.t_min[t], idx[seq.v[t, idx] >= self.tau], seq.y[t])
        return res


class Cascade:
    """Two-stage multi-resolution cascade (low-resolution candidate -> native-resolution re-inference),
    single-frame, fixed thresholds: verify if m >= tau1, alert if v >= tau2."""
    def __init__(self, tau2, tau1=0.05):
        self.tau1, self.tau2 = tau1, tau2

    def run(self, seq):
        T, K = seq.m.shape
        latched = np.zeros(K, bool); res = _res()
        for t in range(T):
            res["n_mon"] += 1; res["ms"] += float(seq.lat_m[t])
            idx = np.where((seq.m[t] >= self.tau1) & ~latched)[0]
            if len(idx):
                res["n_ver"] += len(idx); res["ms"] += float(seq.lat_v[t, idx].sum())
                _latch(res, latched, seq.t_min[t], idx[seq.v[t, idx] >= self.tau2], seq.y[t])
        return res


# ---------------------------------------------------------------------------------------------
class ShiftGate:
    """CUSUM on a robust standardized distance between per-frame quality features and the calibration reference."""
    def __init__(self, med, mad, mu_ref, kappa, h):
        self.med, self.mad, self.mu_ref, self.kappa, self.h = med, mad, mu_ref, kappa, h
        self.S = 0.0

    def reset(self):
        self.S = 0.0

    def distance(self, q):
        z = (q - self.med) / (self.mad + 1e-6)
        return float(np.sqrt(np.mean(z ** 2)))

    def update(self, q):
        d = self.distance(q)
        self.S = max(0.0, self.S + (d - self.mu_ref - self.kappa))
        return self.S > self.h

    @staticmethod
    def fit(Q_ref, seq_feats, kappa=0.5, fpr_per_seq=0.05):
        """Q_ref: (N,F) calibration frames; seq_feats: list of (T,F) clean calibration sequences, used to set the
        decision limit h so that at most fpr_per_seq of clean calibration sequences fire."""
        med = np.median(Q_ref, 0); mad = np.median(np.abs(Q_ref - med), 0) * 1.4826 + 1e-6
        d_ref = np.sqrt(np.mean(((Q_ref - med) / mad) ** 2, 1)); mu = float(np.median(d_ref))
        maxS = []
        for F in seq_feats:
            S = 0.0; mx = 0.0
            for q in F:
                d = float(np.sqrt(np.mean(((q - med) / mad) ** 2)))
                S = max(0.0, S + (d - mu - kappa)); mx = max(mx, S)
            maxS.append(mx)
        h = float(np.quantile(maxS, 1 - fpr_per_seq)) + 1e-6
        return ShiftGate(med, mad, mu, kappa, h)
