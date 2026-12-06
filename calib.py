"""Calibration, value-of-information and risk-control (Learn-then-Test) components of SAFE-EDGE."""
import numpy as np
from scipy.stats import binom
from scipy.special import expit, logit


# ----------------------------------------------------------------------------------------------
# 1. Score calibration (Platt scaling on evidence / verify scores)
# ----------------------------------------------------------------------------------------------
class Platt:
    """p(y=1|s) = sigmoid(a*logit(clip(s)) + b), fitted by IRLS on labelled calibration tiles.
    A per-class weight makes the fit a balanced calibration map; the prior is re-inserted in fusion."""
    def __init__(self, eps=1e-4):
        self.eps = eps; self.a = 1.0; self.b = 0.0

    def _x(self, s):
        s = np.clip(np.asarray(s, np.float64), self.eps, 1 - self.eps)
        return logit(s)

    def fit(self, s, y, w=None, l2=1e-3):
        """Penalised maximum likelihood (L-BFGS) of the two Platt parameters; the slope is constrained positive."""
        from scipy.optimize import minimize
        x = self._x(s); y = np.asarray(y, np.float64)
        w = np.ones_like(y) if w is None else np.asarray(w, np.float64)
        def nll(th):
            a, b = th; z = a * x + b
            # stable log-loss
            ll = w * (np.logaddexp(0, z) - y * z)
            return ll.sum() / w.sum() + 0.5 * l2 * (a - 1) ** 2
        def grad(th):
            a, b = th; p = expit(a * x + b); r = w * (p - y)
            return np.array([(r * x).sum() / w.sum() + l2 * (a - 1), r.sum() / w.sum()])
        res = minimize(nll, np.array([1.0, 0.0]), jac=grad, method="L-BFGS-B", bounds=[(1e-3, 50), (-50, 50)])
        self.a, self.b = float(res.x[0]), float(res.x[1])
        return self

    def logit(self, s):
        return self.a * self._x(s) + self.b

    def prob(self, s):
        return expit(self.logit(s))


# ----------------------------------------------------------------------------------------------
# 2. Evidence model: class-conditional distribution of the verify score, for VoI
# ----------------------------------------------------------------------------------------------
class VerifyLikelihood:
    """Evidence model of the verify score. The log-likelihood ratio is obtained from a monotone Platt map of v by
    Bayes' rule, LLR(v) = logit P(y=1|v) - logit P(y=1), which is monotone in v and extrapolates to rare high scores;
    Laplace-smoothed class-conditional histograms (nbins) are kept to take expectations over v in the VoI."""
    def __init__(self, nbins=20):
        self.edges = np.linspace(0, 1, nbins + 1); self.nbins = nbins; self.weight = 1.0

    def fit(self, v, y):
        v = np.clip(np.asarray(v, np.float64), 0, 1 - 1e-9); y = np.asarray(y)
        h1, _ = np.histogram(v[y == 1], self.edges); h0, _ = np.histogram(v[y == 0], self.edges)
        self.p1 = (h1 + 1) / (h1.sum() + self.nbins); self.p0 = (h0 + 1) / (h0.sum() + self.nbins)
        self.centers = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.platt = Platt().fit(v, y); self.prior_logit = float(logit(np.clip(y.mean(), 1e-6, 1 - 1e-6)))
        rng = np.random.default_rng(0)                            # class-conditional samples for VoI expectations
        v1, v0 = v[y == 1], v[y == 0]
        self.v1 = rng.choice(v1, min(len(v1), 3000), replace=False) if len(v1) else np.array([0.5])
        self.v0 = rng.choice(v0, min(len(v0), 3000), replace=False) if len(v0) else np.array([0.0])
        return self

    def llr(self, v):
        """Dependence-corrected log-likelihood ratio: weight * (logit P(y=1|v) - logit P(y=1)), with the weight
        (<= 1 when the tiers are positively dependent given the label) fitted jointly by Calibrators."""
        return self.weight * (self.platt.logit(v) - self.prior_logit)

    def llr_hist(self, v):
        """Histogram log-likelihood ratio (ablation only)."""
        i = np.clip(np.digitize(np.clip(np.asarray(v, np.float64), 0, 1 - 1e-9), self.edges) - 1, 0, self.nbins - 1)
        return np.log(self.p1[i]) - np.log(self.p0[i])


def fuse(logit_e, v, vlik):
    """Posterior logit after verification (naive-Bayes fusion of evidence posterior and verify likelihood ratio)."""
    return logit_e + vlik.llr(v)


# ----------------------------------------------------------------------------------------------
# 3. Value of information of a verification at evidence posterior p (escalation threshold tau_e)
# ----------------------------------------------------------------------------------------------
def risk_now(p, tau_e, c_miss, c_false):
    """Bayes risk of the current decision rule (escalate iff p >= tau_e) at posterior p."""
    return np.where(p >= tau_e, c_false * (1 - p), c_miss * p)


def voi_table(vlik, tau_e, c_miss, c_false, grid=None):
    """VoI(p) = risk_now(p) - E_v[risk_now(p(v))], expectation over v ~ p*P(v|1) + (1-p)*P(v|0), taken over the
    empirical class-conditional calibration samples of the verify score."""
    grid = np.linspace(0.001, 0.999, 500) if grid is None else grid
    lo = logit(grid)
    l1, l0 = vlik.llr(vlik.v1), vlik.llr(vlik.v0)
    r1 = np.mean(risk_now(expit(lo[:, None] + l1[None, :]), tau_e, c_miss, c_false), axis=1)
    r0 = np.mean(risk_now(expit(lo[:, None] + l0[None, :]), tau_e, c_miss, c_false), axis=1)
    r_after = grid * r1 + (1 - grid) * r0
    r_now = risk_now(grid, tau_e, c_miss, c_false)
    return grid, r_now - r_after


class VoIScheduler:
    """Verify iff VoI(p) > lam * c_verify. Returns the (possibly empty) evidence band in which to verify."""
    def __init__(self, vlik, tau_e, c_miss, c_false, lam, c_verify=1.0):
        self.grid, self.voi = voi_table(vlik, tau_e, c_miss, c_false)
        self.thr = lam * c_verify
        ok = self.voi > self.thr
        self.band = (float(self.grid[ok].min()), float(self.grid[ok].max())) if ok.any() else None

    def should_verify(self, p):
        if self.band is None:
            return np.zeros_like(np.asarray(p), bool)
        p = np.asarray(p)
        return (p >= self.band[0]) & (p <= self.band[1])


# ----------------------------------------------------------------------------------------------
# 4. Learn-then-Test risk certification (Angelopoulos et al., AOAS 2025) with fixed-sequence testing
# ----------------------------------------------------------------------------------------------
def hb_pvalue(risk_hat, n, alpha):
    """Hoeffding-Bentkus p-value for H0: R(lambda) > alpha given empirical risk risk_hat on n units (losses in [0,1])."""
    r = min(risk_hat, alpha)
    def h1(a, b):
        a = np.clip(a, 1e-12, 1 - 1e-12); b = np.clip(b, 1e-12, 1 - 1e-12)
        return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
    p_h = np.exp(-n * h1(r, alpha))
    p_b = np.e * binom.cdf(np.ceil(n * risk_hat), n, alpha)
    return float(min(1.0, min(p_h, p_b)))


def ltt_fixed_sequence(risks, n, alpha, delta):
    """risks: empirical risks along a chain ordered from (expected) lowest to highest risk.
    Returns boolean mask of certified chain positions (prefix until first non-rejection)."""
    cert = np.zeros(len(risks), bool)
    for i, r in enumerate(risks):
        if hb_pvalue(r, n, alpha) <= delta:
            cert[i] = True
        else:
            break
    return cert
