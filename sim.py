"""Event-level metrics, calibration fitting, LTT configuration selection, baseline tuning and statistics."""
import itertools, json
import numpy as np, pandas as pd
from scipy.special import expit
from scipy import stats
from scipy.special import logit
from .calib import Platt, VerifyLikelihood, VoIScheduler, ltt_fixed_sequence, hb_pvalue
from .policies import (SafeEdge, FullRes, MonitorPersistence, ConfidenceOnly, EMAOnly, PeriodicVerify,
                       UncertaintyTriggered, Cascade, ShiftGate)

GFLOPS = {"monitor": 8.7 * (640 / 640) ** 2, "verify": 8.7 * (512 / 640) ** 2}   # YOLOv8n: 8.7 GFLOPs @640


# ----------------------------------------------------------------------------------------------
def seq_outcome(res, seq, H):
    """Per-sequence outcome row from a policy result."""
    dur = float(seq.t_min[-1] - seq.t_min[0]) + 1.0            # minutes of footage (1-min cadence)
    horizon = min(H, dur)
    true_t = [a[0] for a in res["alerts"] if a[2] == 1]
    false_n = sum(1 for a in res["alerts"] if a[2] == 0)
    detected = len(true_t) > 0 and min(true_t) <= horizon
    tta = min(true_t) if true_t else np.nan
    return dict(seq_id=seq.seq_id, station=seq.station, dur_min=dur, horizon=horizon, miss=int(not detected),
                tta=tta, tta_cens=(min(true_t) if detected else horizon), n_false=false_n,
                n_true_alerts=len(true_t), n_mon=res["n_mon"], n_ver=res["n_ver"], ms=res["ms"], n_human=res["n_human"],
                gate_t=res["gate_t"], n_frames=seq.n_frames, K=seq.m.shape[1],
                gflops=res["n_mon"] * GFLOPS["monitor"] + res["n_ver"] * GFLOPS["verify"])


def aggregate(rows):
    """Pooled metrics over a set of per-sequence outcome rows."""
    d = pd.DataFrame(rows)
    hours = d.dur_min.sum() / 60.0
    det = d[d.miss == 0]
    return dict(n=len(d), miss=d.miss.mean(), fa_per_h=d.n_false.sum() / hours, fa_per_day=24 * d.n_false.sum() / hours,
                tta_med=float(det.tta.median()) if len(det) else np.nan, tta_mean_cens=float(d.tta_cens.mean()),
                ms_per_h=d.ms.sum() / hours, gflops_per_h=d.gflops.sum() / hours,
                ver_per_frame=d.n_ver.sum() / d.n_frames.sum(), mon_duty=d.n_mon.sum() / d.n_frames.sum(),
                human_per_h=d.n_human.sum() / hours, gate_rate=float(d.gate_t.notna().mean()),
                gate_delay_med=float(d.gate_t.dropna().median()) if d.gate_t.notna().any() else np.nan, hours=hours)


# ----------------------------------------------------------------------------------------------
class Calibrators:
    """Everything SAFE-EDGE fits on the calibration sequences (never on test)."""
    def __init__(self, cal_seqs, beta=0.6, kappa=0.5, gate_fpr=0.05, gamma=0.8):
        self.gamma = gamma
        E, Y, V = [], [], []
        Qs = []; Qseq = []
        for s in cal_seqs:
            e = np.zeros(s.m.shape[1])
            for t in range(s.n_frames):
                e = beta * e + (1 - beta) * s.m[t]
                ok = s.y[t] >= 0
                E.append(e[ok].copy()); Y.append(s.y[t][ok]); V.append(s.v[t][ok])
            Qs.append(s.q); Qseq.append(s.q)
        E, Y, V = np.concatenate(E), np.concatenate(Y), np.concatenate(V)
        self.platt_e = Platt().fit(E, Y)
        self.vlik = VerifyLikelihood().fit(V, Y)
        self.platt_v = Platt().fit(V, Y)
        self.prior = float(Y.mean()); self.n_tiles = len(Y)
        Q = np.concatenate(Qs)
        self.gate = ShiftGate.fit(Q, Qseq, kappa=kappa, fpr_per_seq=gate_fpr)
        self.beta = beta
        # calibration diagnostics (Brier, ECE with equal-mass bins)
        self.diag = dict(brier_e=brier(self.platt_e.prob(E), Y), ece_e=ece(self.platt_e.prob(E), Y),
                         brier_fused=brier(expit(self.platt_e.logit(E) + self.vlik.llr(V)), Y), ece_fused=ece(expit(self.platt_e.logit(E) + self.vlik.llr(V)), Y),
                         brier_raw_e=brier(E, Y), ece_raw_e=ece(E, Y),
                         brier_v=brier(self.platt_v.prob(V), Y), ece_v=ece(self.platt_v.prob(V), Y),
                         brier_raw_v=brier(V, Y), ece_raw_v=ece(V, Y), prior=self.prior, n_tiles=int(self.n_tiles))


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def ece(p, y, nbins=10):
    p, y = np.asarray(p), np.asarray(y)
    q = np.quantile(p, np.linspace(0, 1, nbins + 1)); q[-1] += 1e-9
    idx = np.clip(np.digitize(p, q) - 1, 0, nbins - 1)
    e = 0.0
    for b in range(nbins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


# ----------------------------------------------------------------------------------------------
def safe_edge_grid(cfg):
    taus = np.round(np.concatenate([np.arange(0.02, 0.99, 0.02), [0.985, 0.99, 0.995]]), 3)   # finer near 1 (saturating posteriors)
    ks = cfg.get("k_grid", [1, 2]); lams = cfg.get("lam_grid", [0.0, 0.001, 0.003, 0.01]); rs = cfg.get("duty_grid", [1, 2])
    return taus, ks, lams, rs


def build_safe_edge(cal, tau_e, k, lam, r, c_miss, c_false, use_voi=True, use_temporal=True, use_verify=True, gate=None,
                    fixed_band_start=None, gamma=None):
    sched = VoIScheduler(cal.vlik, tau_e, c_miss, c_false, lam)
    if fixed_band_start is not None:                       # ablation: fixed verification band instead of VoI
        sched.band = (fixed_band_start, 1.0)
    duty = (cfg_duty_tau(), r) if r > 1 else None
    return SafeEdge(cal.platt_e, cal.vlik, sched, tau_e, k=k, beta=cal.beta, duty=duty, gate=gate,
                    use_voi=use_voi, use_temporal=use_temporal, use_verify=use_verify,
                    gamma=(cal.gamma if gamma is None else gamma))


def cfg_duty_tau():
    return 0.01


def evaluate_policy(policy, seqs, H):
    return [seq_outcome(policy.run(s), s, H) for s in seqs]


def ltt_select(cal, cal_seqs, cfg, alpha, delta, c_miss, c_false, H):
    """Certify SAFE-EDGE configurations by LTT with fixed-sequence testing along tau_e (one chain per (k, lam, r)),
    Bonferroni across chains. Returns DataFrame of all configs with cal risk, cal FA, cal compute and certificate flag."""
    taus, ks, lams, rs = safe_edge_grid(cfg)
    n = len(cal_seqs); rows = []
    n_chains = len(ks) * len(lams) * len(rs)
    for k, lam, r in itertools.product(ks, lams, rs):
        risks, aggs = [], []
        for tau in taus:
            pol = build_safe_edge(cal, tau, k, lam, r, c_miss, c_false)
            out = evaluate_policy(pol, cal_seqs, H); a = aggregate(out)
            risks.append(a["miss"]); aggs.append(a)
        cert = ltt_fixed_sequence(np.array(risks), n, alpha, delta / n_chains)
        for tau, a, c, rk in zip(taus, aggs, cert, risks):
            rows.append(dict(tau_e=tau, k=k, lam=lam, r=r, cal_miss=rk, cal_fa_per_h=a["fa_per_h"], cal_ms_per_h=a["ms_per_h"],
                             cal_gflops_per_h=a["gflops_per_h"], cal_tta=a["tta_mean_cens"], certified=bool(c),
                             pval=hb_pvalue(rk, n, alpha)))
    return pd.DataFrame(rows)


def choose_config(table, fa_budget_per_h):
    """Selection rule (eq. select): among CERTIFIED configurations choose the one with calibration FA <= budget that
    minimises compute (then miss, then TTA). If no certified configuration meets the budget, the controller operates
    UNCERTIFIED: it chooses, among all configurations meeting the budget, the one with the lowest calibration miss
    (then compute, then TTA) and flags that no risk certificate is available at this budget. If no configuration at
    all meets the budget, it picks the configuration with the smallest calibration FA (flag budget-infeasible)."""
    c = table[table.certified]
    ok = c[c.cal_fa_per_h <= fa_budget_per_h]
    if len(ok):
        ok = ok.sort_values(["cal_ms_per_h", "cal_miss", "cal_tta"])
        return ok.iloc[0].to_dict(), "certified"
    # uncertified mode: rank by the calibration miss smoothed along the tau chain (+-2 grid steps within the same
    # (k, lam, r) chain) to reduce the winner's curse of selecting one of several hundred configurations on ~45 units
    tab = table.copy()
    tab["cal_miss_smooth"] = tab.groupby(["k", "lam", "r"])["cal_miss"].transform(lambda x: x.rolling(5, center=True, min_periods=1).mean())
    ok = tab[tab.cal_fa_per_h <= fa_budget_per_h]
    if len(ok):
        ok = ok.sort_values(["cal_miss_smooth", "cal_miss", "cal_ms_per_h", "cal_tta"])
        return ok.iloc[0].to_dict(), "uncertified"
    t = table.sort_values(["cal_fa_per_h", "cal_miss", "cal_ms_per_h"])
    return t.iloc[0].to_dict(), "budget-infeasible"


# ----------------------------------------------------------------------------------------------
BASELINES = {
    "FullRes":      (lambda tau: FullRes(tau, k=1), "Fixed full-resolution YOLO (all tiles, every frame)"),
    "FullRes-k2":   (lambda tau: FullRes(tau, k=2), "Fixed full-resolution YOLO with 2-frame persistence"),
    "MonPersist":   (lambda tau: MonitorPersistence(tau, k=3, n=5), "Monitor tier + fixed dual threshold (3-of-5 persistence)"),
    "ConfOnly":     (lambda tau: ConfidenceOnly(tau), "Confidence-only single-frame alert (monitor tier)"),
    "EMA":          (lambda tau: EMAOnly(tau, beta=0.6), "EMA-smoothed monitor score, no verification"),
    "Periodic":     (lambda tau: PeriodicVerify(tau, period=5), "Periodic full-tile verification every 5 frames"),
    "UncTrig":      (lambda tau: UncertaintyTriggered(tau, a=0.05, b=0.5), "Uncertainty-band triggered verification"),
    "Cascade":      (lambda tau: Cascade(tau, tau1=0.05), "Two-stage multi-resolution cascade, fixed thresholds"),
}
TAU_GRID = np.round(np.arange(0.02, 0.99, 0.02), 3)


def tune_baseline(name, cal_seqs, fa_budget_per_h, H):
    """Choose tau on calibration data to satisfy the FA budget while minimising miss (then TTA). Also returns the sweep."""
    mk = BASELINES[name][0]; rows = []
    for tau in TAU_GRID:
        a = aggregate(evaluate_policy(mk(tau), cal_seqs, H)); a["tau"] = tau; rows.append(a)
    sw = pd.DataFrame(rows)
    sw["miss_smooth"] = sw.miss.rolling(5, center=True, min_periods=1).mean()   # same smoothed selection as SAFE-EDGE
    ok = sw[sw.fa_per_h <= fa_budget_per_h]
    if len(ok):
        best = ok.sort_values(["miss_smooth", "miss", "tta_mean_cens", "ms_per_h"]).iloc[0]; status = "ok"
    else:
        best = sw.sort_values(["fa_per_h", "miss"]).iloc[0]; status = "budget-infeasible"
    return float(best.tau), status, sw


# ----------------------------------------------------------------------------------------------
def cluster_bootstrap(rows, B=2000, seed=0, stat_fn=aggregate):
    """Cluster bootstrap over stations of pooled metrics; returns dict metric -> (lo, hi)."""
    d = pd.DataFrame(rows); rng = np.random.default_rng(seed)
    stations = d.station.unique(); groups = {s: d[d.station == s] for s in stations}
    samples = []
    for _ in range(B):
        pick = rng.choice(stations, len(stations), replace=True)
        samples.append(stat_fn(pd.concat([groups[s] for s in pick]).to_dict("records")))
    S = pd.DataFrame(samples)
    return {c: (float(np.nanpercentile(S[c], 2.5)), float(np.nanpercentile(S[c], 97.5))) for c in S.columns if S[c].dtype != object}


def paired_tests(rows_a, rows_b):
    """Paired comparison of two policies on the same sequences: McNemar (miss), Wilcoxon (tta_cens, n_false, ms)."""
    a = pd.DataFrame(rows_a).set_index("seq_id"); b = pd.DataFrame(rows_b).set_index("seq_id").loc[a.index]
    out = {}
    n01 = int(((a.miss == 0) & (b.miss == 1)).sum()); n10 = int(((a.miss == 1) & (b.miss == 0)).sum())
    out["miss_mcnemar_p"] = float(stats.binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 > 0 else 1.0
    out["miss_discordant"] = (n01, n10)
    for col in ["tta_cens", "n_false", "ms", "gflops"]:
        x, y = a[col].to_numpy(float), b[col].to_numpy(float)
        if np.allclose(x, y):
            out[f"{col}_wilcoxon_p"] = 1.0
        else:
            out[f"{col}_wilcoxon_p"] = float(stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue)
        out[f"{col}_median_diff"] = float(np.median(x - y))
    return out


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p); adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i]); adj[i] = min(1.0, running)
    return adj
