#!/usr/bin/env python3
"""
run_robustness.py -- Shift suites (simulated corruptions + dropped frames), shift-gate evaluation, ablations and
sensitivity analyses. Uses seed-0 folds of run_experiments.py and the main FA budget. Calibrators and thresholds
are always fitted on CLEAN calibration sequences; test sequences are replaced by their corrupted logs.
"""
import os, sys, json, time, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from safeedge.data import load_condition
from safeedge.sim import (Calibrators, ltt_select, choose_config, build_safe_edge, evaluate_policy, aggregate,
                          tune_baseline, BASELINES, cluster_bootstrap, paired_tests)
from safeedge.calib import VoIScheduler
from safeedge.policies import SafeEdge
from run_experiments import grouped_folds, CFG, C, ALPHA, DELTA, H, C_MISS, C_FALSE, MAIN_BUDGET, OUT

B = 1000


def fit_fold(seqs, test_st, alpha=ALPHA, c_false=C_FALSE, beta=C["ema_decay"], H_=H, gate_fpr=0.05, gamma=C.get("gamma_verify", 0.8), budget=MAIN_BUDGET):
    test = [s for s in seqs.values() if s.station in test_st]
    cal = [s for s in seqs.values() if s.station not in test_st]
    calib = Calibrators(cal, beta=beta, gate_fpr=gate_fpr, gamma=gamma)
    table = ltt_select(calib, cal, C, alpha, DELTA, C_MISS, c_false, H_)
    cfgc, status = choose_config(table, budget)
    return test, cal, calib, table, cfgc, status


def main():
    t0 = time.time()
    clean = load_condition("clean", os.environ.get("SE_TAG", ""))
    folds = grouped_folds(clean, 0)
    fold_fits = [fit_fold(clean, st) for st in folds]
    rows = []

    # ------------------------------------------------------------------ 1. shift suites
    conditions = ["clean"] + [f"{c}_s{CFG['corruption_severity']}" for c in CFG["corruptions"]] + CFG.get("extra_conditions", [])
    for cond in conditions:
        try:
            cs = load_condition(cond, os.environ.get("SE_TAG", ""))
        except FileNotFoundError:
            print("missing logs for", cond); continue
        for fi, (test, cal, calib, table, cfgc, status) in enumerate(fold_fits):
            tst = [cs[s.seq_id] for s in test if s.seq_id in cs]
            # SAFE-EDGE with and without gate (fallback: top-3 verification + human review at Bayes threshold)
            for gate_on in [False, True]:
                pol = build_safe_edge(calib, cfgc["tau_e"], int(cfgc["k"]), cfgc["lam"], int(cfgc["r"]), C_MISS, C_FALSE,
                                      gate=(calib.gate if gate_on else None))
                pol.fallback_tau = C_FALSE / (C_MISS + C_FALSE)
                for r in evaluate_policy(pol, tst, H):
                    r.update(condition=cond, fold=fi, method="SAFE-EDGE+gate" if gate_on else "SAFE-EDGE"); rows.append(r)
            for name in BASELINES:
                tau, st_, _ = tune_baseline(name, cal, MAIN_BUDGET, H)
                for r in evaluate_policy(BASELINES[name][0](tau), tst, H):
                    r.update(condition=cond, fold=fi, method=name); rows.append(r)
        print("condition", cond, "done", time.time() - t0, flush=True)
    # dropped frames (30% random drop) on clean logs
    rng = np.random.default_rng(0)
    for fi, (test, cal, calib, table, cfgc, status) in enumerate(fold_fits):
        tst = [s.subsample(rng.uniform(size=s.n_frames) > 0.3) for s in test]
        tst = [s for s in tst if s.n_frames > 0]
        pol = build_safe_edge(calib, cfgc["tau_e"], int(cfgc["k"]), cfgc["lam"], int(cfgc["r"]), C_MISS, C_FALSE)
        for r in evaluate_policy(pol, tst, H):
            r.update(condition="dropped30", fold=fi, method="SAFE-EDGE"); rows.append(r)
        for name in BASELINES:
            tau, st_, _ = tune_baseline(name, cal, MAIN_BUDGET, H)
            for r in evaluate_policy(BASELINES[name][0](tau), tst, H):
                r.update(condition="dropped30", fold=fi, method=name); rows.append(r)
    rob = pd.DataFrame(rows); rob.to_csv(os.path.join(OUT, "robustness_per_sequence.csv"), index=False)
    summ = []
    for (cond, method), g in rob.groupby(["condition", "method"]):
        a = aggregate(g.to_dict("records")); ci = cluster_bootstrap(g.to_dict("records"), B=B)
        for k_, (lo, hi) in ci.items():
            a[f"{k_}_lo"], a[f"{k_}_hi"] = lo, hi
        a.update(condition=cond, method=method); summ.append(a)
    pd.DataFrame(summ).to_csv(os.path.join(OUT, "robustness_summary.csv"), index=False)

    # ------------------------------------------------------------------ 2. ablations (clean, main budget)
    abl_rows = []
    for fi, (test, cal, calib, table, cfgc, status) in enumerate(fold_fits):
        tau, k, lam, r_ = cfgc["tau_e"], int(cfgc["k"]), cfgc["lam"], int(cfgc["r"])
        variants = {
            "Full SAFE-EDGE": build_safe_edge(calib, tau, k, lam, r_, C_MISS, C_FALSE),
            "w/o VoI (fixed verification band)": build_safe_edge(calib, tau, k, lam, r_, C_MISS, C_FALSE, use_voi=False, fixed_band_start=0.05),
            "w/o temporal evidence": build_safe_edge(calib, tau, k, lam, r_, C_MISS, C_FALSE, use_temporal=False),
            "w/o verification (monitor only)": build_safe_edge(calib, tau, k, lam, r_, C_MISS, C_FALSE, use_verify=False),
            "w/o duty-cycling": build_safe_edge(calib, tau, k, lam, 1, C_MISS, C_FALSE),
            "w/o persistence (k=1)": build_safe_edge(calib, tau, 1, lam, r_, C_MISS, C_FALSE),
            "w/o verification memory (gamma=0)": build_safe_edge(calib, tau, k, lam, r_, C_MISS, C_FALSE, gamma=0.0),
            "w/o LTT (Bayes threshold)": build_safe_edge(calib, C_FALSE / (C_MISS + C_FALSE), k, lam, r_, C_MISS, C_FALSE),
            "w/o calibration (raw EMA, tau on raw)": None,
        }
        for name, pol in variants.items():
            if pol is None:
                # raw-score variant: identity calibration (a=1,b=0) and the same tau on the raw EMA score
                from safeedge.calib import Platt
                raw = Platt(); raw.a, raw.b = 1.0, 0.0
                pol = build_safe_edge(calib, tau, k, lam, r_, C_MISS, C_FALSE)
                pol.platt_e = raw
            for r in evaluate_policy(pol, test, H):
                r.update(fold=fi, variant=name); abl_rows.append(r)
    abl = pd.DataFrame(abl_rows); abl.to_csv(os.path.join(OUT, "ablation_per_sequence.csv"), index=False)
    s = []
    for v, g in abl.groupby("variant", sort=False):
        a = aggregate(g.to_dict("records")); ci = cluster_bootstrap(g.to_dict("records"), B=B)
        for k_, (lo, hi) in ci.items():
            a[f"{k_}_lo"], a[f"{k_}_hi"] = lo, hi
        a["variant"] = v
        if v != "Full SAFE-EDGE":
            a.update({f"vs_full_{kk}": vv for kk, vv in paired_tests(abl[abl.variant == "Full SAFE-EDGE"].to_dict("records"), g.to_dict("records")).items()})
        s.append(a)
    pd.DataFrame(s).to_csv(os.path.join(OUT, "ablation_summary.csv"), index=False)
    print("ablations done", time.time() - t0, flush=True)

    # ------------------------------------------------------------------ 3. sensitivity analyses (clean)
    sens = []
    def run_setting(label, value, **kw):
        rws = []
        for st in folds:
            test, cal, calib, table, cfgc, status = fit_fold(clean, st, **kw)
            if cfgc is None:
                continue
            pol = build_safe_edge(calib, cfgc["tau_e"], int(cfgc["k"]), cfgc["lam"], int(cfgc["r"]), C_MISS, kw.get("c_false", C_FALSE))
            for r in evaluate_policy(pol, test, kw.get("H_", H)):
                r.update(status=status); rws.append(r)
        a = aggregate(rws); a.update(parameter=label, value=value, n_uncertified=sum(r["status"] != "certified" for r in rws) / max(1, len(rws)))
        cert_rows = [r for r in rws if r["status"] == "certified"]
        a.update(n_cert_folds=sum(1 for st in folds if any(r["station"] in st for r in cert_rows)),
                 miss_cert=(np.mean([r["miss"] for r in cert_rows]) if cert_rows else np.nan), n_cert_seqs=len(cert_rows))
        ci = cluster_bootstrap(rws, B=500)
        for k_, (lo, hi) in ci.items():
            a[f"{k_}_lo"], a[f"{k_}_hi"] = lo, hi
        sens.append(a)
    Q = bool(os.environ.get("SE_QUICK"))
    for a_ in ([0.3] if Q else [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]):
        run_setting("alpha", a_, alpha=a_)
    for a_ in ([0.5] if Q else [0.30, 0.40, 0.50, 0.60]):           # certificate validity at a loose budget (2 FA/h)
        run_setting("alpha_b2", a_, alpha=a_, budget=2.0)
    for cf in ([0.05] if Q else [0.01, 0.02, 0.05, 0.1, 0.2]):
        run_setting("c_false", cf, c_false=cf)
    for b_ in ([0.6] if Q else [0.3, 0.5, 0.6, 0.75, 0.9]):
        run_setting("beta", b_, beta=b_)
    for h_ in ([20] if Q else [10, 15, 20, 30]):
        run_setting("horizon", h_, H_=h_)
    for g_ in ([0.0] if Q else [0.0, 0.5, 0.8, 0.9]):
        run_setting("gamma", g_, gamma=g_)
    pd.DataFrame(sens).to_csv(os.path.join(OUT, "sensitivity.csv"), index=False)
    # ------------------------------------------------------------------ 4. gate false-alarm rate on clean test seqs
    g_rows = []
    for fi, (test, cal, calib, table, cfgc, status) in enumerate(fold_fits):
        for s in test:
            calib.gate.reset(); fired = None
            for t in range(s.n_frames):
                if calib.gate.update(s.q[t]):
                    fired = float(s.t_min[t]); break
            g_rows.append(dict(seq_id=s.seq_id, station=s.station, fold=fi, gate_t=fired))
    pd.DataFrame(g_rows).to_csv(os.path.join(OUT, "gate_clean_test.csv"), index=False)
    print("robustness suite done", time.time() - t0)


if __name__ == "__main__":
    main()
