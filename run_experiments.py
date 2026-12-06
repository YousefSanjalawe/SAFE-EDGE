#!/usr/bin/env python3
"""
run_experiments.py -- All offline policy evaluations on the logged tier outputs.

Protocol (site-disjoint): the held-out stations are partitioned into 5 folds (grouped by station). For every
fold, the other folds' sequences are the CALIBRATION set (calibrators, LTT certificates, baseline threshold tuning)
and the fold's sequences are the TEST set. Every sequence is therefore tested exactly once per seed; fold
assignments are re-drawn for 5 seeds. Results are written to results/experiments/*.json|csv.
"""
import os, sys, json, itertools, time, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from safeedge.data import load_condition, load_latency
from safeedge.sim import (Calibrators, ltt_select, choose_config, build_safe_edge, evaluate_policy, aggregate,
                          tune_baseline, BASELINES, TAU_GRID, cluster_bootstrap, paired_tests, holm, safe_edge_grid)
from safeedge.calib import VoIScheduler
from safeedge.policies import SafeEdge

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "configs", "experiment.json")))
OUT = os.path.join(ROOT, "results", "experiments"); os.makedirs(OUT, exist_ok=True)
C = CFG["controller"]
ALPHA, DELTA, H = C["alpha_miss"], C["delta"], C["horizon_min"]
BUDGETS = C["fa_budget_per_h"]; MAIN_BUDGET = C["main_fa_budget_per_h"]
C_MISS, C_FALSE = C["c_miss"], C["c_false"]
N_SEEDS, N_FOLDS, B = C["n_seeds"], C["n_folds"], C["bootstrap_B"]

ap = argparse.ArgumentParser(); ap.add_argument("--tag", default=""); ap.add_argument("--quick", action="store_true")
args = ap.parse_args() if __name__ == "__main__" else ap.parse_args([])
if args.quick:
    N_SEEDS, B = 1, 200


def grouped_folds(seqs, seed):
    """Balanced grouped K-fold over stations (greedy by number of sequences, random tie order)."""
    rng = np.random.default_rng(seed)
    st = {}
    for s in seqs.values():
        st.setdefault(s.station, []).append(s.seq_id)
    names = list(st); rng.shuffle(names)
    names = sorted(names, key=lambda n: -len(st[n]) + rng.uniform(0, 0.5))
    folds = [[] for _ in range(N_FOLDS)]; load = [0] * N_FOLDS
    for n in names:
        i = int(np.argmin(load)); folds[i].append(n); load[i] += len(st[n])
    return folds


def main():
    t0 = time.time()
    seqs = load_condition("clean", args.tag)
    lat = load_latency("clean", args.tag)
    print(f"{len(seqs)} held-out sequences; monitor {lat['monitor_ms']['mean']:.1f} ms, verify {lat['verify_ms']['mean']:.1f} ms")
    all_rows = []          # per-sequence outcomes: seed, fold, method, budget
    chosen = []            # chosen configs
    cal_diags = []
    sweeps_test = []       # test-set outcomes for every threshold (Pareto), seed 0
    ltt_tables = []
    for seed in range(N_SEEDS):
        folds = grouped_folds(seqs, seed)
        for fi, test_st in enumerate(folds):
            test = [s for s in seqs.values() if s.station in test_st]
            cal = [s for s in seqs.values() if s.station not in test_st]
            calib = Calibrators(cal, beta=C["ema_decay"], gamma=C.get("gamma_verify", 0.8))
            cal_diags.append(dict(seed=seed, fold=fi, **calib.diag, n_cal_seqs=len(cal), n_test_seqs=len(test),
                                  gate_h=calib.gate.h, platt_a=calib.platt_e.a, platt_b=calib.platt_e.b))
            table = ltt_select(calib, cal, C, ALPHA, DELTA, C_MISS, C_FALSE, H)
            table["seed"] = seed; table["fold"] = fi; ltt_tables.append(table)
            # ---- SAFE-EDGE at each budget ----
            for bud in BUDGETS:
                cfgc, status = choose_config(table, bud)
                if cfgc is None:
                    continue
                pol = build_safe_edge(calib, cfgc["tau_e"], int(cfgc["k"]), cfgc["lam"], int(cfgc["r"]), C_MISS, C_FALSE)
                rows = evaluate_policy(pol, test, H)
                for r in rows:
                    r.update(seed=seed, fold=fi, method="SAFE-EDGE", budget=bud)
                all_rows += rows
                chosen.append(dict(seed=seed, fold=fi, method="SAFE-EDGE", budget=bud, status=status, **{k: cfgc[k] for k in
                              ["tau_e", "k", "lam", "r", "cal_miss", "cal_fa_per_h", "cal_ms_per_h", "pval"]},
                              band=VoIScheduler(calib.vlik, cfgc["tau_e"], C_MISS, C_FALSE, cfgc["lam"]).band))
            # ---- baselines at each budget ----
            for name in BASELINES:
                sweep_cache = None
                for bud in BUDGETS:
                    tau, status, sw = tune_baseline(name, cal, bud, H)
                    rows = evaluate_policy(BASELINES[name][0](tau), test, H)
                    for r in rows:
                        r.update(seed=seed, fold=fi, method=name, budget=bud)
                    all_rows += rows
                    chosen.append(dict(seed=seed, fold=fi, method=name, budget=bud, status=status, tau_e=tau))
                if seed == 0:
                    for tau in TAU_GRID:
                        for r in evaluate_policy(BASELINES[name][0](tau), test, H):
                            r.update(fold=fi, method=name, tau=tau); sweeps_test.append(r)
            if seed == 0:   # SAFE-EDGE full grid on test for the frontier (certified flag carried from cal)
                taus, ks, lams, rs = safe_edge_grid(C)
                for k, lam, r_ in itertools.product(ks, lams, rs):
                    for tau in taus:
                        pol = build_safe_edge(calib, tau, k, lam, r_, C_MISS, C_FALSE)
                        cert = bool(table[(table.tau_e == tau) & (table.k == k) & (table.lam == lam) & (table.r == r_)].certified.iloc[0])
                        for r in evaluate_policy(pol, test, H):
                            r.update(fold=fi, method="SAFE-EDGE", tau=tau, k=k, lam=lam, r=r_, certified=cert); sweeps_test.append(r)
            print(f"seed {seed} fold {fi} done ({time.time()-t0:.0f}s)", flush=True)
    rows = pd.DataFrame(all_rows); rows.to_csv(os.path.join(OUT, "per_sequence_outcomes.csv"), index=False)
    pd.DataFrame(chosen).to_csv(os.path.join(OUT, "chosen_configs.csv"), index=False)
    pd.DataFrame(cal_diags).to_csv(os.path.join(OUT, "calibration_diagnostics.csv"), index=False)
    pd.concat(ltt_tables).to_csv(os.path.join(OUT, "ltt_tables.csv"), index=False)
    pd.DataFrame(sweeps_test).to_csv(os.path.join(OUT, "sweeps_test_seed0.csv"), index=False)

    # ---- pooled metrics per seed/method/budget, CIs (seed 0) and paired tests vs SAFE-EDGE ----
    summary = []
    for (seed, method, bud), g in rows.groupby(["seed", "method", "budget"]):
        a = aggregate(g.to_dict("records")); a.update(seed=seed, method=method, budget=bud)
        if seed == 0:
            ci = cluster_bootstrap(g.to_dict("records"), B=B, seed=0)
            for k_, (lo, hi) in ci.items():
                a[f"{k_}_lo"], a[f"{k_}_hi"] = lo, hi
        summary.append(a)
    summary = pd.DataFrame(summary); summary.to_csv(os.path.join(OUT, "summary_by_seed.csv"), index=False)
    tests = []
    for bud in BUDGETS:
        se = rows[(rows.seed == 0) & (rows.method == "SAFE-EDGE") & (rows.budget == bud)].to_dict("records")
        for name in BASELINES:
            bl = rows[(rows.seed == 0) & (rows.method == name) & (rows.budget == bud)].to_dict("records")
            if not se or not bl:
                continue
            t = paired_tests(se, bl); t.update(budget=bud, baseline=name); tests.append(t)
    tests = pd.DataFrame(tests)
    for col in [c for c in tests.columns if c.endswith("_p")] if len(tests) else []:
        tests[col + "_holm"] = np.nan
        for bud in BUDGETS:
            m = tests.budget == bud; tests.loc[m, col + "_holm"] = holm(tests.loc[m, col].to_numpy())
    tests.to_csv(os.path.join(OUT, "paired_tests_seed0.csv"), index=False)
    json.dump(dict(latency=lat, alpha=ALPHA, delta=DELTA, H=H, budgets=BUDGETS, main_budget=MAIN_BUDGET, c_miss=C_MISS,
                   c_false=C_FALSE, n_seeds=N_SEEDS, n_folds=N_FOLDS, n_seqs=len(seqs), wall_s=time.time() - t0),
              open(os.path.join(OUT, "run_meta.json"), "w"), indent=2)
    print("main experiment done", time.time() - t0)


if __name__ == "__main__":
    main()
