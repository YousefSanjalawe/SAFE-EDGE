#!/usr/bin/env python3
"""make_figures.py -- all manuscript figures (PNG, 300 dpi) from the data and result files. Each figure function is
independent and skipped if its inputs are missing."""
import os, sys, json
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
RES = os.path.join(ROOT, "results", "experiments")
CFG = json.load(open(os.path.join(ROOT, "configs", "experiment.json")))
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.25})
PAL = {"SAFE-EDGE": "#1b6ca8", "SAFE-EDGE+gate": "#0b3d91", "FullRes": "#c0392b", "FullRes-k2": "#e67e22", "MonPersist": "#7f8c8d",
       "ConfOnly": "#95a5a6", "EMA": "#8e44ad", "Periodic": "#16a085", "UncTrig": "#d35400", "Cascade": "#2e8b57"}
LABEL = {"SAFE-EDGE": "SAFE-EDGE (ours)", "SAFE-EDGE+gate": "SAFE-EDGE + gate", "FullRes": "Fixed full-res YOLO",
         "FullRes-k2": "Full-res, 2-frame persistence", "MonPersist": "Dual-threshold persistence (3-of-5)",
         "ConfOnly": "Confidence-only", "EMA": "EMA smoothing", "Periodic": "Periodic verification",
         "UncTrig": "Uncertainty-triggered", "Cascade": "Two-stage cascade"}
ORDER = ["SAFE-EDGE", "FullRes", "FullRes-k2", "Cascade", "UncTrig", "Periodic", "MonPersist", "EMA", "ConfOnly"]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png")); plt.close(fig); print("wrote", name)


# ------------------------------------------------------------------------------------ dataset
def fig_dataset():
    fr = pd.read_csv(os.path.join(ROOT, "data/processed/frames.csv")); sq = pd.read_csv(os.path.join(ROOT, "data/processed/sequences.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    ax[0].hist(sq.n_frames, bins=np.arange(0, 130, 5), color="#1b6ca8", alpha=0.85); ax[0].set_xlabel("frames per camera-day sequence (1 frame/min)"); ax[0].set_ylabel("sequences")
    cnt = fr.groupby(["station", "role"]).size().unstack(fill_value=0).sort_values(by=list(fr.role.unique())[0] if False else None, axis=0) if False else fr.groupby(["station", "role"]).size().unstack(fill_value=0)
    cnt = cnt.loc[cnt.sum(1).sort_values(ascending=False).index]
    bottom = np.zeros(len(cnt))
    for role, col in [("detector-train", "#c0392b"), ("held-out", "#1b6ca8")]:
        if role in cnt:
            ax[1].bar(range(len(cnt)), cnt[role], bottom=bottom, color=col, label=role); bottom += cnt[role].to_numpy()
    ax[1].set_xticks(range(len(cnt))); ax[1].set_xticklabels(cnt.index, rotation=90, fontsize=7); ax[1].set_ylabel("frames"); ax[1].legend(fontsize=7); ax[1].set_xlabel("station (site)")
    b = fr.boxes.apply(lambda s: json.loads(s)[0]); w = b.apply(lambda x: x[2] - x[0]); h = b.apply(lambda x: x[3] - x[1])
    ax[2].scatter(fr.t_min, np.sqrt(w * h), s=4, alpha=0.3, color="#1b6ca8"); ax[2].set_xlabel("minutes since first annotated frame"); ax[2].set_ylabel("sqrt(box area) [px, native]"); ax[2].set_yscale("log")
    save(fig, "fig_dataset_overview")
    # example frames with boxes and tile grid
    ex = fr[fr.role == "held-out"].groupby("seq_id").first().reset_index()
    picks = ex.sample(4, random_state=3)
    fig, ax = plt.subplots(1, 4, figsize=(12, 2.6))
    for a, (_, r) in zip(ax, picks.iterrows()):
        im = cv2.cvtColor(cv2.imread(os.path.join(ROOT, r.path)), cv2.COLOR_BGR2RGB); a.imshow(im)
        T = CFG["tile_px"]
        for x in range(0, r.W // T * T + 1, T): a.axvline(x, color="w", lw=0.3, alpha=0.6)
        for y in range(0, r.H // T * T + 1, T): a.axhline(y, color="w", lw=0.3, alpha=0.6)
        for (x1, y1, x2, y2) in json.loads(r.boxes):
            a.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="red", lw=1.2))
        a.set_title(f"{r.camera}  t=0", fontsize=7); a.axis("off"); a.grid(False)
    save(fig, "fig_example_frames")


# ------------------------------------------------------------------------------------ detector
def fig_detector():
    ds = []
    for sub, off in [("detector_stage1/yolov8n_smoke", 0), ("detector/yolov8n_smoke_stage2", 25)]:
        p = os.path.join(ROOT, "results", sub, "results.csv")
        if os.path.exists(p):
            d = pd.read_csv(p); d.columns = [c.strip() for c in d.columns]; d["epoch"] = d.epoch + off; ds.append(d)
    if not ds:
        return
    d = pd.concat(ds, ignore_index=True)
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.6))
    ax[0].plot(d.epoch, d["train/box_loss"], label="box"); ax[0].plot(d.epoch, d["train/cls_loss"], label="cls"); ax[0].plot(d.epoch, d["train/dfl_loss"], label="dfl"); ax[0].set_title("training losses"); ax[0].legend(fontsize=7); ax[0].set_xlabel("epoch")
    ax[1].plot(d.epoch, d["val/box_loss"], label="box"); ax[1].plot(d.epoch, d["val/cls_loss"], label="cls"); ax[1].set_title("validation losses (held-out camera-days)"); ax[1].legend(fontsize=7); ax[1].set_xlabel("epoch")
    ax[2].plot(d.epoch, d["metrics/mAP50(B)"], label="mAP@0.5"); ax[2].plot(d.epoch, d["metrics/mAP50-95(B)"], label="mAP@0.5:0.95"); ax[2].plot(d.epoch, d["metrics/recall(B)"], label="recall"); ax[2].plot(d.epoch, d["metrics/precision(B)"], label="precision"); ax[2].legend(fontsize=7); ax[2].set_xlabel("epoch"); ax[2].set_title("validation metrics")
    for a in ax:
        a.axvline(25.5, color="k", ls=":", lw=0.8)
    save(fig, "fig_detector_training")


# ------------------------------------------------------------------------------------ scores / calibration
def fig_scores_calibration():
    from safeedge.data import load_condition
    from safeedge.sim import Calibrators
    try:
        seqs = load_condition("clean")
    except FileNotFoundError:
        return
    allseq = list(seqs.values())
    cal = Calibrators(allseq, beta=CFG["controller"]["ema_decay"])
    M, V, Y, E = [], [], [], []
    for s in allseq:
        e = np.zeros(s.m.shape[1])
        for t in range(s.n_frames):
            e = cal.beta * e + (1 - cal.beta) * s.m[t]; ok = s.y[t] >= 0
            M.append(s.m[t][ok]); V.append(s.v[t][ok]); Y.append(s.y[t][ok]); E.append(e[ok].copy())
    M, V, Y, E = map(np.concatenate, (M, V, Y, E))
    fig, ax = plt.subplots(1, 4, figsize=(12, 2.7))
    bins = np.linspace(0, 1, 41)
    ax[0].hist(M[Y == 0], bins, color="#7f8c8d", alpha=0.7, label="negative tiles", density=True); ax[0].hist(M[Y == 1], bins, color="#c0392b", alpha=0.6, label="positive tiles", density=True); ax[0].set_yscale("log"); ax[0].set_title("monitor-tier tile score $m$"); ax[0].legend(fontsize=7)
    ax[1].hist(V[Y == 0], bins, color="#7f8c8d", alpha=0.7, density=True); ax[1].hist(V[Y == 1], bins, color="#c0392b", alpha=0.6, density=True); ax[1].set_yscale("log"); ax[1].set_title("verify-tier tile score $v$")
    for a, (x, nm, pl) in zip(ax[2:], [(E, "EMA evidence $e$", cal.platt_e), (V, "verify score $v$", cal.platt_v)]):
        for arr, lab, col in [(x, "raw", "#7f8c8d"), (pl.prob(x), "Platt-calibrated", "#1b6ca8")]:
            q = np.quantile(arr, np.linspace(0, 1, 11)); q[-1] += 1e-9; idx = np.clip(np.digitize(arr, q) - 1, 0, 9)
            xs = [arr[idx == b].mean() for b in range(10)]; ys = [Y[idx == b].mean() for b in range(10)]
            a.plot(xs, ys, "o-", ms=3, label=lab, color=col)
        a.plot([0, 1], [0, 1], "k--", lw=0.7); a.set_xlabel("predicted probability"); a.set_ylabel("empirical positive rate"); a.set_title("reliability: " + nm); a.legend(fontsize=7); a.set_xscale("log"); a.set_yscale("log")
    save(fig, "fig_scores_calibration")
    # VoI curves
    from safeedge.calib import voi_table
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.7))
    cf = CFG["controller"]["c_false"]
    for tau in [0.2, 0.5, 0.8]:
        g, v = voi_table(cal.vlik, tau, 1.0, cf); ax[0].plot(g, v, label=f"$\\tau_e$={tau}")
    for lam in CFG["controller"]["lam_grid"]:
        ax[0].axhline(lam, ls=":", lw=0.7, color="gray")
    ax[0].set_xlabel("posterior $p$ before verification"); ax[0].set_ylabel("VoI (risk units, $c_{miss}=1$)"); ax[0].legend(fontsize=7); ax[0].set_title(f"value of a verification ($c_{{false}}$={cf})")
    ax[1].plot(cal.vlik.centers, cal.vlik.p1, "o-", ms=3, color="#c0392b", label="P(v | positive)"); ax[1].plot(cal.vlik.centers, cal.vlik.p0, "o-", ms=3, color="#7f8c8d", label="P(v | negative)"); ax[1].set_yscale("log"); ax[1].legend(fontsize=7); ax[1].set_xlabel("verify score bin"); ax[1].set_title("verify-tier likelihoods")
    save(fig, "fig_voi")


# ------------------------------------------------------------------------------------ LTT
def fig_ltt():
    p = os.path.join(RES, "ltt_tables.csv")
    if not os.path.exists(p):
        return
    t = pd.read_csv(p); t = t[(t.seed == 0)]
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
    for fi, g in t[(t.k == 1) & (t.lam == t.lam.min()) & (t.r == 1)].groupby("fold"):
        ax[0].plot(g.tau_e, g.cal_miss, "-", lw=1, alpha=0.8, label=f"fold {fi}")
        c = g[g.certified]; ax[0].plot(c.tau_e, c.cal_miss, "o", ms=2.5, color="k")
    ax[0].axhline(CFG["controller"]["alpha_miss"], color="r", ls="--", lw=0.8, label=r"$\alpha$"); ax[0].set_xlabel(r"escalation threshold $\tau_e$"); ax[0].set_ylabel("calibration miss rate @ H"); ax[0].legend(fontsize=6, ncol=2); ax[0].set_title("fixed-sequence LTT (dots = certified)")
    for fi, g in t[(t.k == 1) & (t.lam == t.lam.min()) & (t.r == 1)].groupby("fold"):
        ax[1].semilogy(g.tau_e, g.pval, lw=1, alpha=0.8)
    nch = len(CFG["controller"]["k_grid"]) * len(CFG["controller"]["lam_grid"]) * len(CFG["controller"]["duty_grid"]); ax[1].axhline(CFG["controller"]["delta"] / nch, color="r", ls="--", lw=0.8, label=r"$\delta$ / #chains"); ax[1].set_xlabel(r"$\tau_e$"); ax[1].set_ylabel("Hoeffding-Bentkus p-value"); ax[1].legend(fontsize=7)
    save(fig, "fig_ltt")


# ------------------------------------------------------------------------------------ frontiers
def fig_frontiers():
    p = os.path.join(RES, "sweeps_test_seed0.csv")
    if not os.path.exists(p):
        return
    from safeedge.sim import aggregate
    sw = pd.read_csv(p)
    pts = []
    for name, g in sw[sw.method != "SAFE-EDGE"].groupby("method"):
        for tau, gg in g.groupby("tau"):
            a = aggregate(gg.to_dict("records")); a.update(method=name, tau=tau); pts.append(a)
    se = sw[sw.method == "SAFE-EDGE"]
    for (tau, k, lam, r), gg in se.groupby(["tau", "k", "lam", "r"]):
        a = aggregate(gg.to_dict("records")); a.update(method="SAFE-EDGE", tau=tau, k=k, lam=lam, r=r, certified=bool(gg.certified.all())); pts.append(a)
    pts = pd.DataFrame(pts); pts.to_csv(os.path.join(RES, "frontier_points.csv"), index=False)
    def pareto(d, xcol, ycol):
        d = d.sort_values([xcol, ycol]); out = []; best = np.inf
        for _, r in d.iterrows():
            if r[ycol] < best:
                out.append(r); best = r[ycol]
        return pd.DataFrame(out)
    from matplotlib.ticker import LogLocator, ScalarFormatter
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.4))
    for a, xcol, xl in zip(ax, ["fa_per_h", "ms_per_h", "gflops_per_h"], ["false alerts per camera-hour", "inference ms / camera-hour (CPU), FA $\\leq$ 2/h", "GFLOPs / camera-hour, FA $\\leq$ 2/h"]):
        ptsx = pts if xcol == "fa_per_h" else pts[pts.fa_per_h <= 2.0]
        for name in ORDER[1:]:
            d = ptsx[ptsx.method == name]; f = pareto(d, xcol, "miss")
            a.plot(f[xcol].clip(lower=0.02 if xcol == "fa_per_h" else None), f.miss, "-", color=PAL[name], lw=1, alpha=0.9, label=LABEL[name])
            a.plot(d[xcol].clip(lower=0.02 if xcol == "fa_per_h" else None), d.miss, ".", color=PAL[name], ms=2, alpha=0.25)
        d = ptsx[ptsx.method == "SAFE-EDGE"]; f = pareto(d, xcol, "miss")
        a.plot(d[xcol].clip(lower=0.02 if xcol == "fa_per_h" else None), d.miss, ".", color=PAL["SAFE-EDGE"], ms=2, alpha=0.25)
        a.plot(f[xcol].clip(lower=0.02 if xcol == "fa_per_h" else None), f.miss, "-", color=PAL["SAFE-EDGE"], lw=2.4, label="SAFE-EDGE (all configurations)")
        c = d[d.certified]
        if len(c):
            a.plot(c[xcol], c.miss, "o", mfc="none", mec="k", ms=4, label="SAFE-EDGE, LTT-certified")
        a.set_xlabel(xl); a.set_ylabel("event miss rate @ H=20 min (test, pooled)"); a.set_xscale("log")
        a.xaxis.set_major_locator(LogLocator(base=10, numticks=6)); a.xaxis.set_minor_formatter(plt.NullFormatter())
    ax[0].set_xlim(0.015, 15); ax[0].legend(fontsize=6, loc="upper right")
    ax[0].axvspan(0.1, 2.0, color="gray", alpha=0.08)
    save(fig, "fig_pareto")


# ------------------------------------------------------------------------------------ main results
def fig_main_results():
    p = os.path.join(RES, "summary_by_seed.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p); budgets = sorted(s.budget.unique())
    fig, ax = plt.subplots(1, 4, figsize=(13, 3))
    for a, col, yl in zip(ax, ["miss", "fa_per_h", "tta_mean_cens", "ms_per_h"], ["miss rate @ H", "false alerts / camera-hour", "mean time-to-alert (censored at H) [min]", "inference ms / camera-hour"]):
        for name in ORDER:
            g = s[s.method == name].groupby("budget")[col].agg(["mean", "std"]).reindex(budgets)
            a.errorbar(np.arange(len(budgets)) + 0.04 * ORDER.index(name) - 0.16, g["mean"], yerr=g["std"], fmt="o-", ms=3, lw=1, capsize=2, color=PAL[name], label=LABEL[name])
        a.set_xticks(range(len(budgets))); a.set_xticklabels([str(b) for b in budgets]); a.set_xlabel("false-alert budget (per camera-hour)"); a.set_ylabel(yl)
        if col in ("ms_per_h",):
            a.set_yscale("log")
    ax[1].plot(range(len(budgets)), budgets, "k--", lw=0.8, label="budget")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.suptitle("Pooled site-disjoint test results, mean ± s.d. over 5 fold-assignment seeds", fontsize=9); fig.tight_layout()
    save(fig, "fig_main_results")
    # TTA CDF at main budget, seed 0
    r = pd.read_csv(os.path.join(RES, "per_sequence_outcomes.csv")); mb = CFG["controller"]["main_fa_budget_per_h"]
    r = r[(r.seed == 0) & (r.budget == mb)]
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for name in ORDER:
        g = r[r.method == name]; t = np.sort(g.tta.dropna().to_numpy()); y = np.arange(1, len(t) + 1) / len(g)
        ax.step(np.concatenate([[0], t]), np.concatenate([[0], y]), where="post", color=PAL[name], lw=2 if name == "SAFE-EDGE" else 1, label=LABEL[name])
    ax.axvline(CFG["controller"]["horizon_min"], color="k", ls="--", lw=0.7); ax.set_xlabel("minutes after first annotated smoke frame"); ax.set_ylabel("fraction of events alerted (true alert)"); ax.legend(fontsize=6); ax.set_title(f"time-to-alert, budget {mb}/h", fontsize=8)
    save(fig, "fig_tta_cdf")


# ------------------------------------------------------------------------------------ robustness
def fig_robustness():
    p = os.path.join(RES, "robustness_summary.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p); conds = [c for c in ["clean"] + [f"{c}_s{CFG['corruption_severity']}" for c in CFG["corruptions"]] + CFG.get("extra_conditions", []) + ["dropped30"] if c in set(s.condition)]
    methods = ["SAFE-EDGE", "SAFE-EDGE+gate", "FullRes", "Cascade", "UncTrig", "MonPersist"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3))
    w = 0.13
    for a, col, yl in zip(ax, ["miss", "fa_per_h", "ms_per_h"], ["miss rate @ H", "false alerts / camera-hour", "inference ms / camera-hour"]):
        for i, m in enumerate(methods):
            g = s[s.method == m].set_index("condition").reindex(conds)
            if g[col].isna().all():
                continue
            err = np.array([g[col] - g[col + "_lo"], g[col + "_hi"] - g[col]]).clip(0)
            a.bar(np.arange(len(conds)) + (i - 2.5) * w, g[col], w, yerr=err, color=PAL[m], label=LABEL[m], capsize=1.5, error_kw=dict(lw=0.6))
        a.set_xticks(range(len(conds))); a.set_xticklabels([c.replace("_s2", "") for c in conds], rotation=30, fontsize=7); a.set_ylabel(yl)
    ax[2].set_yscale("log"); ax[0].legend(fontsize=6)
    save(fig, "fig_robustness")
    g = s[s.method == "SAFE-EDGE+gate"].set_index("condition").reindex(conds)
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.7))
    ax[0].bar(range(len(conds)), g.gate_rate, color="#0b3d91"); ax[0].set_xticks(range(len(conds))); ax[0].set_xticklabels([c.replace("_s2", "") for c in conds], rotation=30, fontsize=7); ax[0].set_ylabel("fraction of test sequences gated")
    ax[1].bar(range(len(conds)), g.gate_delay_med, color="#0b3d91"); ax[1].set_xticks(range(len(conds))); ax[1].set_xticklabels([c.replace("_s2", "") for c in conds], rotation=30, fontsize=7); ax[1].set_ylabel("median gate delay [min]")
    save(fig, "fig_gate")


def fig_ablation_sensitivity():
    p = os.path.join(RES, "ablation_summary.csv")
    if os.path.exists(p):
        s = pd.read_csv(p)
        fig, ax = plt.subplots(1, 3, figsize=(12, 3))
        y = np.arange(len(s))
        for a, col, xl in zip(ax, ["miss", "fa_per_h", "ms_per_h"], ["miss rate @ H", "false alerts / camera-hour", "inference ms / camera-hour"]):
            err = np.array([s[col] - s[col + "_lo"], s[col + "_hi"] - s[col]]).clip(0)
            a.barh(y, s[col], xerr=err, color=["#1b6ca8"] + ["#95a5a6"] * (len(s) - 1), capsize=2); a.set_yticks(y); a.set_yticklabels(s.variant, fontsize=7); a.invert_yaxis(); a.set_xlabel(xl)
        ax[2].set_xscale("log"); save(fig, "fig_ablation")
    p = os.path.join(RES, "sensitivity.csv")
    if os.path.exists(p):
        s = pd.read_csv(p); params = list(dict.fromkeys(s.parameter))
        fig, ax = plt.subplots(1, len(params), figsize=(3.2 * len(params), 2.8))
        for a, pr in zip(np.atleast_1d(ax), params):
            g = s[s.parameter == pr]
            a.errorbar(g.value, g.miss, yerr=[g.miss - g.miss_lo, g.miss_hi - g.miss], fmt="o-", color="#1b6ca8", capsize=2, label="miss rate")
            a2 = a.twinx(); a2.plot(g.value, g.fa_per_h, "s--", color="#c0392b", label="FA / h"); a2.plot(g.value, g.ms_per_h / g.ms_per_h.max(), "^:", color="#16a085", label="compute (rel.)")
            a.set_xlabel({"alpha": r"risk target $\alpha$", "c_false": r"$c_{false}$", "beta": r"EMA decay $\beta$", "horizon": "horizon H [min]", "gamma": r"verification memory $\gamma$", "alpha_b2": r"risk target $\alpha$ (budget 2/h)"}[pr]); a.set_ylabel("miss rate"); a2.set_ylabel("FA/h, rel. compute")
            if pr.startswith("alpha"):
                a.plot(g.value, g.value, "k--", lw=0.7)
                if "miss_cert" in g:
                    a.plot(g.value, g.miss_cert, "D", color="k", ms=4, label="miss (certified folds)")
            a.legend(fontsize=6, loc="upper left"); a2.legend(fontsize=6, loc="upper right")
        save(fig, "fig_sensitivity")


def fig_timeline():
    from safeedge.data import load_condition
    from safeedge.sim import Calibrators, build_safe_edge
    from run_experiments import grouped_folds
    try:
        seqs = load_condition("clean")
    except FileNotFoundError:
        return
    ch = pd.read_csv(os.path.join(RES, "chosen_configs.csv")); mb = CFG["controller"]["main_fa_budget_per_h"]
    c = ch[(ch.seed == 0) & (ch.fold == 0) & (ch.method == "SAFE-EDGE") & (ch.budget == mb)].iloc[0]
    folds = grouped_folds(seqs, 0); test = [s for s in seqs.values() if s.station in folds[0]]; cal = [s for s in seqs.values() if s.station not in folds[0]]
    calib = Calibrators(cal, beta=CFG["controller"]["ema_decay"], gamma=CFG["controller"].get("gamma_verify", 0.8))
    pol = build_safe_edge(calib, c.tau_e, int(c.k), c.lam, int(c.r), 1.0, CFG["controller"]["c_false"])
    # pick the longest test sequence on which the controller raises a true alert (fall back to the longest)
    cands = [q for q in test if any(a[2] == 1 for a in pol.run(q)["alerts"])] or test
    s = max(cands, key=lambda q: q.n_frames)
    # replay with instrumentation (the policy records its own posterior and verification set)
    T, K = s.m.shape; band = pol.sched.band
    pol.trace = []; res = pol.run(s)
    P = np.array([tr[0] for tr in pol.trace]); VER = np.array([tr[1] for tr in pol.trace])
    pos = np.where((s.y == 1).any(0))[0]
    fig, ax = plt.subplots(2, 1, figsize=(8, 4), sharex=True)
    for j in range(K):
        ax[0].plot(s.t_min, P[:, j], color="#c0392b" if j in pos else "#95a5a6", lw=1.4 if j in pos else 0.6, alpha=0.9 if j in pos else 0.5)
    if band:
        ax[0].axhspan(band[0], band[1], color="#f1c40f", alpha=0.15, label="VoI verification band")
    ax[0].axhline(c.tau_e, color="k", ls="--", lw=0.8, label=r"$\tau_e$ (certified)"); ax[0].set_ylabel(r"fused posterior $\tilde p_t$ per tile"); ax[0].legend(fontsize=7); ax[0].set_yscale("log")
    for t in range(T):
        for j in np.where(VER[t])[0]:
            ax[1].plot(s.t_min[t], j, "s", ms=3, color="#f39c12")
    for (tt, j, lab, mode) in res["alerts"]:
        ax[1].plot(tt, j, "*" if lab == 1 else "x", ms=11 if lab == 1 else 7, color="#c0392b" if lab == 1 else "k")
    ax[1].set_ylabel("tile index"); ax[1].set_xlabel("minutes since first annotated smoke frame"); ax[1].set_title("verification actions (squares) and alerts (star = true, x = false)", fontsize=8)
    ax[1].set_yticks(range(K)); ax[1].set_yticklabels([("smoke" if j in pos else "") for j in range(K)], fontsize=6)
    fig.suptitle(f"{s.seq_id} (test sequence)", fontsize=8)
    save(fig, "fig_timeline")


def fig_latency():
    import glob
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, "results/logs/*/latency.json"))):
        j = json.load(open(d)); rows.append(dict(cond=os.path.basename(os.path.dirname(d)), mon=j["monitor_ms"]["p50"], mon95=j["monitor_ms"]["p95"], ver=j["verify_ms"]["p50"], ver95=j["verify_ms"]["p95"]))
    if not rows:
        return
    r = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(5, 2.6)); x = np.arange(len(r))
    ax.bar(x - 0.2, r.mon, 0.4, label="monitor tier (full frame @640)", color="#1b6ca8"); ax.bar(x + 0.2, r.ver, 0.4, label="verify tier (native tile @512)", color="#c0392b")
    ax.errorbar(x - 0.2, r.mon, yerr=[np.zeros(len(r)), r.mon95 - r.mon], fmt="none", color="k", lw=0.7); ax.errorbar(x + 0.2, r.ver, yerr=[np.zeros(len(r)), r.ver95 - r.ver], fmt="none", color="k", lw=0.7)
    ax.set_xticks(x); ax.set_xticklabels(r.cond, rotation=30, fontsize=7); ax.set_ylabel("latency per call [ms] (p50, bar to p95)"); ax.legend(fontsize=7)
    save(fig, "fig_latency")


if __name__ == "__main__":
    which = sys.argv[1:] or ["dataset", "detector", "scores", "ltt", "frontiers", "main", "robustness", "ablation", "timeline", "latency"]
    for w in which:
        {"dataset": fig_dataset, "detector": fig_detector, "scores": fig_scores_calibration, "ltt": fig_ltt, "frontiers": fig_frontiers,
         "main": fig_main_results, "robustness": fig_robustness, "ablation": fig_ablation_sensitivity, "timeline": fig_timeline, "latency": fig_latency}[w]()
