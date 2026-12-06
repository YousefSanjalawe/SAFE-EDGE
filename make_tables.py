#!/usr/bin/env python3
"""make_tables.py -- LaTeX tables (tables/*.tex) and the macro file paper/sections/numbers.tex from result files."""
import os, sys, json, glob, platform
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "experiments"); TAB = os.path.join(ROOT, "tables"); os.makedirs(TAB, exist_ok=True)
CFG = json.load(open(os.path.join(ROOT, "configs", "experiment.json"))); C = CFG["controller"]
MB = C["main_fa_budget_per_h"]
LABEL = {"SAFE-EDGE": "\\textbf{SAFE-EDGE (ours)}", "SAFE-EDGE+gate": "SAFE-EDGE+gate", "FullRes": "FullRes", "FullRes-k2": "FullRes-k2",
         "MonPersist": "MonPersist", "ConfOnly": "ConfOnly", "EMA": "EMA", "Periodic": "Periodic", "UncTrig": "UncTrig", "Cascade": "Cascade"}
ORDER = ["SAFE-EDGE", "FullRes", "FullRes-k2", "Cascade", "UncTrig", "Periodic", "MonPersist", "EMA", "ConfOnly"]
NUM = {}


DIGITS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def macro(name, value, fmt="{:.3f}"):
    name = "".join(DIGITS.get(ch, ch) for ch in name).replace("_", "").replace("-", "").replace("+", "")
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def ci(v, lo, hi, f="{:.3f}"):
    return f"{f.format(v)} [{f.format(lo)},{f.format(hi)}]"


WIDE = {"tab_calibration", "tab_main", "tab_paired_tests", "tab_chosen_configs", "tab_all_budgets"}


def write(name, s):
    if name in WIDE:
        s = s.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{\\begin{tabular}", 1)
        s = s[::-1].replace("}ralubat{dne\\", "}}ralubat{dne\\", 1)[::-1]
    open(os.path.join(TAB, name + ".tex"), "w").write(s); print("wrote", name)


def p_fmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------------------- dataset numbers
fr = pd.read_csv(os.path.join(ROOT, "data/processed/frames.csv")); sq = pd.read_csv(os.path.join(ROOT, "data/processed/sequences.csv"))
ti = pd.read_csv(os.path.join(ROOT, "data/processed/tiles.csv"))
macro("NumFramesTotal", len(fr), "{:d}"); macro("NumCameras", fr.camera.nunique(), "{:d}"); macro("NumSeqTotal", len(sq), "{:d}")
macro("NumBoxesTotal", int(fr.n_boxes.sum()), "{:d}"); macro("NumMultiBox", int((fr.n_boxes > 1).sum()), "{:d}")
macro("NumStationsTotal", fr.station.nunique(), "{:d}")
macro("NumFramesTrain", int((fr.role == "detector-train").sum()), "{:d}"); macro("NumSeqTrain", int((sq.role == "detector-train").sum()), "{:d}")
macro("NumFramesHeld", int((fr.role == "held-out").sum()), "{:d}"); macro("NumSeqHeld", int((sq.role == "held-out").sum()), "{:d}")
macro("NumStationsHeld", fr[fr.role == "held-out"].station.nunique(), "{:d}")
hl = ti[ti.seq_id.isin(sq[sq.role == "held-out"].seq_id)]
macro("NumTilesPos", int((hl.label == "positive").sum()), "{:d}"); macro("NumTilesAmb", int((hl.label == "ambiguous").sum()), "{:d}"); macro("NumTilesNeg", int((hl.label == "negative").sum()), "{:d}")
macro("SeqMinFrames", int(sq.n_frames.min()), "{:d}"); macro("SeqMaxFrames", int(sq.n_frames.max()), "{:d}"); macro("SeqMedFrames", int(sq.n_frames.median()), "{:d}")
hs = sq[sq.role == "held-out"]; macro("HeldHours", hs.n_frames.sum() / 60.0, "{:.1f}")
b0 = fr[fr.frame_idx == 0].boxes.apply(lambda s: json.loads(s)[0]); side = np.sqrt((b0.apply(lambda x: x[2] - x[0]) * b0.apply(lambda x: x[3] - x[1])))
macro("MedBoxSide", int(side.median()), "{:d}"); macro("MedBoxSideMon", int(side.median() / (fr[fr.frame_idx == 0].W / 640).median()), "{:d}")
ydir = os.path.join(ROOT, "data/processed/yolo/images")
macro("DetTrainImgs", len(os.listdir(os.path.join(ydir, "train"))), "{:d}"); macro("DetValImgs", len(os.listdir(os.path.join(ydir, "val"))), "{:d}")
macro("RiskAlpha", C["alpha_miss"], "{:.2f}"); macro("RiskDelta", C["delta"], "{:.2f}"); macro("HorizonMin", C["horizon_min"], "{:d}")
macro("CPUModel", "Intel Xeon @ 2.10 GHz (cloud vCPU)"); macro("RAMGB", 7, "{:d}")
try:
    import torch, ultralytics
    macro("TorchVersion", torch.__version__.split("+")[0]); macro("UltraVersion", ultralytics.__version__)
except Exception:
    macro("TorchVersion", "2.x"); macro("UltraVersion", "8.x")

# ---------------------------------------------------------------------------- detector
_ds = []
for _sub, _off in [("detector_stage1/yolov8n_smoke", 0), ("detector/yolov8n_smoke_stage2", 25)]:
    _p = os.path.join(ROOT, "results", _sub, "results.csv")
    if os.path.exists(_p):
        _d = pd.read_csv(_p); _d.columns = [c.strip() for c in _d.columns]; _d["epoch"] = _d.epoch + _off; _ds.append(_d)
if _ds:
    d = pd.concat(_ds, ignore_index=True)
    best = d.loc[d["metrics/mAP50(B)"].idxmax()]
    macro("DetEpochs", int(d.epoch.max()), "{:d}"); macro("DetBestEpoch", int(best.epoch), "{:d}")
    st1 = d[d.epoch <= 25]; macro("DetStageOnemAP", st1["metrics/mAP50(B)"].max())
    macro("DetmAPfifty", best["metrics/mAP50(B)"]); macro("DetmAP", best["metrics/mAP50-95(B)"]); macro("DetP", best["metrics/precision(B)"]); macro("DetR", best["metrics/recall(B)"])
    hrs = 0.0
    for _m in ["results/detector_stage1/yolov8n_smoke/train_meta.json", "results/detector/yolov8n_smoke_stage2/train_meta.json"]:
        _m = os.path.join(ROOT, _m)
        if os.path.exists(_m):
            hrs += json.load(open(_m))["train_wall_s"] / 3600
    macro("DetTrainHours", hrs, "{:.1f}")
    s = "\\begin{table}[!htbp]\\centering\\small\\caption{YOLOv8n fine-tuning on the detector-train stations: validation on two held-out camera-days (full frames and native crops); epochs 1--25 are stage 1 ($\\mathrm{lr}_0=0.01$), 26--45 stage 2 ($\\mathrm{lr}_0=0.002$ from the best stage-1 checkpoint); best epoch by mAP@0.5.}\\label{tab:detector}\n"
    s += "\\begin{tabular}{@{}lcccc@{}}\\toprule Epoch & Precision & Recall & mAP@0.5 & mAP@0.5:0.95\\\\\\midrule\n"
    for _, r in d.iloc[::max(1, len(d) // 8)].iterrows():
        s += f"{int(r.epoch)} & {r['metrics/precision(B)']:.3f} & {r['metrics/recall(B)']:.3f} & {r['metrics/mAP50(B)']:.3f} & {r['metrics/mAP50-95(B)']:.3f}\\\\\n"
    s += f"\\midrule best ({int(best.epoch)}) & {best['metrics/precision(B)']:.3f} & {best['metrics/recall(B)']:.3f} & {best['metrics/mAP50(B)']:.3f} & {best['metrics/mAP50-95(B)']:.3f}\\\\\n\\bottomrule\\end{{tabular}}\\end{{table}}\n"
    write("tab_detector", s)

# ---------------------------------------------------------------------------- latency
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "results/logs/*/latency.json"))):
    j = json.load(open(f)); rows.append(dict(cond=os.path.basename(os.path.dirname(f)), **{"mon50": j["monitor_ms"]["p50"], "mon95": j["monitor_ms"]["p95"], "ver50": j["verify_ms"]["p50"], "ver95": j["verify_ms"]["p95"], "nm": j["monitor_ms"]["n"], "nv": j["verify_ms"]["n"]}))
if rows:
    lt = pd.DataFrame(rows); cl = lt[lt.cond == "clean"].iloc[0]
    macro("LatMon", cl.mon50, "{:.0f}"); macro("LatMonNN", cl.mon95, "{:.0f}"); macro("LatVer", cl.ver50, "{:.0f}"); macro("LatVerNN", cl.ver95, "{:.0f}")
    macro("NumInferClean", int(cl.nm + cl.nv), "{:d}"); macro("NumInferAll", int(lt.nm.sum() + lt.nv.sum()), "{:d}")
    s = "\\begin{table}[!htbp]\\centering\\small\\caption{Measured per-call latency (ms, p50 / p95) of the two tiers on the evaluation CPU, per logged condition; $n$ = number of calls.}\\label{tab:latency}\n\\begin{tabular}{@{}lrrrrr@{}}\\toprule Condition & monitor p50 & monitor p95 & verify p50 & verify p95 & $n$ calls\\\\\\midrule\n"
    for _, r in lt.iterrows():
        s += f"{r.cond.replace('_', ' ')} & {r.mon50:.0f} & {r.mon95:.0f} & {r.ver50:.0f} & {r.ver95:.0f} & {int(r.nm + r.nv)}\\\\\n"
    s += "\\bottomrule\\end{tabular}\\end{table}\n"; write("tab_latency", s)

# ---------------------------------------------------------------------------- tier discrimination on held-out tiles
try:
    from safeedge.data import load_condition
    from sklearn.metrics import roc_auc_score, average_precision_score
    _seqs = load_condition("clean")
    _M = np.concatenate([q.m.ravel() for q in _seqs.values()]); _V = np.concatenate([q.v.ravel() for q in _seqs.values()]); _Y = np.concatenate([q.y.ravel() for q in _seqs.values()])
    _ok = _Y >= 0
    macro("AUCmonitor", roc_auc_score(_Y[_ok], _M[_ok])); macro("APmonitor", average_precision_score(_Y[_ok], _M[_ok]))
    macro("AUCverify", roc_auc_score(_Y[_ok], _V[_ok])); macro("APverify", average_precision_score(_Y[_ok], _V[_ok]))
except Exception as e:
    print("tier discrimination skipped:", e)

# ---------------------------------------------------------------------------- calibration diagnostics
p = os.path.join(RES, "calibration_diagnostics.csv")
if os.path.exists(p):
    cd = pd.read_csv(p); m = cd.mean(numeric_only=True)
    macro("NumCalMin", int(cd.n_cal_seqs.min()), "{:d}"); macro("NumCalMax", int(cd.n_cal_seqs.max()), "{:d}")
    for k in ["brier_raw_e", "brier_e", "ece_raw_e", "ece_e", "brier_raw_v", "brier_v", "ece_raw_v", "ece_v", "prior", "brier_fused", "ece_fused"]:
        if k in m:
            macro("Cal" + k.replace("_", ""), m[k], "{:.4f}")
    s = "\\begin{table}[!htbp]\\centering\\small\\caption{Calibration of tile-level posteriors on calibration data (mean over the 25 fold$\\times$seed calibration sets): Brier score and equal-mass-bin ECE of the raw score versus the Platt-calibrated posterior. The positive base rate is the fraction of positive tile-frames.}\\label{tab:calibration}\n"
    s += "\\begin{tabular}{@{}lcccc@{}}\\toprule Score & Brier raw & Brier calibrated & ECE raw & ECE calibrated\\\\\\midrule\n"
    s += f"EMA evidence $e$ (monitor tier) & {m.brier_raw_e:.4f} & {m.brier_e:.4f} & {m.ece_raw_e:.4f} & {m.ece_e:.4f}\\\\\nverify score $v$ & {m.brier_raw_v:.4f} & {m.brier_v:.4f} & {m.ece_raw_v:.4f} & {m.ece_v:.4f}\\\\\n"
    if "brier_fused" in m:
        s += f"fused posterior $\\tilde p$ (naive-Bayes, single verification) & -- & {m.brier_fused:.4f} & -- & {m.ece_fused:.4f}\\\\\n"
    s += f"\\midrule positive base rate & \\multicolumn{{4}}{{c}}{{{m.prior:.4f}}}\\\\\n\\bottomrule\\end{{tabular}}\\end{{table}}\n"; write("tab_calibration", s)

# ---------------------------------------------------------------------------- main results
p = os.path.join(RES, "summary_by_seed.csv")
if os.path.exists(p):
    S = pd.read_csv(p); s0 = S[S.seed == 0]
    agg = S.groupby(["method", "budget"]).agg(miss_m=("miss", "mean"), miss_s=("miss", "std"), fa_m=("fa_per_h", "mean"), fa_s=("fa_per_h", "std"),
                                             tta_m=("tta_mean_cens", "mean"), tta_s=("tta_mean_cens", "std"), ms_m=("ms_per_h", "mean"), ms_s=("ms_per_h", "std"),
                                             gf_m=("gflops_per_h", "mean"), vf_m=("ver_per_frame", "mean"), md_m=("mon_duty", "mean"), ttam_m=("tta_med", "mean")).reset_index()
    s = "\\begin{table}[!htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\\caption{Pooled site-disjoint test results at the main false-alert budget of " + str(MB) + " per camera-hour. Left: seed-0 fold assignment with station-cluster bootstrap 95\\% CIs. Right: mean $\\pm$ s.d. over five fold-assignment seeds. TTA = time-to-alert (minutes); mean TTA is censored at $H$. Compute is measured inference time per camera-hour of footage.}\\label{tab:main}\n"
    s += "\\begin{tabular}{@{}l ccc c cc cc@{}}\\toprule & \\multicolumn{3}{c}{seed 0 (95\\% cluster-bootstrap CI)} & & \\multicolumn{2}{c}{5 seeds, mean $\\pm$ s.d.} & \\multicolumn{2}{c}{compute (5-seed mean)}\\\\\\cmidrule{2-4}\\cmidrule{6-7}\\cmidrule{8-9}\nMethod & miss @ $H$ & FA / h & med.\\ TTA & & miss & FA / h & ms / h & verif./frame\\\\\\midrule\n"
    for m in ORDER:
        r0 = s0[(s0.method == m) & (s0.budget == MB)]; ra = agg[(agg.method == m) & (agg.budget == MB)]
        if len(r0) == 0 or len(ra) == 0:
            continue
        r0, ra = r0.iloc[0], ra.iloc[0]
        s += f"{LABEL[m]} & {ci(r0.miss, r0.miss_lo, r0.miss_hi, '{:.2f}')} & {ci(r0.fa_per_h, r0.fa_per_h_lo, r0.fa_per_h_hi, '{:.2f}')} & {r0.tta_med:.1f} & & {ra.miss_m:.2f} $\\pm$ {ra.miss_s:.2f} & {ra.fa_m:.2f} $\\pm$ {ra.fa_s:.2f} & {ra.ms_m:,.0f} & {ra.vf_m:.2f}\\\\\n"
        tag = {"SAFE-EDGE": "SE", "FullRes": "FR", "MonPersist": "MP", "Cascade": "CA", "UncTrig": "UT", "Periodic": "PE", "EMA": "EM", "ConfOnly": "CO", "FullRes-k2": "FK"}[m]
        macro(f"Main{tag}miss", r0.miss); macro(f"Main{tag}missCI", f"[{r0.miss_lo:.3f}, {r0.miss_hi:.3f}]"); macro(f"Main{tag}fa", r0.fa_per_h, "{:.2f}")
        macro(f"Main{tag}ms", ra.ms_m, "{:,.0f}"); macro(f"Main{tag}ttamed", r0.tta_med, "{:.1f}"); macro(f"Main{tag}tta", ra.tta_m, "{:.1f}"); macro(f"Main{tag}vf", ra.vf_m, "{:.2f}")
        macro(f"Main{tag}missSeeds", f"{ra.miss_m:.3f} $\\pm$ {ra.miss_s:.3f}"); macro(f"Main{tag}gflops", ra.gf_m, "{:,.0f}"); macro(f"Main{tag}duty", ra.md_m, "{:.2f}")
    s += "\\bottomrule\\end{tabular}\\end{table}\n"; write("tab_main", s)
    macro("MainNseq", int(s0[(s0.method == "SAFE-EDGE") & (s0.budget == MB)].n.iloc[0]), "{:d}")
    # all budgets (appendix)
    s = "\\begin{table}[!htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\\caption{All false-alert budgets: pooled test miss rate / FA per camera-hour / inference ms per camera-hour, mean over five fold-assignment seeds. The last row gives the fraction of the 25 calibration sets (5 folds $\\times$ 5 seeds) in which a certified configuration met the budget.}\\label{tab:allbudgets}\n"
    buds = sorted(S.budget.unique())
    chall = pd.read_csv(os.path.join(RES, "chosen_configs.csv")); chall = chall[chall.method == "SAFE-EDGE"]
    certfrac = chall.groupby("budget").apply(lambda g: (g.status == "certified").mean())
    for b in buds:
        macro(f"CertFracB{str(b).replace('.', 'p')}", certfrac.get(b, 0.0), "{:.2f}")
    s += "\\begin{tabular}{@{}l" + "c" * len(buds) + "@{}}\\toprule Method & " + " & ".join(f"$b_{{FA}}={b}$" for b in buds) + "\\\\\\midrule\n"
    for m in ORDER:
        s += LABEL[m]
        for b in buds:
            r = agg[(agg.method == m) & (agg.budget == b)]
            s += " & " + (f"{r.miss_m.iloc[0]:.2f} / {r.fa_m.iloc[0]:.2f} / {r.ms_m.iloc[0]:,.0f}" if len(r) else "--")
        s += "\\\\\n"
    s += "\\midrule certified fraction & " + " & ".join(f"{certfrac.get(b, 0.0):.2f}" for b in buds) + "\\\\\n"
    s += "\\bottomrule\\end{tabular}\\end{table}\n"; write("tab_all_budgets", s)
    # compute-related macros
    se = agg[(agg.method == "SAFE-EDGE") & (agg.budget == MB)].iloc[0]; fr_ = agg[(agg.method == "FullRes") & (agg.budget == MB)].iloc[0]
    macro("ComputeRatioFR", fr_.ms_m / se.ms_m, "{:.1f}"); macro("GflopsRatioFR", fr_.gf_m / se.gf_m, "{:.1f}")
    # certificate validity: SAFE-EDGE test miss <= alpha per seed
    v = S[(S.method == "SAFE-EDGE") & (S.budget == MB)]
    macro("CertValidSeeds", int((v.miss <= C["alpha_miss"]).sum()), "{:d}"); macro("SEmissMaxSeeds", v.miss.max())
    ch = pd.read_csv(os.path.join(RES, "chosen_configs.csv")); cs = ch[(ch.method == "SAFE-EDGE") & (ch.budget == MB)]
    macro("ChosenCertFrac", (cs.status == "certified").mean(), "{:.2f}"); macro("ChosenUncert", int((cs.status != "certified").sum()), "{:d}"); macro("ChosenN", len(cs), "{:d}")
    macro("ChosenTauMin", cs.tau_e.min(), "{:.2f}"); macro("ChosenTauMax", cs.tau_e.max(), "{:.2f}"); macro("ChosenKtwoFrac", (cs.k == 2).mean(), "{:.2f}"); macro("ChosenRtwoFrac", (cs.r == 2).mean(), "{:.2f}")
    macro("ChosenLamHiFrac", (cs.lam == max(C["lam_grid"])).mean(), "{:.2f}")
    bands = cs.band.apply(lambda b: eval(b) if isinstance(b, str) and b.startswith("(") else (np.nan, np.nan))
    macro("BandLoMean", np.nanmean([b[0] for b in bands]), "{:.2f}"); macro("BandHiMean", np.nanmean([b[1] for b in bands]), "{:.2f}")
    # budgets where SAFE-EDGE has the lowest or joint-lowest seed-averaged miss
    nb = 0
    for b in buds:
        mm = agg[agg.budget == b].set_index("method").miss_m
        if "SAFE-EDGE" in mm and mm["SAFE-EDGE"] <= mm.min() + 0.005:
            nb += 1
    macro("NbudgetsBest", nb, "{:d}")
    s = "\\begin{table}[!htbp]\\centering\\scriptsize\\caption{Configurations selected by \\eqref{eq:select} at the main budget, seed 0 (per fold): escalation threshold, persistence, VoI exchange rate, duty period, resulting verification band on the posterior scale, calibration miss and FA, Hoeffding--Bentkus p-value and selection status.}\\label{tab:chosen}\n"
    s += "\\begin{tabular}{@{}lccccccccl@{}}\\toprule fold & $\\tau_e$ & $k$ & $\\lambda$ & $r$ & band $[p_{lo},p_{hi}]$ & cal miss & cal FA/h & $p_{HB}$ & status\\\\\\midrule\n"
    for _, r in cs[cs.seed == 0].iterrows():
        s += f"{int(r.fold)} & {r.tau_e:.2f} & {int(r.k)} & {r.lam:g} & {int(r.r)} & {r.band} & {r.cal_miss:.3f} & {r.cal_fa_per_h:.2f} & {r.pval:.2g} & {r.status}\\\\\n"
    s += "\\bottomrule\\end{tabular}\\end{table}\n"; write("tab_chosen_configs", s)
    lt = pd.read_csv(os.path.join(RES, "ltt_tables.csv")); macro("CertFrac", lt.certified.mean()); macro("CertCount", int(lt.certified.sum()), "{:d}"); macro("CertTotal", len(lt), "{:d}")
    macro("CertTauMax", lt[lt.certified].tau_e.max() if lt.certified.any() else 0, "{:.2f}")
    macro("CertFAmin", lt[lt.certified].cal_fa_per_h.min() if lt.certified.any() else float("nan"), "{:.1f}")
    fp = os.path.join(RES, "frontier_points.csv")
    if os.path.exists(fp):
        pts = pd.read_csv(fp)
        def envelope(d):
            d = d.sort_values(["fa_per_h", "miss"]); out = []; best = np.inf
            for _, r in d.iterrows():
                if r.miss < best:
                    out.append((r.fa_per_h, r.miss)); best = r.miss
            return out
        se_env = envelope(pts[pts.method == "SAFE-EDGE"])
        def env_at(env, x):
            m = np.inf
            for fa, mi in env:
                if fa <= x:
                    m = min(m, mi)
            return m
        xs = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
        dom = []
        for x in xs:
            se = env_at(se_env, x)
            others = [env_at(envelope(pts[pts.method == m_]), x) for m_ in pts.method.unique() if m_ != "SAFE-EDGE"]
            dom.append(se <= min(others) + 1e-9)
        cross = xs[np.argmax(dom)] if any(dom) else float("nan")
        # smallest x from which SAFE-EDGE dominates at all larger grid points
        cr = float("nan")
        for i in range(len(xs)):
            if all(dom[i:]):
                cr = xs[i]; break
        macro("FrontierCrossFA", cr, "{:.2f}"); macro("FrontierDomCount", int(sum(dom)), "{:d}"); macro("FrontierGridN", len(xs), "{:d}")

# ---------------------------------------------------------------------------- paired tests
p = os.path.join(RES, "paired_tests_seed0.csv")
if os.path.exists(p):
    t = pd.read_csv(p)
    s = "\\begin{table}[!htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\\caption{Paired tests, SAFE-EDGE versus each baseline on the same test sequences (seed 0), at every budget: exact McNemar test on miss indicators (discordant pairs SAFE-EDGE-only-detected / baseline-only-detected), Wilcoxon signed-rank tests on censored time-to-alert, false alerts per sequence and inference ms per sequence; Holm-adjusted within budget.}\\label{tab:tests}\n"
    s += "\\begin{tabular}{@{}llcccccc@{}}\\toprule budget & baseline & discordant & McNemar $p$ & TTA $p$ (Holm) & FA $p$ (Holm) & compute $p$ (Holm) & median $\\Delta$ms\\\\\\midrule\n"
    for _, r in t.iterrows():
        s += f"{r.budget} & {r.baseline} & {r.miss_discordant} & {p_fmt(r.miss_mcnemar_p_holm)} & {p_fmt(r.tta_cens_wilcoxon_p_holm)} & {p_fmt(r.n_false_wilcoxon_p_holm)} & {p_fmt(r.ms_wilcoxon_p_holm)} & {r.ms_median_diff:,.0f}\\\\\n"
    s += "\\bottomrule\\end{tabular}\\end{table}\n"; write("tab_paired_tests", s)
    tm = t[t.budget == MB].set_index("baseline")
    for b, tag in [("FullRes", "FR"), ("MonPersist", "MP"), ("Cascade", "CA"), ("UncTrig", "UT"), ("Periodic", "PE"), ("EMA", "EM"), ("ConfOnly", "CO")]:
        if b in tm.index:
            macro(f"Test{tag}mcnemar", p_fmt(tm.loc[b, "miss_mcnemar_p_holm"])); macro(f"Test{tag}tta", p_fmt(tm.loc[b, "tta_cens_wilcoxon_p_holm"])); macro(f"Test{tag}ms", p_fmt(tm.loc[b, "ms_wilcoxon_p_holm"])); macro(f"Test{tag}fa", p_fmt(tm.loc[b, "n_false_wilcoxon_p_holm"]))
            macro(f"Test{tag}disc", str(tm.loc[b, "miss_discordant"]))
    macro("TestNsigMiss", int((tm.miss_mcnemar_p_holm < 0.05).sum()), "{:d}"); macro("TestNsigMs", int((tm.ms_wilcoxon_p_holm < 0.05).sum()), "{:d}"); macro("TestNsigTTA", int((tm.tta_cens_wilcoxon_p_holm < 0.05).sum()), "{:d}")

# ---------------------------------------------------------------------------- robustness
p = os.path.join(RES, "robustness_summary.csv")
if os.path.exists(p):
    r = pd.read_csv(p); conds = ["clean"] + [f"{c}_s{CFG['corruption_severity']}" for c in CFG["corruptions"]] + CFG.get("extra_conditions", []) + ["dropped30"]
    conds = [c for c in conds if c in set(r.condition)]
    meths = ["SAFE-EDGE", "SAFE-EDGE+gate", "FullRes", "Cascade", "UncTrig", "MonPersist"]
    main_meths = ["SAFE-EDGE", "SAFE-EDGE+gate", "UncTrig", "FullRes"]
    def cname(c):
        return c.replace("_s2", "").replace("_s1", " (severity 1)").replace("lowlight", "low light").replace("dropped30", "30\\% dropped frames").replace("jpeg", "JPEG q=15")
    s = "\\begin{table}[!htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\\caption{Shift suites (simulated corruptions applied from the first frame of every test sequence; logs re-computed for both tiers) and dropped frames, for SAFE-EDGE with and without the gate and the two strongest baselines. Calibration and thresholds fitted on clean calibration sequences only; 95\\% station-cluster bootstrap CIs. Human = human-review requests per camera-hour; gated = fraction of test sequences in which the gate fired. The remaining baselines are in \\texttt{results/experiments/robustness\\_summary.csv}.}\\label{tab:robust}\n"
    s += "\\begin{tabular}{@{}llccccc@{}}\\toprule condition & method & miss [95\\% CI] & FA/h & ms/h & human/h & gated\\\\\\midrule\n"
    for c in conds:
        first = True
        for m in main_meths:
            g = r[(r.condition == c) & (r.method == m)]
            if len(g) == 0:
                continue
            g = g.iloc[0]
            s += (cname(c) if first else "") + f" & {LABEL[m]} & {g.miss:.2f} [{g.miss_lo:.2f},{g.miss_hi:.2f}] & {g.fa_per_h:.2f} & {g.ms_per_h:,.0f} & " + (f"{g.human_per_h:.2f} & {g.gate_rate:.2f}" if m == "SAFE-EDGE+gate" else "-- & --") + "\\\\\n"
            first = False
        s += "\\addlinespace[2pt]\n"
        for m in meths:
            g = r[(r.condition == c) & (r.method == m)]
            if len(g) == 0:
                continue
            g = g.iloc[0]
            tag = {"SAFE-EDGE": "SE", "SAFE-EDGE+gate": "SG", "FullRes": "FR", "Cascade": "CA", "UncTrig": "UT", "MonPersist": "MP"}[m]
            cc = c.replace("_s2", "").replace("30", "")
            macro(f"Rob{cc}{tag}miss", g.miss, "{:.2f}"); macro(f"Rob{cc}{tag}fa", g.fa_per_h, "{:.2f}"); macro(f"Rob{cc}{tag}ms", g.ms_per_h, "{:,.0f}")
            if m == "SAFE-EDGE+gate":
                macro(f"Rob{cc}gaterate", g.gate_rate, "{:.2f}"); macro(f"Rob{cc}human", g.human_per_h, "{:.2f}"); macro(f"Rob{cc}gatedelay", g.gate_delay_med if not np.isnan(g.gate_delay_med) else 0, "{:.1f}")
    s += "\\bottomrule\\end{tabular}\\end{table}\n"; write("tab_robustness", s)
    se = r[r.method == "SAFE-EDGE"].set_index("condition"); sg = r[r.method == "SAFE-EDGE+gate"].set_index("condition")
    shifts = [c for c in conds if c not in ("clean", "dropped30")]
    macro("RobNviol", int((se.loc[shifts].miss > C["alpha_miss"]).sum()), "{:d}"); macro("RobNshifts", len(shifts), "{:d}")
    macro("RobNviolGate", int((sg.loc[shifts].miss > C["alpha_miss"]).sum()), "{:d}")
    macro("RobMeanMissShift", se.loc[shifts].miss.mean(), "{:.2f}"); macro("RobMeanMissShiftGate", sg.loc[shifts].miss.mean(), "{:.2f}")
    macro("RobMeanGateRate", sg.loc[shifts].gate_rate.mean(), "{:.2f}"); macro("RobMeanHuman", sg.loc[shifts].human_per_h.mean(), "{:.2f}")
    macro("RobMeanMsGate", sg.loc[shifts].ms_per_h.mean(), "{:,.0f}"); macro("RobMeanMsNoGate", se.loc[shifts].ms_per_h.mean(), "{:,.0f}")
    g = pd.read_csv(os.path.join(RES, "gate_clean_test.csv")); macro("GateCleanFPR", g.gate_t.notna().mean(), "{:.3f}"); macro("GateCleanN", len(g), "{:d}")
    macro("RobCleanGateRate", sg.loc["clean"].gate_rate, "{:.2f}")
    fr_ = r[r.method == "FullRes"].set_index("condition"); macro("RobMeanMissShiftNoGateFR", fr_.loc[shifts].miss.mean(), "{:.2f}")
    macro("RobMeanGateDelay", sg.loc[shifts].gate_delay_med.mean(), "{:.1f}")
    for m_, tag_ in [("Cascade", "CA"), ("UncTrig", "UT"), ("MonPersist", "MP")]:
        macro(f"RobMeanMissShift{tag_}", r[r.method == m_].set_index("condition").loc[shifts].miss.mean(), "{:.2f}")

# ---------------------------------------------------------------------------- ablation
p = os.path.join(RES, "ablation_summary.csv")
if os.path.exists(p):
    a = pd.read_csv(p)
    s = "\\begin{table}[!htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{2pt}\\caption{Ablations at the main budget (seed-0 folds, pooled test set, station-cluster bootstrap 95\\% CIs); paired McNemar / Wilcoxon $p$-values versus the full controller.}\\label{tab:ablation}\n"
    s += "\\begin{tabular}{@{}lcccccc@{}}\\toprule variant & miss [95\\% CI] & FA/h & TTA & ms/h & ver./fr. & $p$ miss / $p$ ms\\\\\\midrule\n"
    for _, r in a.iterrows():
        pm = p_fmt(r.vs_full_miss_mcnemar_p) if "vs_full_miss_mcnemar_p" in a and not pd.isna(r.get("vs_full_miss_mcnemar_p", np.nan)) else "--"
        pc = p_fmt(r.vs_full_ms_wilcoxon_p) if "vs_full_ms_wilcoxon_p" in a and not pd.isna(r.get("vs_full_ms_wilcoxon_p", np.nan)) else "--"
        vname = r.variant.replace(" (fixed verification band)", "").replace(" (monitor only)", "").replace(" (Bayes threshold)", "").replace(" (raw EMA, tau on raw)", "").replace(" (gamma=0)", " ($\\gamma=0$)").replace("(k=1)", "($k=1$)")
        s += f"{vname} & {ci(r.miss, r.miss_lo, r.miss_hi, '{:.2f}')} & {r.fa_per_h:.2f} & {r.tta_mean_cens:.1f} & {r.ms_per_h:,.0f} & {r.ver_per_frame:.2f} & {pm} / {pc}\\\\\n"
    s += "\\bottomrule\\end{tabular}\\end{table}\n"; write("tab_ablation", s)
    ab = a.set_index("variant")
    for v, tag in [("Full SAFE-EDGE", "Full"), ("w/o VoI (fixed verification band)", "NoVoI"), ("w/o temporal evidence", "NoTemp"), ("w/o verification (monitor only)", "NoVer"),
                   ("w/o duty-cycling", "NoDuty"), ("w/o persistence (k=1)", "NoPers"), ("w/o LTT (Bayes threshold)", "NoLTT"), ("w/o verification memory (gamma=0)", "NoMem"), ("w/o calibration (raw EMA, tau on raw)", "NoCal")]:
        if v in ab.index:
            macro(f"Abl{tag}miss", ab.loc[v, "miss"], "{:.2f}"); macro(f"Abl{tag}fa", ab.loc[v, "fa_per_h"], "{:.2f}"); macro(f"Abl{tag}ms", ab.loc[v, "ms_per_h"], "{:,.0f}"); macro(f"Abl{tag}vf", ab.loc[v, "ver_per_frame"], "{:.2f}")

# ---------------------------------------------------------------------------- sensitivity
p = os.path.join(RES, "sensitivity.csv")
if os.path.exists(p):
    sn = pd.read_csv(p)
    s = "\\begin{table}[!htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\\caption{Sensitivity of SAFE-EDGE (seed-0 folds, main budget) to the risk target, the false-alert cost, the EMA decay, the horizon and the verification memory. cert.\\ folds = folds in which a certified configuration met the budget; miss (cert.) = pooled test miss rate over the sequences of those folds (the certificate's validity check).}\\label{tab:sens}\n"
    s += "\\begin{tabular}{@{}llcccccc@{}}\\toprule parameter & value & miss [95\\% CI] & FA/h & ms/h & verif./frame & cert.\\ folds & miss (cert.)\\\\\\midrule\n"
    for _, r in sn.iterrows():
        mc = f"{r.miss_cert:.2f}" if ("miss_cert" in sn and not pd.isna(r.miss_cert)) else "--"
        ncf = int(r.n_cert_folds) if "n_cert_folds" in sn else 0
        pname = {"alpha": r"$\alpha$ (budget 0.5/h)", "alpha_b2": r"$\alpha$ (budget 2/h)", "c_false": r"$c_{\mathrm{false}}$", "beta": r"$\beta$", "horizon": "$H$ (min)", "gamma": r"$\gamma$"}.get(r.parameter, r.parameter)
        s += f"{pname} & {r.value:g} & {ci(r.miss, r.miss_lo, r.miss_hi, '{:.2f}')} & {r.fa_per_h:.2f} & {r.ms_per_h:,.0f} & {r.ver_per_frame:.2f} & {ncf}/5 & {mc}\\\\\n"
    s += "\\bottomrule\\end{tabular}\\end{table}\n"; write("tab_sensitivity", s)
    for _, r in sn.iterrows():
        macro(f"Sens{r.parameter}{str(r.value).replace('.', 'p')}miss", r.miss, "{:.2f}")
    for _, r in sn.iterrows():
        macro(f"Sens{r.parameter}{str(r.value).replace('.', 'p')}vf", r.ver_per_frame, "{:.2f}")
        macro(f"Sens{r.parameter}{str(r.value).replace('.', 'p')}fa", r.fa_per_h, "{:.2f}")
    al = sn[sn.parameter == "alpha"]; macro("SensAlphaViol", int((al.miss > al.value).sum()), "{:d}"); macro("SensAlphaN", len(al), "{:d}")
    if "n_cert_folds" in sn:
        ac = al[al.n_cert_folds > 0]
        macro("CertAlphaMin", ac.value.min() if len(ac) else float("nan"), "{:.2f}")
        macro("SensAlphaCertN", len(ac), "{:d}"); macro("SensAlphaValid", int((ac.miss_cert <= ac.value).sum()), "{:d}")
        macro("SensAlphaCertSeqs", int(ac.n_cert_seqs.sum()), "{:d}")
        ab = sn[(sn.parameter == "alpha_b2") & (sn.n_cert_folds > 0)]
        macro("SensAlphaBtwoCertN", len(ab), "{:d}"); macro("SensAlphaBtwoValid", int((ab.miss_cert <= ab.value + 1e-9).sum()), "{:d}")
        macro("CertAlphaMinBtwo", ab.value.min() if len(ab) else float("nan"), "{:.2f}")
        allc = sn[sn.n_cert_folds > 0]; macro("SensCertSettings", len(allc), "{:d}"); macro("SensCertValid", int((allc.miss_cert <= allc.value + 1e-9).sum()), "{:d}")
        macro("SensCertFoldSettings", int(allc.n_cert_folds.sum()), "{:d}")

# ---------------------------------------------------------------------------- write macros
os.makedirs(os.path.join(ROOT, "paper", "sections"), exist_ok=True)
with open(os.path.join(ROOT, "paper", "sections", "numbers.tex"), "w") as f:
    f.write("% auto-generated by code/make_tables.py -- do not edit\n")
    for k, v in NUM.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("macros:", len(NUM))
