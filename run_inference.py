#!/usr/bin/env python3
"""
run_inference.py -- Precompute the logged outputs of BOTH inference tiers for every held-out frame
(and every native-resolution tile), under the clean condition and under each simulated shift.

Because the camera stream is exogenous (the controller's actions do not change future frames),
logging the outcome of every possible action at every step allows exact offline evaluation of any
decision policy on identical detector outputs ("logged-bandit" evaluation with full action coverage).

Outputs: results/logs/<condition>/monitor.csv, verify.csv, quality.csv, latency.json
"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd, cv2, torch
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from corruptions import apply as corrupt
CFG = json.load(open(os.path.join(ROOT, "configs", "experiment.json")))

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=os.path.join(ROOT, "results", "detector", "yolov8n_smoke_stage2", "weights", "best.pt"))
ap.add_argument("--condition", default="clean")              # clean | fog | lowlight | blur | jpeg | occlusion | shake
ap.add_argument("--severity", type=int, default=CFG["corruption_severity"])
ap.add_argument("--role", default="held-out")
ap.add_argument("--tag", default="")                         # optional suffix for the detector variant (e.g. yolov8s)
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

torch.set_num_threads(2)
M_IMGSZ = CFG["tiers"]["monitor"]["imgsz"]; V_IMGSZ = CFG["tiers"]["verify"]["imgsz"]; TILE = CFG["tile_px"]
frames = pd.read_csv(os.path.join(ROOT, "data", "processed", "frames.csv"))
tiles = pd.read_csv(os.path.join(ROOT, "data", "processed", "tiles.csv"))
frames = frames[frames.role == args.role].reset_index(drop=True)
if args.limit:
    frames = frames.head(args.limit)
out_dir = os.path.join(ROOT, "results", "logs" + (("_" + args.tag) if args.tag else ""), args.condition if args.condition == "clean" else f"{args.condition}_s{args.severity}")
os.makedirs(out_dir, exist_ok=True)
model = YOLO(args.weights)
# warm-up
_ = model.predict(np.zeros((M_IMGSZ, M_IMGSZ, 3), np.uint8), imgsz=M_IMGSZ, conf=0.001, verbose=False, device="cpu")

def quality_features(img, prev):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, (256, 192))
    lum = float(small.mean()); contrast = float(small.std())
    sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
    hsv = cv2.cvtColor(cv2.resize(img, (256, 192)), cv2.COLOR_BGR2HSV)
    sat = float(hsv[..., 1].mean())
    dark = float(cv2.erode(cv2.resize(img, (256, 192)).min(axis=2), np.ones((7, 7), np.uint8)).mean())  # dark-channel haze proxy
    fd = float(np.abs(small.astype(np.float32) - prev).mean()) if prev is not None else np.nan
    return dict(lum=lum, contrast=contrast, sharp=sharp, sat=sat, dark=dark, framediff=fd), small.astype(np.float32)

mon_rows, ver_rows, q_rows, lat_m, lat_v = [], [], [], [], []
prev_small = None; prev_seq = None
rng = np.random.default_rng(CFG["seed"])
t_start = time.time()
for i, r in frames.iterrows():
    img = cv2.imread(os.path.join(ROOT, r.path))
    seq_seed = abs(hash(r.seq_id)) % (2**31)
    if args.condition != "clean":
        img = corrupt(args.condition, img, args.severity, rng=rng, seed=seq_seed)
    if r.seq_id != prev_seq:
        prev_small = None; prev_seq = r.seq_id
    q, prev_small = quality_features(img, prev_small)
    # ----- monitor tier: letterboxed full frame -----
    t0 = time.perf_counter()
    res = model.predict(img, imgsz=M_IMGSZ, conf=0.001, iou=0.5, verbose=False, device="cpu", max_det=50)[0]
    lm = (time.perf_counter() - t0) * 1000; lat_m.append(lm)
    boxes = res.boxes.xyxy.cpu().numpy(); scores = res.boxes.conf.cpu().numpy()
    ft = tiles[tiles.file == r.file]
    tile_max = {t: 0.0 for t in ft.tile_id}
    for (x1, y1, x2, y2), s in zip(boxes, scores):
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        tid = f"{int(cx // TILE)}_{int(cy // TILE)}"
        if tid in tile_max:
            tile_max[tid] = max(tile_max[tid], float(s))
    mon_rows.append(dict(file=r.file, seq_id=r.seq_id, frame_idx=r.frame_idx, t_min=r.t_min,
                         max_score=float(scores.max()) if len(scores) else 0.0, n_det=int(len(scores)),
                         lat_ms=lm, tile_scores=json.dumps({k: round(v, 5) for k, v in tile_max.items()})))
    q.update(dict(file=r.file, seq_id=r.seq_id, frame_idx=r.frame_idx, mon_mean=float(np.mean(list(tile_max.values()))),
                  mon_frac05=float(np.mean([v > 0.05 for v in tile_max.values()]))))
    q_rows.append(q)
    # ----- verify tier: every native-resolution tile -----
    for _, t in ft.iterrows():
        crop = img[t.ty1:t.ty2, t.tx1:t.tx2]
        t0 = time.perf_counter()
        rv = model.predict(crop, imgsz=V_IMGSZ, conf=0.001, iou=0.5, verbose=False, device="cpu", max_det=20)[0]
        lv = (time.perf_counter() - t0) * 1000; lat_v.append(lv)
        sc = rv.boxes.conf.cpu().numpy()
        ver_rows.append(dict(file=r.file, seq_id=r.seq_id, frame_idx=r.frame_idx, t_min=r.t_min, tile_id=t.tile_id,
                             label=t.label, score=float(sc.max()) if len(sc) else 0.0, n_det=int(len(sc)), lat_ms=lv))
    if i % 50 == 0:
        print(f"[{args.condition}] {i+1}/{len(frames)} frames, {time.time()-t_start:.0f}s, mon {np.mean(lat_m):.0f} ms, ver {np.mean(lat_v):.0f} ms", flush=True)

pd.DataFrame(mon_rows).to_csv(os.path.join(out_dir, "monitor.csv"), index=False)
pd.DataFrame(ver_rows).to_csv(os.path.join(out_dir, "verify.csv"), index=False)
pd.DataFrame(q_rows).to_csv(os.path.join(out_dir, "quality.csv"), index=False)
json.dump(dict(monitor_ms=dict(mean=float(np.mean(lat_m)), p50=float(np.median(lat_m)), p95=float(np.percentile(lat_m, 95)), n=len(lat_m)),
               verify_ms=dict(mean=float(np.mean(lat_v)), p50=float(np.median(lat_v)), p95=float(np.percentile(lat_v, 95)), n=len(lat_v)),
               monitor_imgsz=M_IMGSZ, verify_imgsz=V_IMGSZ, tile_px=TILE, weights=args.weights, condition=args.condition,
               severity=args.severity, torch_threads=torch.get_num_threads(), wall_s=time.time() - t_start),
          open(os.path.join(out_dir, "latency.json"), "w"), indent=2)
print("done", out_dir)
