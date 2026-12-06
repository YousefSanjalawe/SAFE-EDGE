#!/usr/bin/env python3
"""
measure_jetson_energy.py -- Energy/latency measurement protocol for NVIDIA Jetson devices (Orin Nano / Orin NX).

NOT executed for the manuscript (no Jetson was available in the execution environment); it is the exact pipeline
that turns the manuscript's measured per-call latencies and FLOP accounting into joules on target hardware.

Protocol (see Appendix of the manuscript):
  1. Fix the power mode:      sudo nvpmodel -m <MODE>; sudo jetson_clocks   (record `nvpmodel -q`)
  2. Start the power logger:  sudo tegrastats --interval 100 --logfile tegrastats.log &
  3. Run this script, which executes the SAME two inference tiers as code/run_inference.py (monitor: letterboxed
     full frame @640; verify: native 512x512 tile @512), N repetitions each, with 60 s idle baseline before/after.
  4. Energy per call = (mean VDD_IN power during the tier window - idle baseline power) * window / N.
Usage: python measure_jetson_energy.py --weights best.pt --image frame.jpg --reps 300 --engine engine.engine
"""
import argparse, time, json, numpy as np, cv2, sys

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--image", required=True)
ap.add_argument("--reps", type=int, default=300)
ap.add_argument("--tile", type=int, default=512)
ap.add_argument("--idle_s", type=int, default=60)
ap.add_argument("--device", default="0")
args = ap.parse_args()

from ultralytics import YOLO
model = YOLO(args.weights)
img = cv2.imread(args.image); H, W = img.shape[:2]
tile = img[H // 2 - args.tile // 2: H // 2 + args.tile // 2, W // 2 - args.tile // 2: W // 2 + args.tile // 2]

def window(fn, reps, label):
    for _ in range(10):
        fn()
    t0 = time.time(); lat = []
    for _ in range(reps):
        s = time.perf_counter(); fn(); lat.append((time.perf_counter() - s) * 1000)
    t1 = time.time()
    print(json.dumps(dict(tier=label, t_start=t0, t_end=t1, n=reps, p50_ms=float(np.median(lat)), p95_ms=float(np.percentile(lat, 95)))), flush=True)

print(json.dumps(dict(event="idle_start", t=time.time()))); time.sleep(args.idle_s); print(json.dumps(dict(event="idle_end", t=time.time())))
window(lambda: model.predict(img, imgsz=640, conf=0.001, verbose=False, device=args.device), args.reps, "monitor")
time.sleep(10)
window(lambda: model.predict(tile, imgsz=args.tile, conf=0.001, verbose=False, device=args.device), args.reps, "verify")
print(json.dumps(dict(event="idle_start", t=time.time()))); time.sleep(args.idle_s); print(json.dumps(dict(event="idle_end", t=time.time())))
