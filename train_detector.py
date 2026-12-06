#!/usr/bin/env python3
"""
train_detector.py -- Fine-tune a YOLOv8 smoke detector on the detector-train stations only.
Usage: python code/train_detector.py [--model yolov8n] [--epochs N] [--resume]
The resulting weights (results/detector/<name>/weights/best.pt) are shared by BOTH inference
tiers of SAFE-EDGE: the monitor tier runs the model on the letterboxed full frame; the verify tier
runs the same model on native-resolution tiles.
"""
import os, json, argparse, time
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "configs", "experiment.json")))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolov8n")
ap.add_argument("--epochs", type=int, default=CFG["detector"]["epochs"])
ap.add_argument("--imgsz", type=int, default=CFG["detector"]["imgsz"])
ap.add_argument("--batch", type=int, default=CFG["detector"]["batch"])
ap.add_argument("--resume", action="store_true")
ap.add_argument("--init", default="", help="initial weights for a continued fine-tuning stage")
ap.add_argument("--lr0", type=float, default=CFG["detector"]["lr0"])
ap.add_argument("--name", default="")
ap.add_argument("--warmup", type=float, default=3.0)
args = ap.parse_args()

name = args.name or f"{args.model}_smoke"
out = os.path.join(ROOT, "results", "detector")
if args.resume:
    model = YOLO(os.path.join(out, name, "weights", "last.pt"))
    model.train(resume=True)
else:
    weights = args.init or os.path.join(ROOT, "data", "raw", f"{args.model}.pt")
    model = YOLO(weights)
    t0 = time.time()
    model.train(data=os.path.join(ROOT, "data", "processed", "yolo", "smoke.yaml"),
                epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=CFG["detector"]["device"],
                workers=2, project=out, name=name, exist_ok=True, seed=CFG["seed"], deterministic=True,
                lr0=args.lr0, freeze=CFG["detector"]["freeze"] or None,
                patience=100, plots=True, verbose=True, pretrained=True, amp=False, warmup_epochs=args.warmup,
                mosaic=1.0, close_mosaic=5, scale=0.5, fliplr=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4)
    json.dump({"train_wall_s": time.time() - t0, "args": vars(args)}, open(os.path.join(out, name, "train_meta.json"), "w"), indent=2)
