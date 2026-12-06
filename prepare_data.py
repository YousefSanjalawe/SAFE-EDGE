#!/usr/bin/env python3
"""
prepare_data.py -- Build the SAFE-EDGE experimental corpus from the Open Climate Tech
"2019a" HPWREN smoke dataset (CC BY-NC-SA 4.0; images from the HPWREN camera network,
boxes by Open Climate Tech; see data/raw/oct2019a/README_firecam_datasets.md).

Outputs (all under data/processed):
  frames.csv       one row per frame: camera, station, date, timestamp, image path, GT boxes (JSON list)
  sequences.csv    one row per camera-day sequence (event unit)
  stations.json    station -> role (detector-train / held-out)
  yolo/            YOLO-format training set built ONLY from detector-train stations
  tiles.csv        one row per (frame, tile) with native-resolution tile geometry and label
"""
import os, json, random
import numpy as np, pandas as pd, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "oct2019a")
OUT = os.path.join(ROOT, "data", "processed")
CFG = json.load(open(os.path.join(ROOT, "configs", "experiment.json")))

TILE = CFG["tile_px"]
TRAIN_STATIONS = CFG["detector_train_stations"]

def station_of(camera):
    return camera.split("-")[0]          # "smer-tcs9-mobo-c" -> "smer"

def parse_name(fn):
    base = os.path.splitext(os.path.basename(fn))[0]
    cam, ts = base.split("__")
    return cam, pd.Timestamp(ts.replace(";", ":"))

def main():
    os.makedirs(OUT, exist_ok=True)
    bb = pd.read_csv(os.path.join(RAW, "2019a-bounding-boxes.csv"), skiprows=2)
    bb = bb.rename(columns={"MinX": "x1", "MinY": "y1", "MaxX": "x2", "MaxY": "y2", "Filename": "file"})
    rows = []
    for fn, g in bb.groupby("file"):
        p = os.path.join(RAW, "images", fn)
        if not os.path.exists(p):
            print("missing image", fn); continue
        cam, ts = parse_name(fn)
        H, W = cv2.imread(p).shape[:2]
        boxes = [[int(a), int(b), int(c), int(d)] for a, b, c, d in g[["x1", "y1", "x2", "y2"]].values]
        rows.append(dict(file=fn, path=os.path.relpath(p, ROOT), camera=cam, station=station_of(cam),
                         date=str(ts.date()), ts=ts.isoformat(), W=W, H=H, n_boxes=len(boxes), boxes=json.dumps(boxes)))
    df = pd.DataFrame(rows).sort_values(["camera", "ts"]).reset_index(drop=True)
    df["seq_id"] = df.camera + "__" + df.date
    df["t_min"] = df.groupby("seq_id")["ts"].transform(lambda s: (pd.to_datetime(s) - pd.to_datetime(s).min()).dt.total_seconds() / 60.0)
    df["frame_idx"] = df.groupby("seq_id").cumcount()
    df["role"] = np.where(df.station.isin(TRAIN_STATIONS), "detector-train", "held-out")
    df.to_csv(os.path.join(OUT, "frames.csv"), index=False)

    seqs = df.groupby("seq_id").agg(camera=("camera", "first"), station=("station", "first"), date=("date", "first"),
                                    n_frames=("file", "size"), duration_min=("t_min", "max"), role=("role", "first"),
                                    W=("W", "first"), H=("H", "first")).reset_index()
    seqs.to_csv(os.path.join(OUT, "sequences.csv"), index=False)
    stations = {s: ("detector-train" if s in TRAIN_STATIONS else "held-out") for s in sorted(df.station.unique())}
    json.dump(stations, open(os.path.join(OUT, "stations.json"), "w"), indent=2)
    print("frames per role\n", df.role.value_counts()); print("sequences per role\n", seqs.groupby("role").size())
    print("frames with >1 box:", (df.n_boxes > 1).sum())

    # ---------------- tiles for all frames ----------------
    trows = []
    for _, r in df.iterrows():
        nx, ny = r.W // TILE, r.H // TILE
        boxes = json.loads(r.boxes)
        for j in range(ny):
            for i in range(nx):
                tx1, ty1 = i * TILE, j * TILE; tx2, ty2 = tx1 + TILE, ty1 + TILE
                center_in = False; frac = 0.0
                for (x1, y1, x2, y2) in boxes:
                    bx, by = 0.5 * (x1 + x2), 0.5 * (y1 + y2); barea = max(1, (x2 - x1) * (y2 - y1))
                    ix = max(0, min(x2, tx2) - max(x1, tx1)); iy = max(0, min(y2, ty2) - max(y1, ty1))
                    frac = max(frac, ix * iy / barea)
                    center_in |= (tx1 <= bx < tx2) and (ty1 <= by < ty2)
                label = "positive" if center_in else ("ambiguous" if frac > 0 else "negative")
                trows.append(dict(file=r.file, seq_id=r.seq_id, frame_idx=r.frame_idx, t_min=r.t_min, tile_id=f"{i}_{j}",
                                  tx1=tx1, ty1=ty1, tx2=tx2, ty2=ty2, box_frac=round(frac, 4), label=label))
    tiles = pd.DataFrame(trows)
    tiles.to_csv(os.path.join(OUT, "tiles.csv"), index=False)
    print("tile labels\n", tiles.label.value_counts())

    # ---------------- YOLO training set (detector-train stations only) ----------------
    random.seed(CFG["seed"]); np.random.seed(CFG["seed"])
    ydir = os.path.join(OUT, "yolo")
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        os.makedirs(os.path.join(ydir, sub), exist_ok=True)
    tr = df[df.role == "detector-train"].copy()
    val_seqs = set(random.sample(sorted(tr.seq_id.unique()), max(2, int(0.15 * tr.seq_id.nunique()))))
    CROP = CFG["train_crop_px"]
    n_img = 0
    def write(img, boxes, split, name):
        nonlocal n_img
        h, w = img.shape[:2]
        cv2.imwrite(os.path.join(ydir, "images", split, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(os.path.join(ydir, "labels", split, name + ".txt"), "w") as f:
            for (x1, y1, x2, y2) in boxes:
                f.write(f"0 {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n")
        n_img += 1
    def clip_boxes(boxes, cx1, cy1, size):
        out = []
        for (x1, y1, x2, y2) in boxes:
            bx1, by1 = max(0, x1 - cx1), max(0, y1 - cy1); bx2, by2 = min(size, x2 - cx1), min(size, y2 - cy1)
            if bx2 - bx1 >= 4 and by2 - by1 >= 4:
                out.append((bx1, by1, bx2, by2))
        return out
    for _, r in tr.iterrows():
        split = "val" if r.seq_id in val_seqs else "train"
        im = cv2.imread(os.path.join(ROOT, r.path)); H, W = im.shape[:2]
        boxes = json.loads(r.boxes)
        base = os.path.splitext(r.file)[0].replace(";", "-")
        # (a) full frame (letterboxed by YOLO at train time): tiny-plume, monitor-tier regime
        write(im, boxes, split, base + "_full")
        # (b) native-resolution crop around a box with jitter: verify-tier regime
        for k in range(CFG["pos_crops_per_frame"]):
            x1, y1, x2, y2 = boxes[np.random.randint(len(boxes))]
            cx = np.clip(0.5 * (x1 + x2) + np.random.uniform(-0.35, 0.35) * CROP, CROP / 2, W - CROP / 2)
            cy = np.clip(0.5 * (y1 + y2) + np.random.uniform(-0.35, 0.35) * CROP, CROP / 2, H - CROP / 2)
            cx1, cy1 = int(cx - CROP / 2), int(cy - CROP / 2)
            cb = clip_boxes(boxes, cx1, cy1, CROP)
            if cb:
                write(im[cy1:cy1 + CROP, cx1:cx1 + CROP], cb, split, f"{base}_pos{k}")
        # (c) native-resolution hard negatives (no overlap with any box): clouds, haze, glare, terrain
        for k in range(CFG["neg_crops_per_frame"]):
            for _try in range(30):
                cx1 = np.random.randint(0, W - CROP + 1); cy1 = np.random.randint(0, H - CROP + 1)
                ov = any(max(0, min(x2, cx1 + CROP) - max(x1, cx1)) * max(0, min(y2, cy1 + CROP) - max(y1, cy1)) > 0
                         for (x1, y1, x2, y2) in boxes)
                if not ov:
                    write(im[cy1:cy1 + CROP, cx1:cx1 + CROP], [], split, f"{base}_neg{k}"); break
    with open(os.path.join(ydir, "smoke.yaml"), "w") as f:
        f.write(f"path: {ydir}\ntrain: images/train\nval: images/val\nnames:\n  0: smoke\n")
    print("yolo images written:", n_img, "val seqs:", sorted(val_seqs))

if __name__ == "__main__":
    main()
