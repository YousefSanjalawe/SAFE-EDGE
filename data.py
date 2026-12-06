"""Loading of logged tier outputs into per-sequence arrays."""
import os, json
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAB = {"negative": 0, "positive": 1, "ambiguous": -1}


class Sequence:
    """All logged quantities of one camera-day sequence.
    T frames x K tiles: m (monitor-tier tile scores), v (verify-tier tile scores), y (tile labels), t_min (T,),
    q (T x F quality features), frame_max (T,), lat_m (T,), lat_v (T x K)."""
    __slots__ = ("seq_id", "station", "camera", "tiles", "t_min", "m", "v", "y", "q", "frame_max", "lat_m", "lat_v", "n_frames", "W", "H")

    def __init__(self, seq_id, station, camera, tiles, t_min, m, v, y, q, frame_max, lat_m, lat_v, W, H):
        self.seq_id, self.station, self.camera, self.tiles = seq_id, station, camera, tiles
        self.t_min, self.m, self.v, self.y, self.q = t_min, m, v, y, q
        self.frame_max, self.lat_m, self.lat_v, self.W, self.H = frame_max, lat_m, lat_v, W, H
        self.n_frames = len(t_min)

    def subsample(self, keep_mask):
        """Return a copy with frames dropped (dropped-frame stress test)."""
        k = np.asarray(keep_mask, bool)
        return Sequence(self.seq_id, self.station, self.camera, self.tiles, self.t_min[k], self.m[k], self.v[k], self.y[k],
                        self.q[k], self.frame_max[k], self.lat_m[k], self.lat_v[k], self.W, self.H)


QFEATS = ["lum", "contrast", "sharp", "sat", "dark", "mon_mean", "mon_frac05"]


def load_condition(condition="clean", tag=""):
    d = os.path.join(ROOT, "results", "logs" + (("_" + tag) if tag else ""), condition)
    mon = pd.read_csv(os.path.join(d, "monitor.csv"))
    ver = pd.read_csv(os.path.join(d, "verify.csv"))
    qua = pd.read_csv(os.path.join(d, "quality.csv"))
    frames = pd.read_csv(os.path.join(ROOT, "data", "processed", "frames.csv"))
    meta = frames.set_index("file")[["station", "camera", "W", "H"]]
    seqs = {}
    for sid, g in mon.groupby("seq_id", sort=True):
        g = g.sort_values("frame_idx")
        files = g.file.tolist()
        gv = ver[ver.seq_id == sid]
        tiles = sorted(gv.tile_id.unique(), key=lambda s: (int(s.split("_")[1]), int(s.split("_")[0])))
        K, T = len(tiles), len(files)
        tix = {t: i for i, t in enumerate(tiles)}
        m = np.zeros((T, K), np.float32); v = np.zeros((T, K), np.float32); y = np.zeros((T, K), np.int8); lv = np.zeros((T, K), np.float32)
        for i, (_, r) in enumerate(g.iterrows()):
            ts = json.loads(r.tile_scores)
            for t, s in ts.items():
                if t in tix:
                    m[i, tix[t]] = s
        fidx = {f: i for i, f in enumerate(files)}
        for _, r in gv.iterrows():
            i = fidx[r.file]; j = tix[r.tile_id]
            v[i, j] = r.score; y[i, j] = LAB[r.label]; lv[i, j] = r.lat_ms
        gq = qua[qua.seq_id == sid].set_index("file").loc[files]
        q = gq[QFEATS].to_numpy(np.float32)
        st, cam, W, H = meta.loc[files[0], "station"], meta.loc[files[0], "camera"], int(meta.loc[files[0], "W"]), int(meta.loc[files[0], "H"])
        seqs[sid] = Sequence(sid, st, cam, tiles, g.t_min.to_numpy(np.float32), m, v, y, q, g.max_score.to_numpy(np.float32),
                             g.lat_ms.to_numpy(np.float32), lv, W, H)
    return seqs


def load_latency(condition="clean", tag=""):
    d = os.path.join(ROOT, "results", "logs" + (("_" + tag) if tag else ""), condition)
    return json.load(open(os.path.join(d, "latency.json")))
