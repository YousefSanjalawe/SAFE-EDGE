"""
corruptions.py -- SIMULATED operating-condition shifts applied to native-resolution frames.
These are synthetic perturbations of real HPWREN frames and are reported as such in the paper
(Section "Shift suites"); they are never used as a substitute for real negative-day footage.
Severity s in {1,2,3}.
"""
import numpy as np, cv2

def fog(img, s=2, rng=None):
    a = {1: 0.35, 2: 0.55, 3: 0.75}[s]
    white = np.full_like(img, 235)
    out = cv2.addWeighted(img, 1 - a, white, a, 0)
    # reduce local contrast as haze does
    blur = cv2.GaussianBlur(out, (0, 0), 3 * s)
    return cv2.addWeighted(out, 0.7, blur, 0.3, 0)

def lowlight(img, s=2, rng=None):
    gain = {1: 0.5, 2: 0.3, 3: 0.18}[s]
    rng = rng or np.random.default_rng(0)
    x = img.astype(np.float32) / 255.0
    x = np.power(x, 1.6) * gain
    noise = rng.normal(0, 0.03 * s, x.shape).astype(np.float32)
    return np.clip((x + noise) * 255, 0, 255).astype(np.uint8)

def blur(img, s=2, rng=None):
    k = {1: 3, 2: 6, 3: 10}[s]
    return cv2.GaussianBlur(img, (0, 0), k)

def jpeg(img, s=2, rng=None):
    q = {1: 30, 2: 15, 3: 7}[s]
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

def occlusion(img, s=2, rng=None, seed=0):
    """Static partial occlusion (lens dirt / vegetation / tampering): fixed per sequence via seed."""
    frac = {1: 0.10, 2: 0.20, 3: 0.35}[s]
    r = np.random.default_rng(seed)
    H, W = img.shape[:2]
    out = img.copy()
    area = frac * H * W
    w = int(np.sqrt(area * r.uniform(0.8, 1.6))); h = int(area / max(w, 1))
    w, h = min(w, W - 1), min(h, H - 1)
    x = r.integers(0, W - w); y = r.integers(0, H - h)
    out[y:y + h, x:x + w] = (60, 60, 60)
    return out

def shake(img, s=2, rng=None, seed=0):
    """Per-frame random translation (camera vibration / displacement)."""
    frac = {1: 0.01, 2: 0.025, 3: 0.05}[s]
    r = rng or np.random.default_rng(seed)
    H, W = img.shape[:2]
    dx, dy = r.uniform(-frac, frac) * W, r.uniform(-frac, frac) * H
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)

CORRUPTIONS = {"fog": fog, "lowlight": lowlight, "blur": blur, "jpeg": jpeg, "occlusion": occlusion, "shake": shake}

def apply(name, img, s=2, rng=None, seed=0):
    f = CORRUPTIONS[name]
    if name in ("occlusion", "shake"):
        return f(img, s, rng=rng, seed=seed)
    return f(img, s, rng=rng)
