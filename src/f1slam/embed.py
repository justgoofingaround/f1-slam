"""DINOv2 descriptors for the scenery band of each stored frame.

Reads data/frames/<split>/<clip>.npz (from scripts/extract_frames.py), writes data/emb/<split>/<clip>.npz
with emb (n, D) float16 L2-normalised and t_s (n,) seconds. Skips clips already embedded.
    python -m f1slam.embed --split validation --every 1 --w 280 --h 56 --band-hi 0.40
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import ROOT
MODEL = "vit_small_patch14_dinov2.lvd142m"
BAND = (0.07, 0.50)        # rows kept, as fractions of frame height (sky/scenery above the car)
SIZE = (476, 112)          # (w, h), multiples of 14
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(dev):
    import timm
    m = timm.create_model(MODEL, pretrained=True, num_classes=0, dynamic_img_size=True)
    return m.eval().to(dev)


def decode(npz, every):
    jpg, offs, fidx = npz["jpg"], npz["offsets"], npz["frame_idx"]
    sel = np.arange(0, len(fidx), every)
    ims = []
    for i in sel:
        f = cv2.imdecode(jpg[offs[i]:offs[i + 1]], cv2.IMREAD_COLOR)
        h = f.shape[0]
        f = f[int(BAND[0] * h):int(BAND[1] * h)]
        f = cv2.resize(f, SIZE, interpolation=cv2.INTER_AREA)[:, :, ::-1]
        ims.append(f)
    x = (np.stack(ims).astype(np.float32) / 255 - MEAN) / STD
    return x.transpose(0, 3, 1, 2), fidx[sel] / 50.0


@torch.no_grad()
def embed_batch(model, x, dev):
    y = model(torch.from_numpy(np.ascontiguousarray(x)).to(dev))
    return torch.nn.functional.normalize(y.float(), dim=1).cpu().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--every", type=int, default=5, help="take every k-th stored frame (stored at 10 fps)")
    ap.add_argument("--frames", default=str(ROOT / "data" / "frames"))
    ap.add_argument("--out", default=str(ROOT / "data" / "emb"))
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--w", type=int, default=476)
    ap.add_argument("--h", type=int, default=112)
    ap.add_argument("--band-hi", type=float, default=0.50, help="bottom of the crop band (fraction of height); 0.40 drops the car")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--only", default="", help="text file of clip ids to embed")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    global SIZE
    SIZE = (a.w, a.h)
    global BAND
    BAND = (BAND[0], a.band_hi)
    tag = ("" if SIZE == (476, 112) else f"_{a.w}x{a.h}") + ("" if a.band_hi == 0.50 else f"_b{round(a.band_hi * 100)}")
    src, dst = Path(a.frames) / a.split, Path(a.out) / f"{a.split}_e{a.every}{tag}"
    dst.mkdir(parents=True, exist_ok=True)
    # shard by name hash (stable across processes started at different times), then skip finished clips
    todo = [p for p in sorted(src.glob("*.npz")) if not p.name.endswith(".part.npz")
            and int(p.stem[:8], 16) % a.nshard == a.shard and not (dst / p.name).exists()]
    if a.only:
        keep = set(open(a.only).read().split()); todo = [p for p in todo if p.stem in keep]
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = device()
    model = load_model(dev)
    buf, meta = [], []

    def flush():
        if not buf:
            return
        e = embed_batch(model, np.concatenate(buf), dev)
        k = 0
        for name, t, dur in meta:
            np.savez(dst / name, emb=e[k:k + len(t)], t_s=t, duration=dur)
            k += len(t)
        buf.clear()
        meta.clear()

    for i, p in enumerate(todo):
        try:
            z = np.load(p)
            x, t = decode(z, a.every)
        except Exception as ex:  # partially written file etc.
            print("skip", p.name, ex)
            continue
        buf.append(x)
        meta.append((p.name, t, (int(z["n_frames"]) - 1) / 50.0))
        if sum(len(b) for b in buf) >= a.batch:
            flush()
        if i % 500 == 0:
            print(f"{a.split}: {i}/{len(todo)}", flush=True)
    flush()
    print("done", len(todo))


if __name__ == "__main__":
    main()
