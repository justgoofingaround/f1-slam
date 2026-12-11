"""Optical flow between consecutive 50 fps frames, read from the local dataset tars (F1SLAM_TARS).

For every 0.1 s window (frames i..i+4, i = 0, 5, 10, ...) the flow of pairs (i, i+1) and (i+2, i+3) is computed on
480x270 gray frames with DIS optical flow, averaged, and stored at 45x80.
Output data/flow50/<split>/<clip>.npz: flow (n, 45, 80, 2) float16 [px per 20 ms at 480x270], t (n,) centre time (s), dur.
Clip locations in the tar come from data/frames/<split>/index_*.csv (written by extract_frames.py).
    python scripts/extract_flow50.py --split train --shard 0 --nshard 4 --procs 24
"""
import argparse, os, sys
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam.data import ROOT, tar_index, tar_path
TMP = os.environ.get("TMPDIR", "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp")
cv2.setNumThreads(1)
_dis = None

def one(args):
    split, clip, off, size, dst = args
    global _dis
    if _dis is None:
        _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    tmp = f"{TMP}/f50_{os.getpid()}.mp4"
    try:
        with open(tar_path(split), "rb") as f:
            f.seek(off); data = f.read(size)
        with open(tmp, "wb") as f:
            f.write(data)
        cap = cv2.VideoCapture(tmp)
        fl, ts, i, prev, acc = [], [], 0, None, []
        while cap.grab():
            m = i % 5
            if m < 4:
                ok, fr = cap.retrieve()
                if not ok: break
                g = cv2.cvtColor(cv2.resize(fr, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                if m in (1, 3):
                    acc.append(cv2.resize(_dis.calc(prev, g, None), (80, 45), interpolation=cv2.INTER_AREA))
                    if m == 3:
                        fl.append((acc[0] + acc[1]) / 2); ts.append((i - 1.5) / 50.0); acc = []
                prev = g
            i += 1
        cap.release()
        if len(fl) < 5:
            print("short", clip, len(fl), i, flush=True); return 0
        np.savez(str(dst) + ".part.npz", flow=np.stack(fl).astype(np.float16), t=np.array(ts, np.float32), dur=(i - 1) / 50.0)
        os.replace(str(dst) + ".part.npz", dst)
        return 1
    except Exception as e:
        print("fail", clip, e, flush=True); return 0
    finally:
        if os.path.exists(tmp): os.remove(tmp)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True); ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = ROOT / "data/flow50" / a.split; out.mkdir(parents=True, exist_ok=True)
    loc = tar_index(a.split)
    todo = [(a.split, c, o, s, out / f"{c}.npz") for c, (o, s) in sorted(loc.items()) if int(c[:8], 16) % a.nshard == a.shard and not (out / f"{c}.npz").exists()]
    if a.limit: todo = todo[:a.limit]
    print(a.split, "clips indexed", len(loc), "todo", len(todo), flush=True)
    with Pool(a.procs) as p:
        k = 0
        for i, r in enumerate(p.imap_unordered(one, todo, chunksize=4)):
            k += r
            if i % 500 == 0: print(i, flush=True)
    print("FLOW50_DONE", a.split, a.shard, k, flush=True)
