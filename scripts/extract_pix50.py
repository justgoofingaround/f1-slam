"""Scenery-band pixel descriptor of every 50 fps frame (rows 7-40% of the frame, grey, 80x15), read from the local dataset tars (F1SLAM_TARS).
Used to find clips cut from the same lap video (identical frames). Output data/pix50/<split>/<clip>.npz: desc (n, 1200) uint8.
    python scripts/extract_pix50.py --split train --shard 0 --nshard 4 --procs 22
"""
import argparse, os, sys
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam.data import ROOT, tar_index, tar_path
TMP = os.environ.get("TMPDIR", "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp")
cv2.setNumThreads(1)

def one(args):
    split, clip, off, size, dst = args
    tmp = f"{TMP}/p50_{os.getpid()}.mp4"
    try:
        with open(tar_path(split), "rb") as f:
            f.seek(off); data = f.read(size)
        with open(tmp, "wb") as f:
            f.write(data)
        cap = cv2.VideoCapture(tmp); D = []
        while True:
            ok, fr = cap.read()
            if not ok: break
            h = fr.shape[0]; g = cv2.cvtColor(fr[int(h * 0.07):int(h * 0.40)], cv2.COLOR_BGR2GRAY); D.append(cv2.resize(g, (80, 15), interpolation=cv2.INTER_AREA).reshape(-1))
        cap.release()
        if len(D) < 25:
            print("short", clip, len(D), flush=True); return 0
        np.savez(str(dst) + ".part.npz", desc=np.stack(D)); os.replace(str(dst) + ".part.npz", dst); return 1
    except Exception as e:
        print("fail", clip, e, flush=True); return 0
    finally:
        if os.path.exists(tmp): os.remove(tmp)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True); ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = ROOT / "data/pix50" / a.split; out.mkdir(parents=True, exist_ok=True); loc = tar_index(a.split)
    todo = [(a.split, c, o, s, out / f"{c}.npz") for c, (o, s) in sorted(loc.items()) if int(c[:8], 16) % a.nshard == a.shard and not (out / f"{c}.npz").exists()]
    if a.limit: todo = todo[:a.limit]
    print(a.split, "clips indexed", len(loc), "todo", len(todo), flush=True)
    with Pool(a.procs) as p:
        k = 0
        for i, r in enumerate(p.imap_unordered(one, todo, chunksize=4)):
            k += r
            if i % 500 == 0: print(i, flush=True)
    print("PIX50_DONE", a.split, a.shard, k, flush=True)
