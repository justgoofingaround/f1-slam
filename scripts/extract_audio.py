"""Engine sound of every clip as a log-frequency spectrogram, one column per video frame (20 ms), read from the local dataset tars (F1SLAM_TARS).
Output data/aud/<split>/<clip>.npz: mel (n, 200) uint8 (log energy, 60 Hz - 7 kHz), dur (audio seconds).
    python scripts/extract_audio.py --split train --shard 0 --nshard 4 --procs 22
    python scripts/extract_audio.py --files <folder of mp4 files> --out <folder>      (check on a few loose clips)
Needs PyAV (the "av" package).
"""
import argparse, glob, io, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam.data import ROOT, tar_index, tar_path
SR, NFFT, HOP, NB = 16000, 2048, 320, 200
_FB = None

def fbank():
    global _FB
    if _FB is None:
        fq = np.fft.rfftfreq(NFFT, 1 / SR); ed = np.geomspace(60, 7000, NB + 2); _FB = np.zeros((NB, len(fq)), np.float32)
        for i in range(NB):
            lo, c, hi = ed[i], ed[i + 1], ed[i + 2]; lo = min(lo, c - 7.9); hi = max(hi, c + 7.9)       # at least one FFT bin wide
            _FB[i] = np.clip(np.minimum((fq - lo) / (c - lo), (hi - fq) / (hi - c)), 0, None)
        _FB /= _FB.sum(1, keepdims=True)
    return _FB

def spec(data):
    import av
    c = av.open(io.BytesIO(data)); rs = av.AudioResampler(format="flt", layout="mono", rate=SR); X = []
    for fr in c.decode(audio=0):
        for g in rs.resample(fr): X.append(g.to_ndarray().ravel())
    for g in rs.resample(None): X.append(g.to_ndarray().ravel())
    x = np.concatenate(X).astype(np.float32); c.close(); n = int(round(len(x) / HOP))
    xp = np.pad(x, (NFFT // 2, NFFT // 2 + HOP)); idx = np.arange(n)[:, None] * HOP + np.arange(NFFT)[None]     # column k centred at k * 20 ms
    P = np.abs(np.fft.rfft(xp[idx] * np.hanning(NFFT).astype(np.float32), axis=1)) ** 2
    L = 10 * np.log10(P @ fbank().T + 1e-10)                                                                   # dB
    return np.clip((L + 80) * 2.5, 0, 255).astype(np.uint8), len(x) / SR

def one(args):
    split, clip, off, size, dst = args
    try:
        if split == "file":
            data = open(off, "rb").read()
        else:
            with open(tar_path(split), "rb") as f:
                f.seek(off); data = f.read(size)
        m, dur = spec(data)
        np.savez(str(dst) + ".part.npz", mel=m, dur=np.float32(dur)); os.replace(str(dst) + ".part.npz", dst); return 1
    except Exception as e:
        print("fail", clip, repr(e)[:200], flush=True); return 0

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split"); ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--files"); ap.add_argument("--out")
    a = ap.parse_args()
    if a.files:
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True); todo = [("file", Path(p).stem, p, 0, out / (Path(p).stem + ".npz")) for p in sorted(glob.glob(a.files + "/*.mp4"))]
    else:
        out = ROOT / "data/aud" / a.split; out.mkdir(parents=True, exist_ok=True); loc = tar_index(a.split)
        todo = [(a.split, c, o, s, out / f"{c}.npz") for c, (o, s) in sorted(loc.items()) if int(c[:8], 16) % a.nshard == a.shard and not (out / f"{c}.npz").exists()]
    if a.limit: todo = todo[:a.limit]
    print(a.split, "todo", len(todo), flush=True)
    with Pool(a.procs) as p:
        k = 0
        for i, r in enumerate(p.imap_unordered(one, todo, chunksize=4)):
            k += r
            if i % 500 == 0: print(i, flush=True)
    print("AUD_DONE", a.split, a.shard, k, flush=True)
