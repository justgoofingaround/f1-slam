"""Read a dataset tar (a local file, or a URL read by byte range) and save subsampled frames per clip.

The source is F1SLAM_TARS: a folder or a URL prefix that holds train.tar and validation.tar.
Each worker handles tar members whose header starts in [seg*chunk, (seg+1)*chunk), so segments can run in parallel.
Output per clip: <F1SLAM_ROOT>/data/frames/<split>/<clip_id>.npz with
    jpg      uint8 concat of JPEG bytes (480x270 RGB-order JPEGs of full frames)
    offsets  int64 (n+1,) byte offsets into jpg
    frame_idx int32 frame numbers kept (every STRIDE-th frame, t = idx / 50)
    n_frames int total decoded frames
Also appends "clip_id,split,offset,size" to data/frames/<split>/index_<seg>.csv (tar location, to refetch clips).

    python scripts/extract_frames.py --split validation --seg 0 --nseg 16
"""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam.data import ROOT  # noqa: E402

STRIDE, W, H = 5, 480, 270


def source(split):
    """(location, size in bytes) of <split>.tar under F1SLAM_TARS."""
    base = os.environ.get("F1SLAM_TARS")
    if not base:
        raise SystemExit("set F1SLAM_TARS to the folder or URL prefix that holds train.tar and validation.tar")
    loc = f"{base.rstrip('/')}/{split}.tar"
    if not loc.startswith("http"):
        return loc, os.path.getsize(loc)
    head = subprocess.run(["curl", "-sIL", loc], capture_output=True, text=True).stdout.lower()
    sizes = [int(line.split(":")[1]) for line in head.splitlines() if line.startswith("content-length")]
    if not sizes:
        raise SystemExit(f"could not read the size of {loc}")
    return loc, sizes[-1]


class FileReader:
    """Sequential reader over a local tar, same interface as RangeReader."""

    def __init__(self, path, pos):
        self.f = open(path, "rb")
        self.f.seek(pos)
        self.pos = pos

    def read(self, n):
        b = self.f.read(n)
        if len(b) < n:
            raise IOError(f"tar ended at {self.pos + len(b)}")
        self.pos += n
        return b

    def close(self):
        self.f.close()


class RangeReader:
    """Sequential reader over an HTTP byte range that reconnects on early EOF."""

    def __init__(self, url, pos):
        self.url, self.pos, self.proc = url, pos, None
        self._open()

    def _open(self):
        if self.proc:
            self.proc.kill()
        self.proc = subprocess.Popen(["curl", "-sL", "--retry", "5", "-r", f"{self.pos}-", self.url],
                                     stdout=subprocess.PIPE, bufsize=1 << 20)

    def read(self, n):
        out, tries = bytearray(), 0
        while len(out) < n:
            b = self.proc.stdout.read(n - len(out))
            if not b:
                tries += 1
                if tries > 20:
                    raise IOError(f"stream died at {self.pos}")
                self._open()
                continue
            out += b
            self.pos += len(b)
        return bytes(out)

    def close(self):
        self.proc.kill()


def is_header(b):
    if len(b) != 512 or b[257:262] != b"ustar":
        return False
    try:
        chk = int(b[148:156].split(b"\0")[0].strip() or b"-1", 8)
    except ValueError:
        return False
    return chk == sum(b[:148]) + 256 + sum(b[156:])


def octal(b):
    return int(b.split(b"\0")[0].strip() or b"0", 8)


def frames_from(path):
    cap = cv2.VideoCapture(path)
    buf, offs, idx, i = bytearray(), [0], [], 0
    while cap.grab():
        if i % STRIDE == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
            ok, enc = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])
            buf += enc.tobytes()
            offs.append(len(buf))
            idx.append(i)
        i += 1
    cap.release()
    return np.frombuffer(bytes(buf), np.uint8), np.array(offs, np.int64), np.array(idx, np.int32), i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--seg", type=int, required=True)
    ap.add_argument("--nseg", type=int, required=True)
    ap.add_argument("--out", default=str(ROOT / "data" / "frames"))
    a = ap.parse_args()

    loc, total = source(a.split)
    chunk = (total // a.nseg) // 512 * 512
    start, end = a.seg * chunk, (total if a.seg == a.nseg - 1 else (a.seg + 1) * chunk)
    out = Path(a.out) / a.split
    out.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(a.out) / "tmp"
    tmpdir.mkdir(exist_ok=True)
    idx_f = open(out / f"index_{a.seg}.csv", "a")

    r = RangeReader(loc, start) if loc.startswith("http") else FileReader(loc, start)
    # sync to the first header at or after start
    blk = r.read(512)
    while not is_header(blk):
        blk = r.read(512)
    n_done = 0
    while True:
        hdr_pos = r.pos - 512
        if hdr_pos >= end or blk == b"\0" * 512:
            break
        name = blk[:100].split(b"\0")[0].decode()
        prefix = blk[345:500].split(b"\0")[0].decode()
        if prefix:
            name = prefix + "/" + name
        size, typ = octal(blk[124:136]), blk[156:157]
        padded = (size + 511) // 512 * 512
        if typ in (b"0", b"\0") and name.endswith(".mp4"):
            clip = Path(name).stem
            dst = out / f"{clip}.npz"
            data = r.read(padded)[:size]
            if not dst.exists():
                with tempfile.NamedTemporaryFile(suffix=".mp4", dir=tmpdir) as tf:
                    tf.write(data)
                    tf.flush()
                    jpg, offs, fidx, n = frames_from(tf.name)
                np.savez(str(dst) + ".part.npz", jpg=jpg, offsets=offs, frame_idx=fidx, n_frames=n)
                os.replace(str(dst) + ".part.npz", dst)
            idx_f.write(f"{clip},{a.split},{hdr_pos + 512},{size}\n")
            idx_f.flush()
            n_done += 1
        else:
            r.read(padded)
        blk = r.read(512)
    r.close()
    print(f"{a.split} seg {a.seg}: {n_done} clips", flush=True)


if __name__ == "__main__":
    main()
