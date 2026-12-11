"""Ego-motion from optical flow: a small CNN maps 2*ctx+1 consecutive flow fields to speed and yaw rate.

Flow is place-agnostic, so the model carries over to circuits it never saw (checked on held-out tracks).
    python -m f1slam.flownet train --name f50b --flow flow50 --rows 27 --ctx 2 --epochs 30
    python -m f1slam.flownet predict --name f50b --split validation
Output: runs/<name>/pred_<split>.npz with names, offs, t, v (m/s), w (deg/s), dur.
"""
from __future__ import annotations

import argparse, json, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn

from .data import NPROC, ROOT, load_tel, load_train
V0, Y0, F0 = 50.0, 20.0, 8.0


def load_split(split, ids=None, flow="flow", rows=0):
    d = ROOT / "data" / flow / split
    files = sorted(p for p in d.glob("*.npz") if not p.name.endswith(".part.npz"))
    if ids is not None:
        keep = set(ids); files = [p for p in files if p.stem in keep]

    def rd(p):
        z = np.load(p); f = z["flow"]
        return p.stem, (f[:, :rows] if rows else f), z["t"], float(z["dur"])
    names, lens, T, D, chunks = [], [], [], [], []
    with ThreadPoolExecutor(12) as ex:
        for c in range(0, len(files), 500):                      # chunked so peak memory stays near the final size
            res = list(ex.map(rd, files[c:c + 500]))
            names += [r[0] for r in res]; lens += [len(r[1]) for r in res]; T += [r[2] for r in res]; D += [r[3] for r in res]
            chunks.append(np.concatenate([r[1] for r in res])); del res
    offs = np.concatenate([[0], np.cumsum(lens)])
    F = np.empty((offs[-1],) + chunks[0].shape[1:], np.float16); k = 0
    while chunks:
        c = chunks.pop(0); F[k:k + len(c)] = c; k += len(c)
    return names, offs, F, T, D


def windows(offs, ctx=1):
    """(2*ctx+1, N) indices k-ctx..k+ctx, clamped inside each clip"""
    n = offs[-1]; k = np.arange(n); cl = np.repeat(np.arange(len(offs) - 1), np.diff(offs))
    lo, hi = offs[:-1][cl], offs[1:][cl] - 1
    return np.stack([np.clip(k + j, lo, hi) for j in range(-ctx, ctx + 1)])


class Net(nn.Module):
    def __init__(self, w=48, cin=6, hw=(34, 60)):
        super().__init__()
        def blk(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU(), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU())
        self.f = nn.Sequential(nn.Conv2d(cin + 2, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.SiLU(), blk(w, w * 2, 1), blk(w * 2, w * 4, 2), blk(w * 4, w * 4, 2))
        self.h = nn.Sequential(nn.Linear(w * 4 * 2, 256), nn.SiLU(), nn.Linear(256, 2))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, hw[0]), torch.linspace(-1, 1, hw[1]), indexing="ij")
        self.register_buffer("coord", torch.stack([xx, yy])[None])

    def forward(self, x):
        x = torch.cat([x, self.coord.expand(len(x), -1, -1, -1)], 1)
        z = self.f(x)
        return self.h(torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1))


def batch(F, win, idx, flip=None):
    x = np.concatenate([F[w[idx]] for w in win], -1).astype(np.float32) / F0      # (B, H, W, 2*(2ctx+1))
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    if flip is not None:
        f = torch.from_numpy(flip)
        x[f] = x[f].flip(-1)
        x[f, 0::2] = -x[f, 0::2]
    return x


def targets(names, offs, T, tel, mid=True):
    """mid=True: one flow per pair of stored frames (10 fps flow); else flow k is centred at T[i][k] (50 fps flow)."""
    Y = np.zeros((offs[-1], 2), np.float32)
    for i, n in enumerate(names):
        tt, sp, hd = tel[n]; t = T[i]
        if mid:
            h = np.interp(t, tt, hd)
            Y[offs[i]:offs[i + 1], 0] = np.interp((t[1:] + t[:-1]) / 2, tt, sp) / V0
            Y[offs[i]:offs[i + 1], 1] = np.diff(h) / np.diff(t) / Y0
        else:
            Y[offs[i]:offs[i + 1], 0] = np.interp(t, tt, sp) / V0
            Y[offs[i]:offs[i + 1], 1] = (np.interp(t + 0.04, tt, hd) - np.interp(t - 0.04, tt, hd)) / 0.08 / Y0
    return Y


def train(a):
    torch.set_num_threads(a.threads)
    run = ROOT / "runs" / a.name; run.mkdir(parents=True, exist_ok=True)
    tel, meta = load_tel()
    hold = set(a.holdout.split(",")) if a.holdout else set()
    t0 = time.time()
    names, offs, F, T, _ = load_split("train", None, a.flow, a.rows)
    trk = meta.set_index("clip_id").track
    is_ho = np.array([trk[n] in hold or int(n[:8], 16) % 100 < a.ho_pct for n in names])
    Y = targets(names, offs, T, tel, a.flow == "flow")
    win = windows(offs, a.ctx)
    clip_of = np.repeat(np.arange(len(names)), np.diff(offs))
    tr_idx = np.where(~is_ho[clip_of])[0]; va_idx = np.where(is_ho[clip_of])[0][::3] if is_ho.any() else tr_idx[::50]
    print(f"loaded {F.shape} in {time.time()-t0:.0f}s; train {len(tr_idx)} val {len(va_idx)}", flush=True)
    yv = Y[va_idx]
    print("zero-baseline val: v_mae", round(float(np.abs(yv[:, 0] - Y[tr_idx, 0].mean()).mean() * V0), 2), "yaw_mae", round(float(np.abs(yv[:, 1]).mean() * Y0), 2), flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Net(a.width, 2 * (2 * a.ctx + 1), F.shape[1:3]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    spe = min(len(tr_idx) // a.bs, a.spe)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * spe, pct_start=0.05)
    lossf = nn.SmoothL1Loss(beta=0.1)
    rng = np.random.default_rng(0)
    for ep in range(a.epochs):
        model.train(); perm = rng.choice(tr_idx, spe * a.bs, replace=False); tl = 0; t0 = time.time()
        for b in range(spe):
            idx = np.sort(perm[b * a.bs:(b + 1) * a.bs])
            flip = rng.random(len(idx)) < 0.5
            x = batch(F, win, idx, flip); y = torch.from_numpy(Y[idx]).clone(); y[torch.from_numpy(flip), 1] *= -1
            loss = lossf(model(x.to(dev)), y.to(dev))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        model.eval(); P = []
        with torch.no_grad():
            for b in range(0, len(va_idx), 4096):
                P.append(model(batch(F, win, va_idx[b:b + 4096]).to(dev)).cpu().numpy())
        P = np.concatenate(P)
        ev, ey = np.abs(P[:, 0] - yv[:, 0]) * V0, np.abs(P[:, 1] - yv[:, 1]) * Y0
        print(json.dumps(dict(epoch=ep, loss=round(tl / spe, 4), v_mae=round(float(ev.mean()), 2), v_rel_med=round(float(np.median(ev / np.maximum(yv[:, 0] * V0, 5))), 4),
                              yaw_mae=round(float(ey.mean()), 3), yaw_med=round(float(np.median(ey)), 3), yaw_corr=round(float(np.corrcoef(P[:, 1], yv[:, 1])[0, 1]), 4),
                              v_corr=round(float(np.corrcoef(P[:, 0], yv[:, 0])[0, 1]), 4), sec=round(time.time() - t0))), flush=True)
        torch.save(dict(model={k: v.cpu() for k, v in model.state_dict().items()}, args=vars(a), hw=F.shape[1:3]), run / "last.pt")
    print("TRAIN_DONE", flush=True)


@torch.no_grad()
def predict(a):
    torch.set_num_threads(a.threads)
    run = ROOT / "runs" / a.name
    s = torch.load(run / "last.pt", map_location="cpu")
    sa = s["args"]; flow, rows, ctx = sa.get("flow", "flow"), sa.get("rows", 0), sa.get("ctx", 1)
    model = Net(sa["width"], 2 * (2 * ctx + 1), s.get("hw", (34, 60))); model.load_state_dict(s["model"]); model.eval()
    ids = None
    if a.tracks:
        m = load_train(); ids = set(m.clip_id[m.track.isin(a.tracks.split(","))])
    if a.ho_pct:
        m = load_train(); ids = {c for c in m.clip_id if int(c[:8], 16) % 100 < a.ho_pct}
    allids = sorted(p.stem for p in (ROOT / "data" / flow / a.split).glob("*.npz") if not p.name.endswith(".part.npz") and (ids is None or p.stem in ids))
    names, lens, tt, Pv, Pw, D = [], [], [], [], [], []
    for c0 in range(0, len(allids), 1500):                       # chunked: the whole validation split needs more than 20 GB of memory at once
        nm, offs, F, T, Dc = load_split(a.split, allids[c0:c0 + 1500], flow, rows); win = windows(offs, ctx)
        for b in range(0, offs[-1], 4096):
            idx = np.arange(b, min(b + 4096, offs[-1]))
            p = model(batch(F, win, idx)).numpy(); q = model(batch(F, win, idx, np.ones(len(idx), bool))).numpy()
            Pv.append((p[:, 0] + q[:, 0]) / 2 * V0); Pw.append((p[:, 1] - q[:, 1]) / 2 * Y0)
        names += nm; lens += list(np.diff(offs)); D += Dc; tt.append(np.concatenate([(x[1:] + x[:-1]) / 2 for x in T]) if flow == "flow" else np.concatenate(T)); del F
        print(f"{len(names)}/{len(allids)}", flush=True)
    offs = np.concatenate([[0], np.cumsum(lens)])
    np.savez(run / f"pred_{a.split}{a.tag}.npz", names=np.array(names), offs=offs, t=np.concatenate(tt), v=np.concatenate(Pv), w=np.concatenate(Pw), dur=np.array(D))
    print("PRED_DONE", a.split, len(names), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode"); ap.add_argument("--name", default="fn1"); ap.add_argument("--holdout", default="")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--bs", type=int, default=512); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=48); ap.add_argument("--spe", type=int, default=400); ap.add_argument("--threads", type=int, default=NPROC)
    ap.add_argument("--flow", default="flow"); ap.add_argument("--rows", type=int, default=0); ap.add_argument("--ctx", type=int, default=1)
    ap.add_argument("--ho-pct", type=int, default=0, help="hold out this percentage of clips (by id hash); with predict: only those clips")
    ap.add_argument("--split", default="validation"); ap.add_argument("--tracks", default=""); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    train(a) if a.mode == "train" else predict(a)
