"""Position network: DINOv2 ViT fine-tuned on the scenery band of train frames to classify (circuit, 5 m bin).

    python -m f1slam.posnet train --name pnfull --epochs 3
    python -m f1slam.posnet circuits --name pnfull --split validation --labels <labels.csv> --out runs/pnfull/val_circuits.npz
    python -m f1slam.posnet predict --name pnfull_b --arch vit_base_patch14_dinov2.lvd142m --split validation --labels <labels.csv> --out runs/pnfull_b/lp_val
    python -m f1slam.posnet pseudo --split validation --pos runs/stn_val/pos.npz --fold 0 --folds 5 --out runs/stn_val/lp --epochs 3
Predictions: one npz per clip with lp (frames, bins of the clip's circuit) float16 log-probabilities (renormalised
inside the circuit) and t_s.
"""
from __future__ import annotations

import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data import NPROC, ROOT, load_telemetry, load_train

DEV = "cuda" if torch.cuda.is_available() else "cpu"        # CPU works too, but is very slow
BIN = 5.0; H, W = 84, 476; R0, R1 = 0.07, 0.40
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255; STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def layout():
    """circuit -> (first bin, number of bins, length m), over the 20 train circuits in sorted order"""
    from .dr import Map
    tr = load_train(); out, k = {}, 0
    for t in sorted(tr.track.unique()):
        L = Map(t).L; nb = int(np.ceil(L / BIN)) + 1; out[t] = (k, nb, L); k += nb
    return out, k


def load_clips(split, ids):
    def rd(c):
        z = np.load(ROOT / "data" / "frames" / split / f"{c}.npz"); return z["jpg"], z["offsets"], z["frame_idx"] / 50.0
    with ThreadPoolExecutor(16) as ex:
        return list(ex.map(rd, ids))


def crop(buf, aug=None):
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR); h = im.shape[0]; im = im[int(R0 * h):int(R1 * h)]
    if aug is not None:
        dx, sc, br, ct = aug; hh, ww = im.shape[:2]; cw = int(ww * sc); x0 = int(np.clip((ww - cw) / 2 + dx * ww, 0, ww - cw)); ch = int(hh * sc); y0 = (hh - ch) // 2
        im = im[y0:y0 + ch, x0:x0 + cw]
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32)
    if aug is not None:
        im = (im - im.mean()) * ct + im.mean() + br
    return ((im - MEAN) / STD).transpose(2, 0, 1)


class DS(torch.utils.data.Dataset):
    def __init__(self, clips, bins, train):
        self.c, self.bins, self.train = clips, bins, train
        self.ix = np.array([(i, k) for i, c in enumerate(clips) for k in range(len(c[2]))], np.int32)
    def __len__(self): return len(self.ix)
    def __getitem__(self, j):
        i, k = self.ix[j]; jpg, off, _ = self.c[i]; rng = np.random
        aug = (rng.uniform(-0.03, 0.03), rng.uniform(0.9, 1.0), rng.uniform(-20, 20), rng.uniform(0.8, 1.25)) if self.train else None
        return torch.from_numpy(crop(jpg[off[k]:off[k + 1]], aug)), np.float32(self.bins[i][k]) if self.bins is not None else np.float32(0), i, k


ARCH = "vit_small_patch14_dinov2.lvd142m"


class Net(nn.Module):
    def __init__(self, nout):
        super().__init__()
        import timm
        self.b = timm.create_model(ARCH, pretrained=True, num_classes=0, dynamic_img_size=True)
        self.h = nn.Sequential(nn.Linear(self.b.num_features, 1024), nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, nout))
    def forward(self, x): return self.h(self.b(x))


def fit(net, clips, bins, nout, a, save=None):
    ds = DS(clips, bins, True); dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True, prefetch_factor=4)
    dev = DEV; steps = a.epochs * len(dl)
    opt = torch.optim.AdamW([{"params": net.b.parameters(), "lr": a.lr}, {"params": net.h.parameters(), "lr": a.lr * 10}], weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, a.lr * 10], total_steps=steps, pct_start=0.05); ar = torch.arange(-4, 5, device=dev)
    print(f"{len(ds)} frames, {len(dl)} steps/epoch, {nout} classes", flush=True); s = 0
    for ep in range(a.epochs):
        net.train(); tl = 0; t0 = time.time()
        for x, b, _, _ in dl:
            x, b = x.to(dev, non_blocking=True), b.to(dev)
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                lg = net(x)
            ls = torch.log_softmax(lg.float(), 1); c = b.round().long(); idx = (c[:, None] + ar[None]).clamp(0, nout - 1)
            w = torch.exp(-0.5 * ((idx.float() - b[:, None]) / 1.5) ** 2); w = w / w.sum(1, keepdim=True)
            loss = -(w * ls.gather(1, idx)).sum(1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tl += loss.item(); s += 1
            if s % 200 == 0: print(f"ep {ep} step {s}/{steps} loss {tl / (s - ep * len(dl)):.3f} {(time.time()-t0) / (s - ep * len(dl)):.3f}s/step", flush=True)
        if save: torch.save(dict(model=net.state_dict(), nout=nout), save)
        print(f"EPOCH {ep} loss {tl / len(dl):.4f} {time.time()-t0:.0f}s", flush=True)
    del dl


def labelled(a, lay):
    """train clips with true labels (minus --exclude lists): clips, bins"""
    tr = load_train(); tel = pd.read_parquet(a.tel) if a.tel else load_telemetry()
    excl = set()
    if a.exclude:
        for v in json.load(open(a.exclude)).values(): excl |= set(v["held"]) | set(v["dropped"])
    tr = tr[~tr.clip_id.isin(excl)]
    if a.limit: tr = tr.sample(a.limit, random_state=0)
    ids = tr.clip_id.tolist(); t0 = time.time(); clips = load_clips("train", ids); print(f"loaded {len(ids)} clips in {time.time()-t0:.0f}s (excluded {len(excl)})", flush=True)
    g = dict(tuple(tel[tel.clip_id.isin(set(ids))][["clip_id", "t_s", "track_fraction"]].groupby("clip_id"))); trk = dict(zip(tr.clip_id, tr.track))
    bins = [lay[trk[c]][0] + np.interp(cl[2], g[c].t_s.to_numpy(), g[c].track_fraction.to_numpy()) * lay[trk[c]][2] / BIN for c, cl in zip(ids, clips)]
    return clips, bins


def train(a):
    lay, nout = layout(); run = ROOT / "runs" / a.name; run.mkdir(parents=True, exist_ok=True)
    clips, bins = labelled(a, lay)
    net = Net(nout).to(DEV); fit(net, clips, bins, nout, a, run / "last.pt"); print("TRAIN_DONE", flush=True)


def pseudo(a):
    """Cross-fitted self-training: --pos npz (clip_id, track, dense fractions at 21 times, dur). Trains on the clips whose
    fold differs from --fold and writes log-probabilities for the clips of --fold into --out. With --labelled the train
    clips with true labels are added and the class layout is the 20 train circuits; --init starts from runs/<init>/last.pt."""
    from .dr import Map
    z = np.load(a.pos, allow_pickle=True); ids = [str(c) for c in z["clip_id"]]; trk = [str(t) for t in z["track"]]; dense, dur = z["dense"], z["dur"]
    if a.labelled: lay, nout = layout()
    else:
        lay, k = {}, 0
        for t in sorted(set(trk)):
            L = Map(t).L; nb = int(np.ceil(L / BIN)) + 1; lay[t] = (k, nb, L); k += nb
        nout = k
    fold = np.array([int(c[:8], 16) % a.folds for c in ids]); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    clips = load_clips(a.split, ids); TD = np.linspace(0, 1, 21)
    bins = [lay[t][0] + np.interp(cl[2], TD * d, dn) * lay[t][2] / BIN for t, cl, d, dn in zip(trk, clips, dur, dense)]
    tr = [i for i in range(len(ids)) if fold[i] != a.fold]; te = [i for i in range(len(ids)) if fold[i] == a.fold]
    print(f"fold {a.fold}: train {len(tr)} clips, predict {len(te)}", flush=True)
    tc, tb = [clips[i] for i in tr], [bins[i] for i in tr]
    if a.labelled:
        lc, lb = labelled(a, lay); tc, tb = lc + tc, lb + tb
    net = Net(nout)
    if a.init: net.load_state_dict(torch.load(ROOT / "runs" / a.init / "last.pt", map_location="cpu")["model"])
    net = net.to(DEV); fit(net, tc, tb, nout, a); net.eval()
    with torch.no_grad():
        for c0 in range(0, len(te), 400):
            part = te[c0:c0 + 400]; ds = DS([clips[i] for i in part], None, False)
            dl = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=False, num_workers=a.workers); LG = []
            for x, _, _, _ in dl:
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    LG.append(net(x.to(DEV)).float().cpu())
            LG = torch.cat(LG); k = 0
            for i in part:
                n = len(clips[i][2]); b0, nb, _ = lay[trk[i]]; lg = LG[k:k + n]; k += n
                np.savez(out / f"{ids[i]}.npz", lp=torch.log_softmax(lg[:, b0:b0 + nb], 1).numpy().astype(np.float16), t_s=clips[i][2])
    print("PSEUDO_DONE", flush=True)


@torch.no_grad()
def predict(a):
    lay, nout = layout(); run = ROOT / "runs" / a.name; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.clips:
        tr = load_train().set_index("clip_id"); L = json.load(open(a.clips)); ids = [c for v in L.values() for c in v["held"]]; lab = {c: tr.at[c, "track"] for c in ids}
    else:
        d = pd.read_csv(a.labels); d = d[d.track.isin(lay)]; ids = d.clip_id.tolist(); lab = dict(zip(d.clip_id, d.track))
    ids = [c for c in ids if not (out / f"{c}.npz").exists() and (ROOT / "data" / "frames" / a.split / f"{c}.npz").exists()]
    s = torch.load(run / "last.pt", map_location="cpu"); net = Net(nout); net.load_state_dict(s["model"]); net = net.to(DEV).eval()
    for c0 in range(0, len(ids), 400):
        part = ids[c0:c0 + 400]; clips = load_clips(a.split, part); ds = DS(clips, None, False)
        dl = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=False, num_workers=a.workers); LG = []
        for x, _, _, _ in dl:
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                LG.append(net(x.to(DEV)).float().cpu())
        LG = torch.cat(LG); k = 0
        for c, cl in zip(part, clips):
            n = len(cl[2]); b0, nb, _ = lay[lab[c]]; lg = LG[k:k + n]; k += n
            np.savez(out / f"{c}.npz", lp=torch.log_softmax(lg[:, b0:b0 + nb], 1).numpy().astype(np.float16), t_s=cl[2], own=torch.logsumexp(lg[:, b0:b0 + nb], 1).numpy() - torch.logsumexp(lg, 1).numpy())
        print(f"{c0 + len(part)}/{len(ids)}", flush=True)
    print("PRED_DONE", flush=True)


@torch.no_grad()
def circuits(a):
    """Per validation clip: mean log-probability of each of the 20 train circuits (bins summed per circuit) -> <out>.npz"""
    lay, nout = layout(); run = ROOT / "runs" / a.name; names = list(lay)
    ids = pd.read_csv(a.labels).clip_id.tolist(); ids = [c for c in ids if (ROOT / "data" / "frames" / a.split / f"{c}.npz").exists()]
    s = torch.load(run / "last.pt", map_location="cpu"); net = Net(nout); net.load_state_dict(s["model"]); net = net.to(DEV).eval(); out = []
    for c0 in range(0, len(ids), 400):
        part = ids[c0:c0 + 400]; clips = load_clips(a.split, part); ds = DS(clips, None, False)
        dl = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=False, num_workers=a.workers); LG = []
        for x, _, _, _ in dl:
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                LG.append(torch.log_softmax(net(x.to(DEV)).float(), 1).cpu())
        LG = torch.cat(LG); k = 0
        for c, cl in zip(part, clips):
            n = len(cl[2]); lg = LG[k:k + n]; k += n
            out.append(np.array([torch.logsumexp(lg[:, lay[t][0]:lay[t][0] + lay[t][1]], 1).mean().item() for t in names]))
        print(f"{c0 + len(part)}/{len(ids)}", flush=True)
    np.savez(a.out, clip_id=np.array(ids), tracks=np.array(names), logp=np.array(out)); print("CIRC_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--name", default="pn1"); ap.add_argument("--exclude", default=""); ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=256); ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--workers", type=int, default=min(11, max(NPROC - 1, 1))); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--labelled", action="store_true"); ap.add_argument("--init", default=""); ap.add_argument("--pos", default=""); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--tel", default=""); ap.add_argument("--split", default="validation"); ap.add_argument("--labels", default=""); ap.add_argument("--clips", default=""); ap.add_argument("--out", default="")
    ap.add_argument("--arch", default=ARCH); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--r1", type=float, default=R1); ap.add_argument("--hh", type=int, default=H)
    a = ap.parse_args(); ARCH = a.arch; R1 = a.r1; H = a.hh; torch.manual_seed(a.seed); np.random.seed(a.seed); {"train": train, "predict": predict, "circuits": circuits, "pseudo": pseudo}[a.mode](a)
