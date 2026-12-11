"""Speed from engine sound: a CNN over the clip's log-frequency spectrogram (one column per video frame) -> speed at every frame.

Sound depends on the car (engine speed x gear), not on the scenery, so it should carry over to circuits never seen.
    python -m f1slam.audnet train --name aud_fc --ho-pct 3 --width 32 --epochs 30 --spe 300
    python -m f1slam.audnet predict --name aud_fc --split validation --like runs/f50b/pred_validation.npz --out runs/aud_fc/pred_validation.npz
predict writes the same layout as flownet (names, offs, t, v, w, dur): times, yaw rate and duration are copied from --like, speed is replaced.
"""
from __future__ import annotations
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn as nn

from .data import NPROC, ROOT, load_tel
V0, CROP = 50.0, 256


def load(split, ids=None):
    d = ROOT / "data" / "aud" / split; files = sorted(p for p in d.glob("*.npz") if not p.name.endswith(".part.npz"))
    if ids is not None: files = [p for p in files if p.stem in ids]
    def rd(p):
        z = np.load(p); return p.stem, z["mel"]
    with ThreadPoolExecutor(12) as ex: res = list(ex.map(rd, files))
    return [r[0] for r in res], [r[1] for r in res]


class Net(nn.Module):
    def __init__(self, w=64, nb=200, aux=0):
        super().__init__()
        def c2(i, o, sf): return nn.Sequential(nn.Conv2d(i, o, 3, (1, sf), 1, bias=False), nn.BatchNorm2d(o), nn.SiLU(), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU())
        self.f = nn.Sequential(c2(1, w // 2, 1), c2(w // 2, w, 2), c2(w, w, 2), c2(w, w * 2, 2), c2(w * 2, w * 2, 2))       # (B, 2w, T, nb/16)
        d = w * 2 * 2; fo = -(-nb // 16)
        self.red = nn.Sequential(nn.Conv1d(w * 2 * fo, d, 1, bias=False), nn.BatchNorm1d(d), nn.SiLU())
        self.t = nn.ModuleList([nn.Sequential(nn.Conv1d(d, d, 3, 1, k, dilation=k, bias=False), nn.BatchNorm1d(d), nn.SiLU()) for k in (1, 2, 4, 8, 16, 32, 1)])
        self.h = nn.Conv1d(d, 1, 1); self.mix = nn.Conv1d(d + 1, d, 1) if aux else None

    def forward(self, x, u=None):              # x (B, T, nb) in 0..1; u (B, T) rough speed / V0 from the flow model
        z = self.f(x[:, None]); z = self.red(z.permute(0, 1, 3, 2).flatten(1, 2))
        if self.mix is not None: z = self.mix(torch.cat([z, u[:, None]], 1))
        for b in self.t: z = z + b(z)
        return self.h(z)[:, 0]                 # (B, T) speed / V0


def aug(x, rng):
    x = x + rng.normal(0, 0.06, (len(x), 1, 1)).astype(np.float32)                        # gain
    x = x + np.linspace(-1, 1, x.shape[2], dtype=np.float32)[None, None] * rng.normal(0, 0.04, (len(x), 1, 1)).astype(np.float32)   # tilt
    return x


def flow_speed(path, names, lens):
    """rough speed per video frame from a flownet prediction file; None for clips it does not hold"""
    z = np.load(ROOT / path, allow_pickle=True); ix = {str(n): i for i, n in enumerate(z["names"])}; offs = z["offs"]; out = []
    for n, L in zip(names, lens):
        i = ix.get(n); out.append(None if i is None else (np.interp(np.arange(L) * 0.02, z["t"][offs[i]:offs[i + 1]], z["v"][offs[i]:offs[i + 1]]) / V0).astype(np.float32))
    return out


def train(a):
    torch.set_num_threads(a.threads); run = ROOT / "runs" / a.name; run.mkdir(parents=True, exist_ok=True)
    tel, meta = load_tel(); hold = set(a.holdout.split(",")) if a.holdout else set(); trk = meta.set_index("clip_id").track
    t0 = time.time(); names, M = load("train"); Y = []
    for n, m in zip(names, M):
        tt, sp, _ = tel[n]; Y.append((np.interp(np.arange(len(m)) * 0.02, tt, sp) / V0).astype(np.float32))
    U = flow_speed(a.flow, names, [len(m) for m in M]) if a.flow else None
    is_ho = np.array([trk[n] in hold or int(n[:8], 16) % 100 < a.ho_pct for n in names]); ok = np.array([len(m) >= CROP and (U is None or U[i] is not None) for i, m in enumerate(M)])
    tr = np.where(~is_ho & ok)[0]; va = np.where(is_ho & (ok | (U is None)))[0] if is_ho.any() else tr[::50]
    va = np.array([c for c in va if U is None or U[c] is not None])
    print(f"loaded {len(names)} clips in {time.time()-t0:.0f}s; train {len(tr)} val {len(va)}", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; model = Net(a.width, M[0].shape[1], int(bool(a.flow))).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01); spe = a.spe
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * spe, pct_start=0.05); lossf = nn.SmoothL1Loss(beta=0.04); rng = np.random.default_rng(0)
    for ep in range(a.epochs):
        model.train(); tl = 0; t0 = time.time()
        for b in range(spe):
            ci = rng.choice(tr, a.bs); st = [rng.integers(0, len(M[c]) - CROP + 1) for c in ci]
            x = aug(np.stack([M[c][s:s + CROP] for c, s in zip(ci, st)]).astype(np.float32) / 255, rng); y = np.stack([Y[c][s:s + CROP] for c, s in zip(ci, st)])
            u = None
            if U is not None:                                  # per-clip scale and offset noise: the flow speed is only a rough guide (5-7% off on new circuits)
                u = np.stack([U[c][s:s + CROP] for c, s in zip(ci, st)]) * np.exp(rng.normal(0, 0.08, (len(ci), 1))).astype(np.float32) + rng.normal(0, 0.03, (len(ci), 1)).astype(np.float32); u = torch.from_numpy(u.astype(np.float32)).to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                p = model(torch.from_numpy(x).to(dev), u)
            loss = lossf(p.float(), torch.from_numpy(y).to(dev)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        P = infer(model, [M[c] for c in va], dev, aux=None if U is None else [U[c] for c in va]); E = [np.abs(p - Y[c]) * V0 for p, c in zip(P, va)]; e = np.concatenate(E)
        rel = np.array([abs(p.mean() / max(Y[c].mean(), 0.05) - 1) for p, c in zip(P, va)])
        per = {}
        for t in sorted({trk[names[c]] for c in va} if hold else []):
            per[t.replace("2025_", "")] = round(float(np.concatenate([x for x, c in zip(E, va) if trk[names[c]] == t]).mean()), 2)
        print(json.dumps(dict(epoch=ep, loss=round(tl / spe, 4), v_mae=round(float(e.mean()), 2), v_med=round(float(np.median(e)), 2), clip_dist_rel_med=round(float(np.median(rel)), 4), clip_dist_rel_mean=round(float(rel.mean()), 4), per=per, sec=round(time.time() - t0))), flush=True)
        torch.save(dict(model={k: v.cpu() for k, v in model.state_dict().items()}, args=vars(a), nb=M[0].shape[1], aux=int(bool(a.flow))), run / "last.pt")
    print("TRAIN_DONE", flush=True)


@torch.no_grad()
def infer(model, mels, dev, bs=64, aux=None):
    model.eval(); out = [None] * len(mels); order = np.argsort([len(m) for m in mels])
    for b in range(0, len(order), bs):
        ix = order[b:b + bs]; L = max(len(mels[i]) for i in ix); x = np.zeros((len(ix), L, mels[0].shape[1]), np.float32)
        for k, i in enumerate(ix): x[k, :len(mels[i])] = mels[i] / 255.0; x[k, len(mels[i]):] = x[k, len(mels[i]) - 1]
        u = None
        if aux is not None:
            u = np.zeros((len(ix), L), np.float32)
            for k, i in enumerate(ix): u[k, :len(mels[i])] = aux[i]; u[k, len(mels[i]):] = aux[i][-1]
            u = torch.from_numpy(u).to(dev)
        with torch.autocast(dev, enabled=dev == "cuda"):
            p = model(torch.from_numpy(x).to(dev), u).float().cpu().numpy()
        for k, i in enumerate(ix): out[i] = p[k, :len(mels[i])]
    return out


def predict(a):
    torch.set_num_threads(a.threads); run = ROOT / "runs" / a.name; s = torch.load(run / "last.pt", map_location="cpu")
    dev = "cuda" if torch.cuda.is_available() else "cpu"; model = Net(s["args"]["width"], s["nb"], s.get("aux", 0)); model.load_state_dict(s["model"]); model.to(dev)
    z = np.load(ROOT / a.like, allow_pickle=True); names = [str(n) for n in z["names"]]; offs = z["offs"]; t = z["t"]; v = z["v"].copy(); got = 0
    for c0 in range(0, len(names), 3000):
        nm, M = load(a.split, set(names[c0:c0 + 3000])); P = dict(zip(nm, infer(model, M, dev, aux=flow_speed(a.like, nm, [len(m) for m in M]) if s.get("aux", 0) else None)))
        for i in range(c0, min(c0 + 3000, len(names))):
            p = P.get(names[i])
            if p is None: continue
            sl = slice(offs[i], offs[i + 1]); v[sl] = np.interp(t[sl], np.arange(len(p)) * 0.02, np.convolve(np.pad(p, 2, mode="edge"), np.ones(5) / 5, "valid")) * V0; got += 1
        print(min(c0 + 3000, len(names)), "/", len(names), flush=True)
    d = np.abs(v - z["v"]); out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, names=z["names"], offs=offs, t=t, v=v, w=z["w"], dur=z["dur"]); print("PRED_DONE", got, "of", len(names), "clips | mean abs change vs --like m/s", round(float(d.mean()), 2), "->", out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--name", default="aud_a"); ap.add_argument("--holdout", default="")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--spe", type=int, default=400); ap.add_argument("--threads", type=int, default=NPROC); ap.add_argument("--ho-pct", type=int, default=0)
    ap.add_argument("--flow", default="", help="flownet prediction file for the train clips: its speed becomes an extra input"); ap.add_argument("--split", default="validation"); ap.add_argument("--like"); ap.add_argument("--out")
    a = ap.parse_args(); train(a) if a.mode == "train" else predict(a)
