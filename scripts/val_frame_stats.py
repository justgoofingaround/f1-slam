"""Frame-level detector of circuits that have no training clips. For each clip: median over its frames of the top-1 similarity to train frames
(ft) and to frames of other validation clips (fv). Clips from circuits missing in train have fv >> ft.
Also computes the same for a sample of train clips with their own track removed from the DB, for calibration.
    python scripts/val_frame_stats.py --tag e4_280x56_b40      -> runs/unseen_<tag>/val_frame_stats.csv
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam.data import NPROC, load_train, load_sample_submission
torch.set_num_threads(NPROC)
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="e4_280x56_b40", help="embedding set: data/emb/<split>_<tag>")
TAG = ap.parse_args().tag
TE, VE, out = Path(f"data/emb/train_{TAG}"), Path(f"data/emb/validation_{TAG}"), Path(f"runs/unseen_{TAG}")
out.mkdir(parents=True, exist_ok=True)

def load(d, ids):
    E, C = [], []
    for i, c in enumerate(ids):
        e = np.load(d / f"{c}.npz")["emb"].astype(np.float32); E.append(e); C.append(np.full(len(e), i))
    return torch.from_numpy(np.concatenate(E)), torch.from_numpy(np.concatenate(C))
t0 = time.time()
tr = load_train(); va = load_sample_submission()
Et, Ct = load(TE, tr.clip_id); Ev, Cv = load(VE, va.clip_id)
trk = torch.from_numpy(pd.factorize(tr.track)[0])
print("loaded", Et.shape, Ev.shape, f"{time.time()-t0:.0f}s", flush=True)

def top_excl(Q, qc, D, dc, excl_fn, k=64):
    best = torch.empty(len(Q))
    for s in range(0, len(Q), 2048):
        S = Q[s:s+2048] @ D.T
        v, i = S.topk(k, dim=1)
        ok = ~excl_fn(qc[s:s+2048, None], dc[i])
        first = ok.float().argmax(1)
        best[s:s+2048] = torch.where(ok.any(1), v.gather(1, first[:, None])[:, 0], torch.tensor(float("nan")))
    return best

def per_clip(vals, qc, n):
    df = pd.DataFrame({"c": qc.numpy(), "v": vals.numpy()})
    return df.groupby("c").v.median().reindex(range(n)).to_numpy()

sel = torch.arange(len(Ev)) % 3 == 0
Qv, qcv = Ev[sel], Cv[sel]
ft = per_clip(top_excl(Qv, qcv, Et, Ct, lambda a, b: torch.zeros_like(b, dtype=torch.bool)), qcv, len(va))
print("val->train", f"{time.time()-t0:.0f}s", flush=True)
fv = per_clip(top_excl(Qv, qcv, Ev, Cv, lambda a, b: a == b), qcv, len(va))
print("val->val", f"{time.time()-t0:.0f}s", flush=True)
va["ft"], va["fv"] = ft, fv; va["d2"] = va.fv - va.ft
# calibration on 1500 train clips: seen (exclude self) vs unseen (exclude own track)
rng = np.random.default_rng(0); qi = torch.from_numpy(np.sort(rng.choice(len(tr), 1500, replace=False)))
m = torch.isin(Ct, qi) & (torch.arange(len(Et)) % 3 == 0)
Qt, qct = Et[m], Ct[m]
seen = per_clip(top_excl(Qt, qct, Et, Ct, lambda a, b: a == b), qct, len(tr))[qi.numpy()]
unseen = per_clip(top_excl(Qt, qct, Et, Ct, lambda a, b: trk[a] == trk[b]), qct, len(tr))[qi.numpy()]
q = [.05, .25, .5, .75, .95]
print("train seen   ft", np.nanquantile(seen, q).round(3))
print("train unseen ft", np.nanquantile(unseen, q).round(3))
print("val ft", np.nanquantile(ft, q).round(3)); print("val fv", np.nanquantile(fv, q).round(3))
print("val d2", np.nanquantile(va.d2, [.5, .7, .8, .85, .87, .9, .95]).round(3))
for th in [0.0, 0.02, 0.04, 0.06, 0.08, 0.1]:
    print("d2 >", th, int((va.d2 > th).sum()))
va[["clip_id", "ft", "fv", "d2"]].to_csv(out / "val_frame_stats.csv", index=False)
pd.DataFrame({"clip": tr.clip_id.to_numpy()[qi.numpy()], "seen": seen, "unseen": unseen}).to_csv(out / "train_calib.csv", index=False)
print("done", f"{time.time()-t0:.0f}s")
