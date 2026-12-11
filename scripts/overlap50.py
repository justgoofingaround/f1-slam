"""Find clips cut from the same lap video, frame-exactly, from the 50 fps scenery descriptors (data/pix50).
For each query clip, every 5th frame looks up its most similar reference frame; votes that agree on (reference clip, frame offset)
are verified on all overlapping frames at full dimension. Output runs/ov50/<track>_<mode>.csv: q, r, d (frames: ref = query + d), n, sim, lo, hi.
Modes: vt validation->train, vv validation->validation, tt train->train (a sample, scored against telemetry: a check of the
detector, not needed for the submission).
    python scripts/overlap50.py --labels submissions/labels_final.csv --tracks 2025_qatar --modes vt vv"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam.data import NPROC, load_telemetry, load_train
ap = argparse.ArgumentParser(); ap.add_argument("--tracks", default="2025_qatar"); ap.add_argument("--modes", nargs="+", default=["tt", "vt", "vv"]); ap.add_argument("--labels", default="submissions/labels_final.csv"); ap.add_argument("--out", default="runs/ov50")
ap.add_argument("--thr", type=float, default=0.97); ap.add_argument("--ver", type=float, default=0.985); ap.add_argument("--calib", type=int, default=300); ap.add_argument("--dim", type=int, default=256)
a = ap.parse_args(); torch.set_num_threads(NPROC); O = Path(a.out); O.mkdir(parents=True, exist_ok=True); train = load_train().set_index("clip_id"); val = pd.read_csv(a.labels).set_index("clip_id"); tel = None
PR = torch.randn(1200, a.dim, generator=torch.Generator().manual_seed(0)) / a.dim ** 0.5
def norm(d):
    e = torch.from_numpy(d.astype(np.float32)); e = e - e.mean(1, keepdim=True); return e / (e.norm(dim=1, keepdim=True) + 1e-6)
def load(split, ids):
    keep, F, E, C, K = [], [], [], [], []
    for c in ids:
        p = Path(f"data/pix50/{split}/{c}.npz")
        if not p.exists(): continue
        e = norm(np.load(p)["desc"]); F.append(e.to(torch.float16)); E.append(e @ PR); C.append(np.full(len(e), len(keep), np.int32)); K.append(np.arange(len(e), dtype=np.int32)); keep.append(c)
    return keep, F, torch.cat(E), np.concatenate(C), np.concatenate(K)
def match(qi, qF, ri, rF, rE, rC, rK, same):
    rows = []; rCt = torch.from_numpy(rC)
    for k, c in enumerate(qi):
        if same and c not in SEL: continue
        f = qF[k].float(); qk = np.arange(0, len(f), 5); S = (f[qk] @ PR) @ rE.T
        if same: S[:, rCt == ri.index(c)] = -1
        sv, si = S.max(1); sv = sv.numpy(); si = si.numpy(); votes = {}
        for j in np.where(sv >= a.thr)[0]: votes.setdefault((int(rC[si[j]]), int(rK[si[j]] - qk[j])), []).append(j)
        for (rc, d), v in votes.items():
            if len(v) < 4: continue
            g = rF[rc].float(); lo = max(0, -d); hi = min(len(f), len(g) - d)                      # query frames lo..hi-1 overlap reference frames lo+d..hi+d-1
            if hi - lo < 15: continue
            s = (f[lo:hi] * g[lo + d:hi + d]).sum(1).numpy()
            rows.append(dict(q=c, r=ri[rc], d=d, votes=len(v), n=hi - lo, nq=len(f), nr=len(g), sim=round(float(s.mean()), 4), simlo=round(float(np.quantile(s, 0.05)), 4), lo=lo, hi=hi))
    return pd.DataFrame(rows, columns=["q", "r", "d", "votes", "n", "nq", "nr", "sim", "simlo", "lo", "hi"])
for track in a.tracks.split(","):
    tk = [t for t in sorted(set(train.track) | set(val.track)) if track in t][0]; ti = list(train.index[train.track == tk]); vi = list(val.index[val.track == tk]); D = {}
    if ti and any(m in a.modes for m in ("tt", "vt")): D["t"] = load("train", ti)
    if vi and any(m in a.modes for m in ("vt", "vv")): D["v"] = load("validation", vi)
    for mode in a.modes:
        if mode[0] not in D or mode[1] not in D: continue
        qi, qF = D[mode[0]][:2]; SEL = set(qi) if mode != "tt" else set(list(np.random.default_rng(0).permutation(qi))[:a.calib])
        d = match(qi, qF, *D[mode[1]][:1], D[mode[1]][1], *D[mode[1]][2:], same=mode[0] == mode[1]); d.to_csv(O / f"{tk}_{mode}.csv", index=False); ok = d[(d.sim >= a.ver)]
        nq = len(SEL & set(qi)); msg = f"{tk} {mode}: {nq} query clips | candidate pairs {len(d)} | verified (sim >= {a.ver}) {len(ok)} | query clips with a verified partner {ok.q.nunique()} ({ok.q.nunique() / max(nq, 1):.3f}) | sim histogram of candidates {np.histogram(d.sim, bins=[-1, .9, .95, .97, .98, .985, .99, .995, 1.01])[0].tolist()} | verified overlap s: median {ok.n.median() / 50 if len(ok) else 0:.1f}, share of query clip {(ok.n / ok.nq).median() if len(ok) else 0:.2f}"
        if mode == "tt":
            if tel is None: tel = load_telemetry()
            g = {c: x[["t_s", "track_fraction", "speed_mps"]] for c, x in tel[tel.clip_id.isin(set(ti))].groupby("clip_id")}; tr = []
            for q, r in zip(d.q, d.r):
                x = g[q].merge(g[r], on=["track_fraction", "speed_mps"]); dd = ((x.t_s_y - x.t_s_x) * 50).round()
                tr.append(float(dd.mode().iloc[0]) if len(x) >= 40 and (dd == dd.mode().iloc[0]).mean() > 0.8 else np.nan)
            d["true_d"] = tr; d.to_csv(O / f"{tk}_{mode}.csv", index=False); T = d.true_d.notna(); V = d.sim >= a.ver
            # recall: pairs that truly overlap by >= 1 s among the sampled queries
            sel = [c for c in qi if c in SEL]; allp = 0; found = 0; key = set(zip(d.q[V], d.r[V]))
            big = pd.concat([g[c].assign(c=c) for c in ti]); kk = big.merge(big[big.c.isin(sel)], on=["track_fraction", "speed_mps"], suffixes=("_r", "_q")); kk = kk[kk.c_r != kk.c_q]; pc = kk.groupby(["c_q", "c_r"]).size(); pc = pc[pc >= 50]
            allp = len(pc); found = sum((q, r) in key for q, r in pc.index)
            msg += f"\n    against telemetry: verified pairs that truly overlap {T[V].mean():.4f} ({int(V.sum())}) | exact offset among those {(d.d[V & T] == d.true_d[V & T]).mean():.4f} | true pairs (>= 1 s) found {found}/{allp} | sim: true {d.sim[T].quantile([.01, .1, .5]).round(4).tolist()} false {d.sim[~T].quantile([.5, .9, .99, 1]).round(4).tolist()}"
        print(msg, flush=True)
print("OV50_DONE")
