"""Circuits with training clips, on validation: image-model log-probabilities (one or more runs, averaged) -> decode with the circuit speed
profile and forward-backward smoothing (posclf.decode_prof) -> overwrite fractions and path in --base.
    python scripts/predict_dec.py --lp runs/pnfull_b/lp_val --pred runs/f50gc/pred_validation.npz --base submissions/labels_final.csv --out submissions/seen_decoded.csv
Also writes <out>.fracs.npz: the fractions at the eight scored times of every clip it placed."""
import argparse, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam import dr, fuse, metric, posclf, submission
from f1slam.data import NPROC, load_telemetry, load_train
ap = argparse.ArgumentParser(); ap.add_argument("--lp", default="runs/pnfull/lp_val"); ap.add_argument("--pred", default="runs/f50b/pred_validation.npz"); ap.add_argument("--base", default="submissions/labels_final.csv"); ap.add_argument("--out", default="submissions/seen_decoded.csv")
ap.add_argument("--se", type=float, default=0.04); ap.add_argument("--tau", type=float, default=0.4); ap.add_argument("--sig", type=float, default=1.2); ap.add_argument("--noprof", action="store_true")
a = ap.parse_args(); DIRS = [Path(p) for p in a.lp.split(",")]; KT = fuse.KT; G = {}; MP = None; PROF = None
def one(c):
    torch.set_num_threads(1); zs = [np.load(p / f"{c}.npz") for p in DIRS]; t = zs[0]["t_s"]; LP = np.mean([z["lp"].astype(np.float32) for z in zs], 0); g = G[c]
    if len(zs) > 1: LP = LP - np.log(np.exp(LP).sum(1, keepdims=True))
    s, r = posclf.decode_prof(LP, t, g, MP, PROF, KT * g["dur"], a.se, a.tau, a.sig)
    if s is None: return None
    f = MP.frac(np.clip(s, 0, MP.L)); f[1] = max(f[1], f[0]); return f
if __name__ == "__main__":
    __import__("multiprocessing").set_start_method("fork", force=True)      # the workers read globals set below
    P = dr.Pred(a.pred); train = load_train(); tel = load_telemetry(); base = pd.read_csv(a.base).set_index("clip_id"); out = base.copy(); FO = {}
    for track in sorted(train.track.unique()):
        MP = dr.Map(track); ids = [c for c in base.index[base.track == track] if c in P.ix and all((p / f"{c}.npz").exists() for p in DIRS)]; G.clear()
        for c in ids:
            t, v, w, d_ = P.get(c); G[c] = dr.integrate(t, v, w, d_)
        PROF = None if a.noprof else posclf.build_prof(tel[tel.clip_id.isin(set(train.clip_id[train.track == track]))], MP)
        with Pool(NPROC) as p: res = p.map(one, ids, chunksize=8)
        mv = []
        for c, f in zip(ids, res):
            if f is None: continue
            mv.append(abs(f[0] - base.at[c, "fraction_start"]) * MP.L); FO[c] = f; out.loc[c, ["fraction_start", "fraction_end"]] = [float(f[0]), float(f[1])]; out.loc[c, metric.PATH_COLS] = MP.xy_at(MP.s_of_frac(f[2:])).ravel()
        mv = np.array(mv); print(track, int((base.track == track).sum()), "clips,", len(mv), "re-placed | start moved median", round(float(np.median(mv)), 1), "m, >30 m:", round(float((mv > 30).mean()), 3), flush=True)
    submission.write(out.reset_index(), a.out); np.savez(Path(a.out).with_suffix(".fracs.npz"), clip_id=np.array(list(FO)), fracs=np.array(list(FO.values()))); print("wrote", a.out, "PREDICT_DONE", flush=True)
