"""Heading-profile fit of each validation clip against the maps of the circuits that have no training clips.
For every clip labelled with one of those circuits (and, for reference, clips of a few train circuits): the map-matching
cost on each of the four maps missing from train. unseen_relabel.py reads the result.
    python scripts/mapfit.py --base submissions/labels_circuit.csv      -> runs/mapfit_unseen.csv
"""
import argparse, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam import dr, fuse
from f1slam.data import NPROC
ap = argparse.ArgumentParser(); ap.add_argument("--base"); ap.add_argument("--pred", default="runs/f50b/pred_validation.npz"); ap.add_argument("--out", default="runs/mapfit_unseen.csv")
a = ap.parse_args(); P = dr.Pred(a.pred); b = pd.read_csv(a.base).set_index("clip_id")
U = ["2025_miami", "2025_são_paulo", "2025_dutch", "2025_saudi_arabian"]; BASE = ["2025_hungarian", "2025_spanish", "2025_bahrain", "2025_azerbaijan", "2025_austrian", "2025_abu_dhabi"]
MPS = {t: dr.Map(t) for t in U + BASE}
def one(x):
    c, lab = x; torch.set_num_threads(1); t, v, w, d_ = P.get(c); g = dr.integrate(t, v, w, d_); r = dict(clip=c, lab=lab, turn=float(np.ptp(g["head"])), dist=float(g["dist"][-1]))
    for m in U + ([lab] if lab not in U else []):
        f, ro = fuse.own_fracs(g, MPS[m]); r["c_" + (m if m in U else "own")] = float(ro["cost"]); r["s_" + (m if m in U else "own")] = float(ro["s0"])
    return r
if __name__ == "__main__":
    __import__("multiprocessing").set_start_method("fork", force=True)      # the workers read globals set below
    ids = [(c, l) for c, l in zip(b.index, b.track) if (l in U or l in BASE) and c in P.ix]
    with Pool(NPROC) as p: res = p.map(one, ids, chunksize=8)
    pd.DataFrame(res).to_csv(a.out, index=False); print("MAPFIT_DONE", len(res))
