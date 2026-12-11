"""First pass over validation: circuit by nearest-neighbour vote over train frames, position by aligning the clip
against its best-matching train clips. Only the circuit labels of this file survive into the final submission.

    python scripts/predict_align.py --train-emb data/emb/train_e4_280x56_b40 --val-emb data/emb/validation_e4_280x56_b40 --n-cand 4 --out submissions/align.csv
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam import align, metric, retrieval, submission
from f1slam.data import load_sample_submission, load_telemetry, load_tracks, track_length

ap = argparse.ArgumentParser()
ap.add_argument("--train-emb", default="data/emb/train_e4_280x56_b40")
ap.add_argument("--val-emb", default="data/emb/validation_e4_280x56_b40")
ap.add_argument("--out", default="submissions/align.csv")
ap.add_argument("--n-cand", type=int, default=12)
ap.add_argument("--fallback-csv", default="", help="rows for clips without embeddings (default: the sample submission)")
a = ap.parse_args()
t0 = time.time()
db = retrieval.build_db(Path(a.train_emb))
ix = align.ClipIndex(db, load_telemetry())
L = {t: track_length(t) for t in load_tracks()}
print(f"db {len(db.clip_ids)} clips {len(db.frac)} frames ({time.time()-t0:.0f}s)", flush=True)
fb = (pd.read_csv(a.fallback_csv) if a.fallback_csv else load_sample_submission()).set_index("clip_id")
rows, diag = [], []
for i, cid in enumerate(load_sample_submission().clip_id):
    f = Path(a.val_emb) / f"{cid}.npz"
    if not f.exists():
        rows.append(fb.loc[cid].to_dict() | {"clip_id": cid}); diag.append({"clip_id": cid, "mode": "fallback"}); continue
    z = np.load(f); dur = float(z["duration"])
    p = retrieval.predict_clip(db, z["emb"], z["t_s"], dur, track_lengths=L)
    q = align.predict_aligned(ix, z["emb"], z["t_s"], dur, p["track"], n_cand=a.n_cand)
    if q is None:
        fs, fe, fk, mode = p["fraction_start"], p["fraction_end"], p["path_fracs"], "vote"
    else:
        fs, fe, fk, mode = q["fraction_start"], q["fraction_end"], q["path_fracs"], "align"
    xy = retrieval.map_points(p["track"], fk)
    rows.append({"clip_id": cid, "track": p["track"], "fraction_start": fs, "fraction_end": fe,
                 **dict(zip(metric.PATH_COLS, xy.ravel()))})
    diag.append({"clip_id": cid, "mode": mode, "track": p["track"], "conf": p["conf_track"], "top1": p["top1"],
                 "align_score": q["score"] if q else np.nan})
    if i % 1000 == 0:
        print(i, f"{time.time()-t0:.0f}s", flush=True)
sub = pd.DataFrame(rows)
submission.write(sub, a.out)
d = pd.DataFrame(diag); d.to_csv(Path(a.out).with_suffix(".diag.csv"), index=False)
print("wrote", a.out, d["mode"].value_counts().to_dict(), f"{time.time()-t0:.0f}s")
