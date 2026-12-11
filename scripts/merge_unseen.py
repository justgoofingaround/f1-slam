"""Override base predictions for clips voted to circuits missing from train: set the track, a lap-span from the
median train speed, and a straight-line path (placeholders: these rows are placed properly later).
    python scripts/merge_unseen.py --base submissions/align.csv --vote runs/vote/vote.csv --out submissions/labels_first.csv"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam import metric, submission
from f1slam.data import PATH_TIMES, load_train, track_length
ap = argparse.ArgumentParser()
ap.add_argument("--base"); ap.add_argument("--vote", default="runs/vote/vote.csv"); ap.add_argument("--out")
ap.add_argument("--share", type=float, default=0.7); ap.add_argument("--val-emb", default="data/emb/validation_e4_280x56_b40")
ap.add_argument("--fs", type=float, default=0.5)
a = ap.parse_args()
UN = ["2025_miami", "2025_são_paulo", "2025_dutch"]
tr = load_train(); L = {t: track_length(t) for t in set(tr.track) | set(UN)}
v = float(np.median((tr.fraction_end - tr.fraction_start) * tr.track.map(L) / tr.duration_s))
print("median speed m/s", round(v, 1))
base = pd.read_csv(a.base).set_index("clip_id"); vote = pd.read_csv(a.vote).set_index("clip_id")
sel = vote.index[vote.vote.isin(UN) & (vote.share > a.share)]
for cid in sel:
    t = vote.vote[cid]; dur = float(np.load(Path(a.val_emb) / f"{cid}.npz")["duration"])
    fe = min(1.0, a.fs + v * dur / L[t])
    xs = v * dur * np.asarray(PATH_TIMES)
    base.loc[cid, "track"] = t; base.loc[cid, "fraction_start"] = a.fs; base.loc[cid, "fraction_end"] = fe
    base.loc[cid, metric.PATH_COLS] = np.stack([xs, np.zeros_like(xs)], 1).ravel()
print("overridden", len(sel), vote.loc[sel].vote.value_counts().to_dict())
submission.write(base.reset_index(), a.out); print("wrote", a.out)
