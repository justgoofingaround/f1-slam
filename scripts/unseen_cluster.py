"""Cluster poorly matched validation clips (car-free embeddings) and write one montage image per cluster.
A person looks at the montages and decides which clusters are which circuit (see the notebook).
    python scripts/unseen_cluster.py <k> <ft threshold> [<csv of candidate clip ids> <output folder>]
Default candidates: clips with ft < threshold and d2 > 0.06 in runs/unseen_<tag>/val_frame_stats.csv.
Output: <folder>/clusters.csv and c<j>.jpg (default folder runs/unseen_<tag>)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam.data import ROOT, load_train, load_sample_submission
TAG = "e4_280x56_b40"; out = Path(f"runs/unseen_{TAG}"); K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
FT = float(sys.argv[2]) if len(sys.argv) > 2 else 0.85
def desc(d, ids):
    X = np.stack([np.load(Path(d) / f"{c}.npz")["emb"].astype(np.float32).mean(0) for c in ids])
    return X / np.linalg.norm(X, axis=1, keepdims=True)
tr = load_train(); va = load_sample_submission()
st = pd.read_csv(out / "val_frame_stats.csv")
Xv = desc(f"data/emb/validation_{TAG}", va.clip_id); Xt = desc(f"data/emb/train_{TAG}", tr.clip_id)
C = np.where((st.ft < FT) & (st.d2 > 0.06))[0]
if len(sys.argv) > 3:   # explicit candidate list + output dir
    ids = set(pd.read_csv(sys.argv[3]).clip_id); C = np.where(va.clip_id.isin(ids))[0]
    out = Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
print("candidates", len(C))
Z = Xv[C]; rng = np.random.default_rng(0); best = None
for rep in range(10):
    cen = Z[rng.choice(len(Z), K, replace=False)]
    for _ in range(60):
        lab = (Z @ cen.T).argmax(1)
        cen = np.stack([Z[lab == j].mean(0) if (lab == j).any() else cen[j] for j in range(K)]); cen /= np.linalg.norm(cen, axis=1, keepdims=True)
    s = (Z @ cen.T).max(1).sum()
    if best is None or s > best[0]: best = (s, lab, cen)
_, lab, cen = best
tc = tr.groupby("track").apply(lambda g: Xt[g.index].mean(0)); TC = np.stack(tc.values); TC /= np.linalg.norm(TC, axis=1, keepdims=True)
va["cluster"] = -1; va.loc[C, "cluster"] = lab
info = []
for j in range(K):
    m = C[lab == j]; nn = cen[j] @ TC.T; o = np.argsort(-nn)[:3]
    info.append({"cluster": j, "n": int(len(m)), "ft_med": round(float(st.ft[m].median()), 3), "d2_med": round(float(st.d2[m].median()), 3),
                 "near": [(tc.index[i][5:], round(float(nn[i]), 3)) for i in o]})
    print(info[-1], flush=True)
    tiles = []
    for cid in rng.choice(va.clip_id[m].to_numpy(), min(8, len(m)), replace=False):
        z = np.load(ROOT / "data/frames/validation" / f"{cid}.npz"); jpg, offs = z["jpg"], z["offsets"]; i = (len(offs) - 1) // 2
        f = cv2.imdecode(jpg[offs[i]:offs[i + 1]], cv2.IMREAD_COLOR); tiles.append(cv2.resize(f[:int(0.45 * f.shape[0])], (320, 81)))
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out / f"c{j}.jpg"), np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 75])
va[["clip_id", "cluster"]].to_csv(out / "clusters.csv", index=False)
