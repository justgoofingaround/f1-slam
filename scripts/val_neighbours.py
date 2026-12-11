"""Nearest validation clips of every validation clip (clip similarity over all circuits, frozen frame embeddings).
Clips of one circuit should have neighbours with the same circuit label; the label-fix steps use these lists.
    python scripts/val_neighbours.py submissions/labels_first.csv      -> runs/val_nbrs.npz (clip_id, idx, sim)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam import align
from f1slam.data import NPROC
torch.set_num_threads(NPROC)
E = "e4_280x56_b40"; base = pd.read_csv(sys.argv[1]); K = 10
ids = base.clip_id.to_numpy(); lab = base.track.to_numpy(); em, cl = [], []
for i, c in enumerate(ids):
    z = np.load(f"data/emb/validation_{E}/{c}.npz"); em.append(z["emb"].astype(np.float32)); cl.append(np.full(len(z["emb"]), i))
Eall = torch.from_numpy(np.concatenate(em)); cl = np.concatenate(cl); n = len(ids)
NI = np.zeros((n, K), int); NS = np.zeros((n, K), np.float32)
for i in range(n):
    cs = align._clip_scores((torch.from_numpy(em[i]) @ Eall.T).numpy(), cl)[1]; cs[i] = -1
    o = np.argsort(-cs)[:K]; NI[i], NS[i] = o, cs[o]
    if i % 2000 == 0: print(i, flush=True)
Path("runs").mkdir(exist_ok=True); np.savez("runs/val_nbrs.npz", clip_id=ids, idx=NI, sim=NS)
ok = NS[:, :5] > 0.80; same = (lab[NI[:, :5]] == lab[:, None]) & ok; has = ok.sum(1) >= 2; dis = has & (same.sum(1) < ok.sum(1) / 2)
print("top-1 similarity quantiles", np.quantile(NS[:, 0], [.05, .25, .5, .75, .95]).round(3), "| clips whose label disagrees with most of their neighbours:", int(dis.sum()))
