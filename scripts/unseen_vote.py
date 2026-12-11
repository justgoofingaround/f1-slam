"""Track vote over train frames plus pseudo-labelled seed clips for circuits missing from train.
Each val frame votes with its top-10 neighbours (excluding its own clip); clip label = weighted majority.
    python scripts/unseen_vote.py '<seeds json>' <rounds> <share>
seeds json: {circuit: [[clusters.csv, [cluster ids]], ...]}. Output: runs/vote/vote.csv (clip_id, vote, share)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam.data import NPROC, ROOT, load_train, load_sample_submission
torch.set_num_threads(NPROC)
TAG = "e4_280x56_b40"; out = Path("runs/vote"); out.mkdir(parents=True, exist_ok=True)
SEEDS = json.loads(sys.argv[1]); ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 2; SHARE = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
tr, va = load_train(), load_sample_submission()
def load(d, ids):
    E, C = [], []
    for i, c in enumerate(ids):
        e = np.load(Path(d) / f"{c}.npz")["emb"].astype(np.float32); E.append(e); C.append(np.full(len(e), i))
    return torch.from_numpy(np.concatenate(E)), torch.from_numpy(np.concatenate(C))
Et, Ct = load(f"data/emb/train_{TAG}", tr.clip_id); Ev, Cv = load(f"data/emb/validation_{TAG}", va.clip_id)
tracks = sorted(tr.track.unique()) + list(SEEDS); T = len(tracks)
lt = torch.from_numpy(tr.track.map({t: i for i, t in enumerate(tracks)}).to_numpy())[Ct]
vlab = np.full(len(va), -1)
for t, groups in SEEDS.items():   # {track: [[cluster_csv, [ids]], ...]}
    for f, cs in groups:
        c = pd.read_csv(f).set_index("clip_id").cluster.reindex(va.clip_id).to_numpy()
        vlab[np.isin(c, cs)] = tracks.index(t)
seedm = vlab >= 0
for it in range(ITERS + 1):
    m = torch.from_numpy(vlab[Cv.numpy()] >= 0)
    D = torch.cat([Et, Ev[m]]); dl = torch.cat([lt, torch.from_numpy(vlab[Cv.numpy()][m.numpy()])]); dc = torch.cat([torch.full_like(Ct, -1), Cv[m]])
    V = torch.zeros(len(va), T)
    for s in range(0, len(Ev), 4096):
        v, i = (Ev[s:s+4096] @ D.T).topk(10, dim=1)
        w = torch.exp((v - v[:, :1]) / 0.02) * (dc[i] != Cv[s:s+4096, None])
        V.index_add_(0, Cv[s:s+4096], torch.zeros(len(v), T).scatter_add_(1, dl[i], w))
    P = V / V.sum(1, keepdim=True); share, best = P.max(1)
    best, share = best.numpy(), share.numpy()
    un = best >= T - len(SEEDS)
    print("iter", it, {t: int((best == tracks.index(t)).sum()) for t in SEEDS}, "confident", {t: int(((best == tracks.index(t)) & (share > SHARE)).sum()) for t in SEEDS}, flush=True)
    if it < ITERS:
        vlab = np.where(un & (share > SHARE), best, vlab)
va["vote"] = [tracks[b] for b in best]; va["share"] = share
va[["clip_id", "vote", "share"]].to_csv(out / "vote.csv", index=False)
print(va.vote.value_counts().to_string())
rng = np.random.default_rng(2)
for t in SEEDS:
    for kind, mm in [("new", (va.vote == t).to_numpy() & ~seedm), ("weak", (va.vote == t).to_numpy() & ~seedm & (share < 0.7))]:
        ids = va.clip_id[mm].to_numpy()
        if not len(ids): continue
        tiles = []
        for cid in rng.choice(ids, min(16, len(ids)), replace=False):
            z = np.load(ROOT / "data/frames/validation" / f"{cid}.npz"); jpg, offs = z["jpg"], z["offsets"]; i = (len(offs) - 1) // 2
            f = cv2.imdecode(jpg[offs[i]:offs[i + 1]], cv2.IMREAD_COLOR); tiles.append(cv2.resize(f[:int(0.5 * f.shape[0])], (320, 90)))
        while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / f"{t[5:8]}_{kind}.jpg"), np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 75])
