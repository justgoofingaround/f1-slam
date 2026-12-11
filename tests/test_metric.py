import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1slam.metric import procrustes_rmse  # noqa: E402


def test_procrustes_invariant_to_similarity():
    rng = np.random.default_rng(0)
    gt = np.cumsum(rng.normal(size=(6, 2)) * 10, 0)
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pred = 3.2 * gt @ R.T + np.array([5.0, -2.0])
    assert procrustes_rmse(pred, gt) < 1e-9


def test_procrustes_rejects_mirror():
    gt = np.array([[0, 0], [10, 1], [20, 4], [30, 9], [40, 16], [50, 25]], float)
    assert procrustes_rmse(gt * [1, -1], gt) > 1.0
