"""Patch / select / predict / unpatch steps of the workflow (paper Fig. 1).

All 2-D records are (n_time, n_traces). Patching uses the authors' yc_patch helpers.
"""
import numpy as np
import torch

from utils import remove_columns_kurtosis, yc_patch, yc_patch_inv


def seed_all(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_patches(d: np.ndarray, w: int = 24, s: int = 6) -> np.ndarray:
    return np.asarray(yc_patch(np.asarray(d, dtype=np.float64), w, w, s, s), dtype=np.float32)


def unpatch(p: np.ndarray, shape: tuple, w: int = 24, s: int = 6) -> np.ndarray:
    return yc_patch_inv(np.asarray(p, dtype=np.float64).T, shape[0], shape[1], w, w, s, s)


def select_patches(p: np.ndarray, drop_rate: float, select: str = "kurtosis", seed: int = 0) -> np.ndarray:
    if select == "kurtosis":
        return remove_columns_kurtosis(p, drop_rate)
    if select == "random":
        n_keep = len(remove_columns_kurtosis(p, drop_rate))
        idx = np.sort(np.random.default_rng(seed).choice(len(p), n_keep, replace=False))
        return p[idx]
    raise ValueError(select)


def training_split(p: np.ndarray) -> np.ndarray:
    # hold out the last 10%, like Keras validation_split=0.1
    n_val = max(1, int(round(0.1 * len(p))))
    return p[:-n_val]


@torch.no_grad()
def predict(model, patches, batch=1024, device=None) -> np.ndarray:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    out = []
    for i in range(0, len(patches), batch):
        xb = torch.from_numpy(np.asarray(patches[i:i + batch], np.float32)).to(device)
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out, axis=0)
