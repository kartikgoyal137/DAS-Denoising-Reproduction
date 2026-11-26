"""One DIP training run on one record, with snapshots at several epochs.

Settings follow the paper: 24x24 patches with step 6, 20% kurtosis drop, Adam with
lr 0.001, 50 epochs, the attention network of Fig. 3 (model_torch.DIPAutoencoder1D).
The loss is MSE (the paper) or Huber (our ablation).

Snapshot semantics: at epoch e the model is evaluated with the best-training-loss
weights seen so far, i.e. what a separate run with epochs=e would return
(same seed -> same trajectory).
"""
import copy
import time

import numpy as np
import torch
from scipy.stats import kurtosis

from dasdip.pipeline import make_patches, predict, seed_all, select_patches, training_split, unpatch
from model_torch import DIPAutoencoder1D

SNAPS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 50)
LR = 1e-3


def build_model(input_size: int = 576) -> torch.nn.Module:
    return DIPAutoencoder1D(input_size=input_size, d1=128, d2=32, d3=8, kernel_size=3)


def scores(noisy, den, clean=None):
    m = {"removed": float(np.sum((noisy - den) ** 2) / np.sum(noisy ** 2))}
    if clean is not None:
        m["snr"] = float(10 * np.log10(np.sum(clean ** 2) / np.sum((clean - den) ** 2)))
        m["kept"] = float(np.sum(den * clean) / np.sum(clean ** 2))
    return m


def run_job(noisy, seed, clean=None, keep_epochs=(), device=None, drop_rate=0.2, w=24, s=6,
            batch=1024, select="kurtosis", loss="mse"):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    noisy = np.asarray(noisy, np.float32)
    scale = float(noisy.std())
    dn = noisy / scale

    seed_all(seed)
    patches = make_patches(dn, w, s)
    model = build_model(w * w).to(device)
    seed_all(seed)
    n_all, k_all = len(patches), kurtosis(patches, axis=1)
    patches = select_patches(patches, drop_rate, select, seed)
    k_kept = kurtosis(patches, axis=1)
    xtr = torch.from_numpy(training_split(np.asarray(patches, np.float32))).to(device)
    pred_patches = make_patches(dn, w, s)
    loss_fn = torch.nn.SmoothL1Loss(beta=1.0) if loss == "huber" else torch.nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    g = torch.Generator(device="cpu").manual_seed(seed)

    out = {"snaps": {}, "arrays": {}, "loss": [],
           "select": {"n_all": n_all, "n_kept": len(patches), "kurt_all_mean": float(k_all.mean()),
                      "kurt_kept_mean": float(k_kept.mean()), "kurt_kept_min": float(k_kept.min())}}
    best, best_state = float("inf"), None
    t0 = time.time()
    for ep in range(1, max(SNAPS) + 1):
        model.train()
        perm = torch.randperm(len(xtr), generator=g).to(device)
        tot = torch.zeros((), device=device)
        for i in range(0, len(xtr), batch):
            xb = xtr[perm[i:i + batch]]
            opt.zero_grad(set_to_none=True)
            lval = loss_fn(model(xb), xb)
            lval.backward()
            opt.step()
            tot += lval.detach() * len(xb)
        tl = float(tot) / len(xtr)
        out["loss"].append(tl)
        if tl < best:
            best, best_state = tl, copy.deepcopy(model.state_dict())
        if ep in SNAPS:
            cur = copy.deepcopy(model.state_dict())
            model.load_state_dict(best_state)
            den = unpatch(predict(model, pred_patches, batch, device), dn.shape, w, s) * scale
            model.load_state_dict(cur)
            out["snaps"][ep] = scores(noisy, den, clean)
            if ep in keep_epochs:
                out["arrays"][ep] = den.astype(np.float32)
    out["seconds"] = time.time() - t0
    return out
