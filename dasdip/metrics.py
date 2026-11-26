"""Local similarity (LS), the paper's score on real data (Chen & Fomel 2015).

LS compares the denoised record with the removed part; lower means less signal was
removed with the noise. This is a vectorised PyTorch re-implementation of the authors'
`utils.localsimi`: the same shaping-regularised division and conjugate-gradient
iteration. The triangle smoother is built per axis as a matrix by applying the
authors' 1-D smoother to unit vectors, so boundary handling matches exactly.
"""
from functools import lru_cache

import numpy as np
import scipy.sparse as sp

import utils

# Smoothing window, chosen once so that the authors' trained eq-36 model gives the
# paper's LS of 0.166 (we get 0.168), see experiments/calibrate_ls.py.
LS_RECT = (5, 5, 1)
LS_NITER = 20


@lru_cache(maxsize=32)
def _smooth_matrix(n: int, nb: int):
    if nb <= 1:
        return None
    par = {"nm": n, "nd": n, "nbox": [nb, 1, 1], "ndat": [n, 1, 1], "ndim": 3}
    cols = []
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        cols.append(utils.trianglen_lop(e, dict(par), 0, 0))
    return sp.csr_matrix(np.array(cols).T)


def local_similarity_mean(denoised, removed, rect=LS_RECT, niter=LS_NITER, device=None) -> float:
    import torch
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d1 = torch.as_tensor(np.asarray(denoised, np.float64), device=device)
    d2 = torch.as_tensor(np.asarray(removed, np.float64), device=device)
    m0 = _smooth_matrix(d1.shape[0], int(rect[0]))
    m1 = _smooth_matrix(d1.shape[1], int(rect[1]))
    M0 = None if m0 is None else torch.as_tensor(m0.toarray(), device=device)
    M1 = None if m1 is None else torch.as_tensor(m1.toarray(), device=device)

    def S(x):
        if M0 is not None:
            x = M0 @ x
        if M1 is not None:
            x = (M1 @ x.T).T
        return x

    def divne(num, den, eps_cg=0.1, tol_cg=1e-6):
        n = num.numel()
        nrm = torch.sqrt(n / torch.sum(den * den))
        num, den = num * nrm, den * nrm
        w = den
        p = torch.zeros_like(num)
        x = torch.zeros_like(num)
        r = -num
        g0 = gnp = 0.0
        sp_ = sx = sr = None
        for it in range(1, niter + 1):
            gp = eps_cg * p
            gx = -eps_cg * x + w * r
            gp = gp + S(gx)
            gx = S(gp.clone())
            gr = w * gx
            gn = float(torch.sum(gp * gp))
            if it == 1:
                g0 = gn
                sp_, sx, sr = gp, gx, gr
            else:
                alpha = gn / gnp
                if alpha < tol_cg or gn / g0 < tol_cg:
                    return x
                sp_, sx, sr = alpha * sp_ + gp, alpha * sx + gx, alpha * sr + gr
            beta = float(torch.sum(sr * sr) + eps_cg * (torch.sum(sp_ * sp_) - torch.sum(sx * sx)))
            alpha = -gn / beta
            p = alpha * sp_ + p
            x = alpha * sx + x
            r = alpha * sr + r
            gnp = gn
        return x

    r1 = divne(d2, d1)
    r2 = divne(d1, d2)
    return float(torch.sqrt(torch.abs(r1 * r2)).mean())
