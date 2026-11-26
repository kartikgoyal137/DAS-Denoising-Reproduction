"""Choose the local-similarity smoothing window (report Section 3).

The paper does not state the window. We grid-search it on the authors' trained eq-36
model (its saved output, results/ls_calibration/denoised.npy) and pick the setting that reproduces
the paper's LS of 0.166. The choice, rect=(5, 5, 1) with 20 iterations, is frozen in
dasdip/metrics.py and used for every LS value in the report.

    python -m experiments.calibrate_ls

Results are cached in results/ls_calibration/ls_grid.json.
"""
import json

import numpy as np

from dasdip.data import load_record
from dasdip.metrics import local_similarity_mean
from experiments.config import RESULTS

PAPER_LS = 0.166  # paper Table II, eq-36
GRID = [((r, r, 1), n) for r in (5, 10, 20, 30) for n in (20, 50)]
OUT = RESULTS / "ls_calibration"


def main():
    path = OUT / "ls_grid.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    raw = load_record("eq-36").astype(np.float64)
    den = np.load(OUT / "denoised.npy").astype(np.float64)
    for rect, niter in GRID:
        key = f"ls_r{rect[0]}x{rect[1]}_n{niter}"
        if key not in cache:
            cache[key] = local_similarity_mean(den, raw - den, rect, niter)
            path.write_text(json.dumps(cache, indent=1))
        print(f"rect={rect[0]:2d} niter={niter}  LS={cache[key]:.4f}  (paper {PAPER_LS})", flush=True)


if __name__ == "__main__":
    main()
