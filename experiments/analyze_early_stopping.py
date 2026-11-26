"""LS at epoch 5 and epoch 50 on real records (results/early_stopping/). Run after run_early_stopping:

    python -m experiments.analyze_early_stopping

LS values are cached in ls.json; the table goes to results/early_stopping/summary.md.
"""
import json
import pickle

import numpy as np

from dasdip.metrics import local_similarity_mean
from experiments.config import EARLY_STOP_RECORDS, INPUTS, RESULTS

OUT = RESULTS / "early_stopping"
EPOCHS = (5, 50)


def main():
    path = OUT / "ls.json"
    ls = json.loads(path.read_text()) if path.exists() else {}
    L = ["# Early stopping on real records (MSE, paper settings)", "",
         "| record | epochs | n seeds | LS (lower is better) | energy removed |", "|---|---|---|---|---|"]
    for rec in EARLY_STOP_RECORDS:
        raw = np.load(INPUTS / f"{rec}.npy").astype(np.float32)
        saved = [(p, pickle.load(open(p, "rb"))) for p in sorted(OUT.glob(f"{rec}__seed*.pkl"))]
        for e in EPOCHS:
            vals = []
            for p, arrs in saved:
                den = arrs[e].astype(np.float32)
                key = f"{p.stem}__ep{e}"
                if key not in ls:
                    ls[key] = local_similarity_mean(den, raw - den)
                    path.write_text(json.dumps(ls, indent=1))
                vals.append((ls[key], float(np.sum((raw - den) ** 2) / np.sum(raw ** 2))))
            L.append(f"| {rec} | {e} | {len(vals)} | {np.mean([v[0] for v in vals]):.3f} | "
                     f"{np.mean([v[1] for v in vals]):.3f} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
