"""Write every record used in the report to results/inputs/<name>.npy (n_time, n_traces).

    python -m experiments.prepare_inputs

Records missing from data_ext/ are downloaded first. Modal uploads this folder.
"""
import numpy as np

from dasdip.data import load_record
from experiments.config import INPUTS, NOISE_RECORD, REAL

if __name__ == "__main__":
    INPUTS.mkdir(parents=True, exist_ok=True)
    for rec in [r for recs in REAL.values() for r in recs] + [NOISE_RECORD]:
        np.save(INPUTS / f"{rec}.npy", load_record(rec))
        print("wrote", INPUTS / f"{rec}.npy", flush=True)
