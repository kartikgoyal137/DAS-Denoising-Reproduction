"""Denoise eq-36 with the authors' trained Keras model, exactly as their Pred notebook does.

Needs TensorFlow (see requirements-tf.txt):

    .venv-tf/bin/python -m experiments.tf_reference

Writes results/ls_calibration/denoised.npy (n_time, n_traces). It is used only to choose
the local-similarity smoothing window (experiments/calibrate_ls.py).
"""
import json
import time

import numpy as np

from experiments.config import RESULTS, ROOT
from utils import yc_patch, yc_patch_inv

W, S = 24, 6
MODEL = ROOT / "model" / "FORGE_model_eq-36_p24_s6_drop_0.2_ep50.h5"
OUT = RESULTS / "ls_calibration"


def main():
    import tensorflow as tf  # noqa: F401
    from keras.models import load_model
    model = load_model(MODEL, compile=False)
    raw = np.load(ROOT / "data" / "eq-36.npy")  # stored (960 traces, 2000 samples)
    p = yc_patch(raw, W, W, S, S)
    den = yc_patch_inv(model.predict(p, batch_size=1024, verbose=0).T, raw.shape[0], raw.shape[1], W, W, S, S)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "denoised.npy", den.T.astype(np.float32))
    (OUT / "config.json").write_text(json.dumps(
        {"data": "eq-36", "model": MODEL.name, "n_params": int(model.count_params()), "time": time.ctime()}))
    print("wrote", OUT / "denoised.npy", den.T.shape)


if __name__ == "__main__":
    main()
