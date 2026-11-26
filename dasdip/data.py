"""FORGE DAS records. Every loader returns an array of shape (n_time, n_traces), float32.

eq-36 and eq-68 ship with the repository in data/. All other records come from the
archive cited in the paper (github.com/chenyk1990/dasdenoising-dataonly) and are
downloaded to data_ext/ the first time they are needed.
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FORGE_DT = 0.0005
URL = "https://raw.githubusercontent.com/chenyk1990/dasdenoising-dataonly/main/mat_raw/{}.mat"


def download_mat(name: str, dest: Path = ROOT / "data_ext") -> Path:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"{name}.mat"
    if not out.exists() or out.stat().st_size == 0:
        tmp = out.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(name), tmp)
        tmp.rename(out)
    return out


def _load_mat(path: Path) -> np.ndarray:
    import h5py
    with h5py.File(path, "r") as f:
        keys = [k for k in f.keys() if isinstance(f[k], h5py.Dataset) and f[k].ndim == 2]
        return np.asarray(f[max(keys, key=lambda k: f[k].size)])


def load_record(name: str) -> np.ndarray:
    if name in ("eq-36", "eq-68"):
        return np.load(ROOT / "data" / f"{name}.npy").T.astype(np.float32)
    if name.startswith(("eq-", "mic-")):
        # stored as (960 traces, 2000 samples)
        return _load_mat(download_mat(name)).T.astype(np.float32)
    raise ValueError(f"unknown record {name}")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        print(download_mat(n))
