"""Demo: denoise one DAS record with one DIP model (Huber loss, one seed).

    python demo/demo.py                     # eq-36, seed 42
    python demo/demo.py --record eq-75      # any FORGE record (downloaded if needed)
    python demo/demo.py --ls                # also compute local similarity (slower)

Trains the attention DIP network for 50 epochs on the record's own patches (no clean
data), then plots three panels on the same colour scale: the noisy input, the denoised
output and the removed part (input - output). The figure is saved to
demo/demo_<record>.png.
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dasdip.data import FORGE_DT, load_record  # noqa: E402
from dasdip.train import run_job  # noqa: E402
from utils import cseis  # noqa: E402

EPOCHS = 50


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", default="eq-36", help="FORGE record, e.g. eq-36, eq-68, eq-75")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ls", action="store_true", help="also compute local similarity (lower is better)")
    ap.add_argument("--show", action="store_true", help="open the figure in a window as well")
    args = ap.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    noisy = load_record(args.record)
    print(f"record {args.record}: {noisy.shape[0]} time samples x {noisy.shape[1]} channels")
    print(f"training {EPOCHS} epochs, Huber loss, seed {args.seed}, on {device} ...", flush=True)

    t0 = time.time()
    r = run_job(noisy, seed=args.seed, keep_epochs=(EPOCHS,), loss="huber", device=device)
    den = r["arrays"][EPOCHS]
    removed = noisy - den
    sel = r["select"]
    print(f"done in {time.time() - t0:.0f} s")
    print(f"patches: {sel['n_all']} total, {sel['n_kept']} kept by the kurtosis filter")
    print(f"training loss: epoch 1 {r['loss'][0]:.4f} -> epoch {EPOCHS} {r['loss'][-1]:.4f}")
    print(f"energy removed: {r['snaps'][EPOCHS]['removed']:.1%}")

    title_extra = ""
    if args.ls:
        from dasdip.metrics import local_similarity_mean
        ls = local_similarity_mean(den, removed, device=device)
        print(f"local similarity: {ls:.3f}  (lower is better)")
        title_extra = f", LS {ls:.3f}"

    clip = float(np.percentile(np.abs(noisy), 99))
    extent = (0, noisy.shape[1], noisy.shape[0] * FORGE_DT, 0)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True, constrained_layout=True)
    panels = [("(a) Noisy input", noisy), ("(b) Denoised (Huber DIP)", den), ("(c) Removed = input - denoised", removed)]
    for ax, (title, x) in zip(axes, panels):
        im = ax.imshow(x, cmap=cseis(), vmin=-clip, vmax=clip, aspect="auto", extent=extent, interpolation="none")
        ax.set_title(title)
        ax.set_xlabel("Channel")
    axes[0].set_ylabel("Time (s)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Amplitude")
    fig.suptitle(f"FORGE {args.record}, {EPOCHS} epochs, seed {args.seed}: "
                 f"{r['snaps'][EPOCHS]['removed']:.0%} of the energy removed{title_extra}")

    out = ROOT / "demo" / f"demo_{args.record}.png"
    fig.savefig(out, dpi=150)
    print(f"figure saved to {out.relative_to(ROOT)}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
