"""All generated figures in paper/report.tex (data from results/final). Run from the repo root:

    python paper/make_figures.py

orig_fig1.png (workflow) and orig_fig3.png (architecture) are crops of the original
paper's Fig. 1 and Fig. 3 and are not generated here.
"""
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dasdip.synthetic import make_synth  # noqa: E402
from experiments.config import ACTIVITY, INPUTS, NOISE_RECORD, REAL, SNRS, job_tag, synth_name  # noqa: E402
from utils import cseis  # noqa: E402

OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = ROOT / "results"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "font.family": "serif"})
DT = 0.0005
BLUE, RED, GREEN, GRAY = "#1f5fbf", "#c8322b", "#2e8b57", "#777777"


def panels(fname, cols, clip, box=None, width=2.15):
    fig, ax = plt.subplots(1, len(cols), figsize=(width * len(cols), 3.6), sharey=True)
    for a, (title, x) in zip(ax, cols):
        a.imshow(x, cmap=cseis(), vmin=-clip, vmax=clip, aspect="auto",
                 extent=(0, x.shape[1], x.shape[0] * DT, 0), interpolation="none")
        a.set_title(title)
        a.set_xlabel("Trace")
        if box:
            r0, r1, c0, c1 = box
            a.add_patch(plt.Rectangle((c0, r0 * DT), c1 - c0, (r1 - r0) * DT, fill=False, ec=BLUE, lw=1.2))
    ax[0].set_ylabel("Time (s)")
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=200)
    plt.close(fig)


def load_pkl(path, epoch=50):
    return pickle.load(open(path, "rb"))[epoch].astype(np.float32)


def ricker(t, f):
    a = (np.pi * f * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def fig_noise_types():
    rng = np.random.default_rng(3)
    nt, nx, dt = 300, 120, 0.002
    t = np.arange(nt)[:, None] * dt
    x = np.arange(nx)[None, :]
    clean = np.zeros((nt, nx))
    for t0, p in ((0.08, 0.0035), (0.25, 0.0022), (0.40, 0.0012)):
        clean += ricker(t - (t0 + p * x), 25)
    random = 0.35 * rng.standard_normal((nt, nx))
    horiz = np.zeros((nt, nx))
    for r in rng.choice(nt, 9, replace=False):
        horiz[r:r + 3, :] += rng.choice([-1, 1]) * 0.9
    vert = np.zeros((nt, nx))
    for c in (17, 18, 55, 91):
        vert[:, c] = 1.2 * rng.standard_normal(nt)
    ring = np.zeros((nt, nx))
    ring[:, 70:85] = 0.7 * np.sin(2 * np.pi * 60 * t) * np.where((x[:, 70:85] % 2) == 0, 1, -1)
    spikes = np.zeros((nt, nx))
    for _ in range(14):
        r0, c0 = rng.integers(2, nt - 4), rng.integers(1, nx - 3)
        spikes[r0:r0 + 4, c0:c0 + 2] = rng.choice([-1, 1]) * 3
    total = clean + random + horiz + vert + ring + spikes
    cols = [("(a) clean signal", clean), ("(b) random noise", random), ("(c) horizontal noise", horiz),
            ("(d) vertical noise", vert), ("(e) coupling ringing", ring), ("(f) erratic spikes", spikes),
            ("(g) what we record", total)]
    fig, ax = plt.subplots(1, 8, figsize=(15, 3.0), sharey=True, gridspec_kw={"width_ratios": [1] * 7 + [0.8]})
    ch = 40
    ax[7].plot(total[:, ch] * 0.35 + 1.4, t[:, 0], color="#999999", lw=0.7, label="recorded")
    ax[7].plot(clean[:, ch] * 0.35 + 0.6, t[:, 0], color="k", lw=0.9, label="clean")
    ax[7].set_title(f"(h) one trace (ch. {ch})")
    ax[7].set_xticks([])
    ax[7].set_xlabel("amplitude")
    ax[7].legend(frameon=False, fontsize=7, loc="lower right")
    for a, (title, d) in zip(ax[:7], cols):
        a.imshow(d, cmap=cseis(), vmin=-1.2, vmax=1.2, aspect="auto", extent=(0, nx, nt * dt, 0),
                 interpolation="none")
        a.set_title(title)
        a.set_xlabel("channel (depth)")
        a.set_xticks([])
    ax[0].set_ylabel("time (s)")
    fig.tight_layout()
    fig.savefig(OUT / "noise_types.png", dpi=200)
    plt.close(fig)


F = R / "final"
SNAPS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 50)
ACT_COL = {"low": "#7fa6d9", "medium": BLUE, "high": "#0b2d66"}


def final_runs():
    return {job_tag(json.loads(l)["job"]): json.loads(l) for l in open(F / "runs.jsonl")}


def raw(rec):
    return np.load(INPUTS / f"{rec}.npy").astype(np.float32)


def fig_repro_eq75():
    d = raw("eq-75")
    k = load_pkl(F / "eq-75__mse__seed42.pkl")
    panels("repro_eq75.png", [("(a) raw eq-75", d), ("(b) denoised", k), ("(c) removed", d - k)],
           np.percentile(np.abs(d), 98), width=2.6)


def fig_real_gallery(recs=(("eq-3", "strong"), ("eq-20", "moderate"), ("eq-44", "weak"))):
    fig, ax = plt.subplots(len(recs), 5, figsize=(11, 3.0 * len(recs)), sharey=True)
    for i, (rec, grp) in enumerate(recs):
        d = raw(rec)
        m = load_pkl(F / f"{rec}__mse__seed42.pkl")
        h = load_pkl(F / f"{rec}__huber__seed42.pkl")
        clip = np.percentile(np.abs(d), 98)
        for j, (t, x) in enumerate((("raw", d), ("MSE: denoised", m), ("MSE: removed", d - m),
                                    ("Huber: denoised", h), ("Huber: removed", d - h))):
            a = ax[i, j]
            a.imshow(x, cmap=cseis(), vmin=-clip, vmax=clip, aspect="auto",
                     extent=(0, x.shape[1], x.shape[0] * DT, 0), interpolation="none")
            a.set_title(f"{rec} ({grp}): {t}" if j == 0 else t)
            if i == len(recs) - 1:
                a.set_xlabel("Trace")
        ax[i, 0].set_ylabel("Time (s)")
    fig.tight_layout()
    fig.savefig(OUT / "real_gallery.png", dpi=170)
    plt.close(fig)


def fig_real_ls():
    ls = json.loads((F / "ls.json").read_text())
    recs = [(r, g) for g, rs in REAL.items() for r in rs]
    x = np.arange(len(recs))
    fig, ax = plt.subplots(figsize=(7.4, 2.7))
    for k, (loss, col, lab) in enumerate((("mse", BLUE, "MSE (paper)"), ("huber", GREEN, "Huber"))):
        v = [[ls[f"{r}__{loss}__seed{s}"] for s in (42, 43, 44)] for r, _ in recs]
        ax.bar(x + (k - 0.5) * 0.38, [np.mean(t) for t in v], 0.36, yerr=[np.std(t) for t in v],
               color=col, label=lab, capsize=2)
    ax.axhline(0.166, color=GRAY, ls=":", lw=1)
    ax.text(len(recs) - 0.5, 0.170, "paper, eq-36", ha="right", fontsize=7, color=GRAY)
    ax.set_xticks(x)
    ax.set_xticklabels([r for r, _ in recs], fontsize=8)
    bounds = np.cumsum([len(rs) for rs in REAL.values()])[:-1] - 0.5
    for b in bounds:
        ax.axvline(b, color="k", lw=0.5, ls="--")
    starts = [0] + list(bounds + 0.5)
    for s0, (g, rs) in zip(starts, REAL.items()):
        ax.text(s0 + (len(rs) - 1) / 2, ax.get_ylim()[1] * 1.0, g + " events", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("local similarity (lower is better)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "real_ls.png", dpi=200)
    plt.close(fig)


def fig_synth_inputs(snrs=(-5.0, 0.0, 5.0, 10.0)):
    noise = raw(NOISE_RECORD).astype(np.float64)
    fig, ax = plt.subplots(3, len(snrs) + 1, figsize=(2.0 * (len(snrs) + 1), 7.2), sharey=True)
    for i, act in enumerate(ACTIVITY):
        for j, snr in enumerate((None,) + tuple(snrs)):
            c, n = make_synth(noise, ACTIVITY[act], 10.0 if snr is None else snr)
            x = c if snr is None else n
            clip = np.percentile(np.abs(n), 98)
            a = ax[i, j]
            a.imshow(x, cmap=cseis(), vmin=-clip, vmax=clip, aspect="auto",
                     extent=(0, x.shape[1], x.shape[0] * DT, 0), interpolation="none")
            a.set_title("clean" if snr is None else f"{snr:+g} dB")
            a.set_xticks([])
        ax[i, 0].set_ylabel(f"{act} activity ({ACTIVITY[act]} events)\nTime (s)")
    fig.tight_layout()
    fig.savefig(OUT / "synth_inputs.png", dpi=150)
    plt.close(fig)


def fig_synth_snr():
    runs = final_runs()
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for act in ACTIVITY:
        y = {}
        for loss in ("mse", "huber"):
            y[loss] = np.array([[runs[f"{synth_name(act, s)}__{loss}__seed{k}"]["snaps"]["50"]["snr"]
                                 for k in (42, 43, 44)] for s in SNRS])
        ax[0].plot(SNRS, y["mse"].mean(1), "o-", ms=3, color=ACT_COL[act], label=f"{act}, MSE")
        ax[0].plot(SNRS, y["huber"].mean(1), "s--", ms=3, color=ACT_COL[act], label=f"{act}, Huber")
        ax[1].plot(SNRS, (y["huber"] - y["mse"]).mean(1), "o-", ms=3, color=ACT_COL[act], label=act)
    ax[0].plot(SNRS, SNRS, color=GRAY, ls=":", lw=1, label="no change")
    ax[0].set_xlabel("input SNR (dB)")
    ax[0].set_ylabel("output SNR (dB)")
    ax[0].legend(frameon=False, fontsize=6.5, ncol=2)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xlabel("input SNR (dB)")
    ax[1].set_ylabel("Huber minus MSE (dB)")
    ax[1].legend(frameon=False, fontsize=7, title="activity", title_fontsize=7)
    for a, t in zip(ax, ("(a) output SNR after 50 epochs", "(b) gain from Huber loss")):
        a.set_title(t)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "synth_snr.png", dpi=200)
    plt.close(fig)


def fig_synth_examples(act="medium", snrs=(0.0, 7.5)):
    runs = final_runs()
    noise = raw(NOISE_RECORD).astype(np.float64)
    fig, ax = plt.subplots(len(snrs), 5, figsize=(11, 3.0 * len(snrs)), sharey=True)
    for i, snr in enumerate(snrs):
        c, n = make_synth(noise, ACTIVITY[act], snr)
        m = load_pkl(F / f"{synth_name(act, snr)}__mse__seed42.pkl")
        h = load_pkl(F / f"{synth_name(act, snr)}__huber__seed42.pkl")
        sm = runs[f"{synth_name(act, snr)}__mse__seed42"]["snaps"]["50"]["snr"]
        sh = runs[f"{synth_name(act, snr)}__huber__seed42"]["snaps"]["50"]["snr"]
        clip = np.percentile(np.abs(n), 98)
        for j, (t, x) in enumerate((("clean", c), (f"noisy ({snr:+g} dB)", n), (f"MSE ({sm:.1f} dB)", m),
                                    (f"Huber ({sh:.1f} dB)", h), ("Huber: removed", n - h))):
            a = ax[i, j]
            a.imshow(x, cmap=cseis(), vmin=-clip, vmax=clip, aspect="auto",
                     extent=(0, x.shape[1], x.shape[0] * DT, 0), interpolation="none")
            a.set_title(t)
            if i == len(snrs) - 1:
                a.set_xlabel("Trace")
        ax[i, 0].set_ylabel("Time (s)")
    fig.tight_layout()
    fig.savefig(OUT / "synth_examples.png", dpi=170)
    plt.close(fig)


def fig_epochs(act="medium"):
    runs = final_runs()
    cols = plt.cm.viridis(np.linspace(0.05, 0.85, len(SNRS)))
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for s, col in zip(SNRS, cols):
        y = np.array([[runs[f"{synth_name(act, s)}__mse__seed{k}"]["snaps"][str(e)]["snr"] for e in SNAPS]
                      for k in (42, 43, 44)])
        ax.plot(SNAPS, y.mean(0), "o-", ms=3, color=col, label=f"input {s:+g} dB")
        ax.fill_between(SNAPS, y.min(0), y.max(0), color=col, alpha=0.15, lw=0)
        ax.axhline(s, color=col, ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(SNAPS)
    ax.set_xticklabels(SNAPS, fontsize=7)
    ax.set_xlabel("training epochs")
    ax.set_ylabel("output SNR (dB)")
    ax.legend(frameon=False, fontsize=7, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "epochs.png", dpi=200)
    plt.close(fig)


def fig_kurt_vs_random():
    d = raw("eq-75")
    k = load_pkl(F / "eq-75__mse__kurtosis__seed42.pkl")
    r = load_pkl(F / "eq-75__mse__random__seed42.pkl")
    panels("kurt_vs_random.png", [("(a) kurtosis: denoised", k), ("(b) random: denoised", r),
                                  ("(c) kurtosis: removed", d - k), ("(d) random: removed", d - r)],
           np.percentile(np.abs(d), 98), width=2.3)


if __name__ == "__main__":
    names = sys.argv[1:] or ["noise_types", "repro_eq75", "real_gallery", "real_ls", "synth_inputs",
                            "synth_snr", "synth_examples", "epochs", "kurt_vs_random"]
    for n in names:
        globals()[f"fig_{n}"]()
    print(sorted(p.name for p in OUT.iterdir()))
