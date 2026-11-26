"""Tables for the main experiments (results/final/). Run after run_experiments:

    python -m experiments.analyze_experiments

Computes local similarity for every saved real-record output (cached in ls.json, uses
the GPU if there is one) and writes results/final/summary.md.
"""
import json
import pickle

import numpy as np

from dasdip.metrics import local_similarity_mean
from experiments.config import ACTIVITY, INPUTS, REAL, RESULTS, SEEDS3, SEEDS5, SNRS, job_tag, synth_name
from dasdip.train import SNAPS

OUT = RESULTS / "final"


def load_runs():
    runs = {}
    for line in open(OUT / "runs.jsonl"):
        r = json.loads(line)
        runs[job_tag(r["job"])] = r
    return runs


def compute_ls(runs):
    path = OUT / "ls.json"
    ls = json.loads(path.read_text()) if path.exists() else {}
    todo = [(t, r["job"]["data"]) for t, r in runs.items()
            if r["job"]["kind"] == "real" and t not in ls and (OUT / f"{t}.pkl").exists()]
    if todo:
        print(f"computing LS for {len(todo)} outputs", flush=True)
    for t, rec in todo:
        raw = np.load(INPUTS / f"{rec}.npy").astype(np.float64)
        den = pickle.load(open(OUT / f"{t}.pkl", "rb"))[50].astype(np.float64)
        ls[t] = local_similarity_mean(den, raw - den)
        path.write_text(json.dumps(ls, indent=1))
    return ls


def ms(v, f="{:.3f}"):
    return f"{f.format(np.mean(v))} ± {f.format(np.std(v))}"


def main():
    runs = load_runs()
    ls = compute_ls(runs)
    L = [f"# Main experiments ({len(runs)} runs, Modal H100)\n"]

    L += ["## Real FORGE records, 50 epochs, 3 seeds (mean ± std)\n",
          "| activity | record | LS MSE | LS Huber | removed MSE | removed Huber |", "|---|---|---|---|---|---|"]
    for grp, recs in REAL.items():
        for rec in recs:
            row = [grp, rec]
            vals = {}
            for loss in ("mse", "huber"):
                tags = [f"{rec}__{loss}__seed{s}" for s in SEEDS3]
                vals[loss] = ([ls[t] for t in tags if t in ls],
                              [runs[t]["snaps"]["50"]["removed"] for t in tags if t in runs])
            row += [ms(vals["mse"][0]), ms(vals["huber"][0]), ms(vals["mse"][1], "{:.2f}"),
                    ms(vals["huber"][1], "{:.2f}")]
            L.append("| " + " | ".join(row) + " |")

    L += ["\n## Synthetic records: output SNR (dB) at epoch 50 and at the best epoch, 3 seeds\n",
          "| activity (events) | input SNR | MSE ep50 | Huber ep50 | Huber − MSE | MSE best | best ep (MSE) "
          "| kept MSE | kept Huber |",
          "|---|---|---|---|---|---|---|---|---|"]
    for act, n in ACTIVITY.items():
        for snr in SNRS:
            d = synth_name(act, snr)
            g = {}
            for loss in ("mse", "huber"):
                rs = [runs[f"{d}__{loss}__seed{s}"] for s in SEEDS3 if f"{d}__{loss}__seed{s}" in runs]
                g[loss] = {"ep50": [r["snaps"]["50"]["snr"] for r in rs],
                           "kept": [r["snaps"]["50"]["kept"] for r in rs],
                           "curve": [[r["snaps"][str(e)]["snr"] for e in SNAPS] for r in rs]}
                g[loss]["best"] = [max(c) for c in g[loss]["curve"]]
                g[loss]["best_ep"] = [SNAPS[int(np.argmax(c))] for c in g[loss]["curve"]]
            dlt = np.subtract(g["huber"]["ep50"], g["mse"]["ep50"])
            L.append(f"| {act} ({n}) | {snr:+g} | {ms(g['mse']['ep50'], '{:.2f}')} | "
                     f"{ms(g['huber']['ep50'], '{:.2f}')} | {dlt.mean():+.2f} ({(dlt > 0).sum()}/{len(dlt)}) | "
                     f"{ms(g['mse']['best'], '{:.2f}')} | {g['mse']['best_ep']} | "
                     f"{np.mean(g['mse']['kept']):.2f} | {np.mean(g['huber']['kept']):.2f} |")

    L += ["\n## Kurtosis vs random patch selection (MSE, 50 epochs, 5 seeds)\n",
          "| record | metric | kurtosis | random |", "|---|---|---|---|"]
    for d in ("eq-75", synth_name("medium", 5.0)):
        rs = {sel: [runs[f"{d}__mse__{sel}__seed{s}"] for s in SEEDS5 if f"{d}__mse__{sel}__seed{s}" in runs]
              for sel in ("kurtosis", "random")}
        L.append(f"| {d} | mean kurtosis of kept patches | "
                 f"{np.mean([r['select']['kurt_kept_mean'] for r in rs['kurtosis']]):.2f} | "
                 f"{np.mean([r['select']['kurt_kept_mean'] for r in rs['random']]):.2f} |")
        L.append(f"| {d} | removed | {ms([r['snaps']['50']['removed'] for r in rs['kurtosis']])} | "
                 f"{ms([r['snaps']['50']['removed'] for r in rs['random']])} |")
        if d == "eq-75":
            L.append(f"| {d} | LS | {ms([ls[job_tag(r['job'])] for r in rs['kurtosis'] if job_tag(r['job']) in ls])} | "
                     f"{ms([ls[job_tag(r['job'])] for r in rs['random'] if job_tag(r['job']) in ls])} |")
        else:
            L.append(f"| {d} | SNR ep50 | {ms([r['snaps']['50']['snr'] for r in rs['kurtosis']], '{:.2f}')} | "
                     f"{ms([r['snaps']['50']['snr'] for r in rs['random']], '{:.2f}')} |")
            L.append(f"| {d} | best SNR | "
                     f"{ms([max(v['snr'] for v in r['snaps'].values()) for r in rs['kurtosis']], '{:.2f}')} | "
                     f"{ms([max(v['snr'] for v in r['snaps'].values()) for r in rs['random']], '{:.2f}')} |")
    secs = [r["seconds"] for r in runs.values()]
    L.append(f"\nGPU training time {sum(secs):.0f} s total, {np.mean(secs):.1f} s per run.")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
