"""Main experiments (report Sections 3, 4 and 5) on Modal H100 GPUs: 182 training runs.

    python -m experiments.prepare_inputs        # once, writes results/inputs/
    modal run -m experiments.run_experiments    # -> results/final/
    python -m experiments.analyze_experiments   # LS and tables -> results/final/summary.md

Runs:
  * 12 real FORGE records x {MSE, Huber} x 3 seeds
  * 15 synthetic records (3 activity levels x 5 input SNRs) x {MSE, Huber} x 3 seeds
  * kurtosis vs random patch selection on eq-75 and the medium 5 dB record, MSE, 5 seeds
Finished runs are skipped, so an interrupted run can simply be restarted.
"""
import json
import pickle
import time

import modal

from experiments.config import (ACTIVITY, INPUTS, LOSSES, NOISE_RECORD, REAL, RESULTS, SEEDS3, SEEDS5, SNRS,
                                job_tag, synth_name)

OUT = RESULTS / "final"
BUDGET_S = 30 * 60


def jobs():
    J = []
    for recs in REAL.values():
        for rec in recs:
            for loss in LOSSES:
                J += [dict(data=rec, kind="real", loss=loss, seed=s, keep=(50,)) for s in SEEDS3]
    for act in ACTIVITY:
        for snr in SNRS:
            for loss in LOSSES:
                J += [dict(data=synth_name(act, snr), act=act, snr=snr, kind="synth", loss=loss, seed=s,
                           keep=(50,) if s == 42 else ()) for s in SEEDS3]
    for sel in ("kurtosis", "random"):
        J += [dict(data="eq-75", kind="real", loss="mse", select=sel, seed=s, keep=(50,), tag="sel")
              for s in SEEDS5]
        J += [dict(data=synth_name("medium", 5.0), act="medium", snr=5.0, kind="synth", loss="mse",
                   select=sel, seed=s, keep=(), tag="sel") for s in SEEDS5]
    return J


image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.7.1", "numpy==2.2.6", "scipy==1.15.3", "h5py==3.13.0")
    .add_local_dir(str(INPUTS), remote_path="/inputs")
    .add_local_python_source("utils", "model_torch", "dasdip", "experiments")
)
app = modal.App("das-dip-final", image=image)


@app.function(gpu="H100", timeout=900, max_containers=6, scaledown_window=20)
def run_one(job):
    import numpy as np
    import torch

    from dasdip.synthetic import make_synth
    from dasdip.train import run_job
    clean = None
    if job["kind"] == "real":
        noisy = np.load(f"/inputs/{job['data']}.npy")
    else:
        noise = np.load(f"/inputs/{NOISE_RECORD}.npy").astype(np.float64)
        clean, noisy = make_synth(noise, ACTIVITY[job["act"]], job["snr"])
    r = run_job(noisy, job["seed"], clean=clean, keep_epochs=job["keep"],
                select=job.get("select", "kurtosis"), loss=job["loss"], device=torch.device("cuda"))
    r["arrays"] = {e: a.astype(np.float16) for e, a in r["arrays"].items()}
    r["job"] = {k: v for k, v in job.items() if k != "keep"}
    r["gpu"] = torch.cuda.get_device_name(0)
    return r


@app.local_entrypoint()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    J = jobs()
    done = set()
    if (OUT / "runs.jsonl").exists():
        done = {job_tag(json.loads(l)["job"]) for l in open(OUT / "runs.jsonl")}
    J = [j for j in J if job_tag(j) not in done]
    print(f"{len(J)} jobs to run ({len(done)} already done), budget {BUDGET_S}s", flush=True)
    t0, n = time.time(), 0
    with open(OUT / "runs.jsonl", "a") as f:
        for r in run_one.map(J, order_outputs=False):
            n += 1
            arrays = r.pop("arrays")
            tag = job_tag(r["job"])
            if arrays:
                with open(OUT / f"{tag}.pkl", "wb") as fa:
                    pickle.dump(arrays, fa)
            f.write(json.dumps(r) + "\n")
            f.flush()
            el = time.time() - t0
            s50 = r["snaps"][50]
            extra = f" snr={s50['snr']:.2f}" if "snr" in s50 else ""
            print(f"[{n}/{len(J)} {el:5.0f}s] {tag} run={r['seconds']:.1f}s removed={s50['removed']:.3f}{extra}",
                  flush=True)
            if el > BUDGET_S:
                print("BUDGET REACHED - stopping (run again to continue)", flush=True)
                break
    print(f"done: {n} jobs in {time.time() - t0:.0f}s", flush=True)
