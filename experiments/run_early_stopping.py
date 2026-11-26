"""Early stopping on real records (report Section 4.1): epoch 5 against epoch 50.

    python -m experiments.prepare_inputs            # once, writes results/inputs/
    modal run -m experiments.run_early_stopping     # -> results/early_stopping/
    python -m experiments.analyze_early_stopping    # LS table -> results/early_stopping/summary.md

MSE loss, paper settings. eq-75 and eq-20: 5 seeds (3 saved); eq-36 and eq-68: 3 seeds (1 saved).
"""
import json
import pickle
import time

import modal

from experiments.config import EARLY_STOP_RECORDS, INPUTS, RESULTS, SEEDS3, SEEDS5

OUT = RESULTS / "early_stopping"
BUDGET_S = 14 * 60


def jobs():
    J = []
    for rec in EARLY_STOP_RECORDS:
        many = rec in ("eq-75", "eq-20")
        for s in SEEDS5 if many else SEEDS3:
            keep = (5, 50) if s == 42 or (many and s in SEEDS3) else ()
            J.append(dict(data=rec, seed=s, keep=keep))
    return J


def job_tag(j):
    return f"{j['data']}__seed{j['seed']}"


image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.7.1", "numpy==2.2.6", "scipy==1.15.3")
    .add_local_dir(str(INPUTS), remote_path="/inputs")
    .add_local_python_source("utils", "model_torch", "dasdip", "experiments")
)
app = modal.App("das-dip-early-stopping", image=image)


@app.function(gpu="H100", timeout=600, max_containers=1, scaledown_window=10)
def run_one(job):
    import numpy as np
    import torch

    from dasdip.train import run_job
    noisy = np.load(f"/inputs/{job['data']}.npy")
    r = run_job(noisy, job["seed"], keep_epochs=job["keep"], device=torch.device("cuda"))
    r["arrays"] = {e: a.astype(np.float16) for e, a in r["arrays"].items()}
    r["job"] = {k: v for k, v in job.items() if k != "keep"}
    r["gpu"] = torch.cuda.get_device_name(0)
    return r


@app.local_entrypoint()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    J = jobs()
    print(f"{len(J)} jobs, budget {BUDGET_S}s", flush=True)
    t0, n = time.time(), 0
    with open(OUT / "runs.jsonl", "a") as f:
        for r in run_one.map(J, order_outputs=True):
            n += 1
            arrays = r.pop("arrays")
            tag = job_tag(r["job"])
            if arrays:
                with open(OUT / f"{tag}.pkl", "wb") as fa:
                    pickle.dump(arrays, fa)
            f.write(json.dumps(r) + "\n")
            f.flush()
            el = time.time() - t0
            print(f"[{n}/{len(J)} {el:5.0f}s] {tag} run={r['seconds']:.1f}s ep50 removed="
                  f"{r['snaps'][50]['removed']:.3f}", flush=True)
            if el > BUDGET_S:
                print("BUDGET REACHED - stopping", flush=True)
                break
    print(f"done: {n} jobs in {time.time() - t0:.0f}s", flush=True)
