from dasdip.data import load_record
from dasdip.train import run_job
from dasdip.metrics import local_similarity_mean

noisy = load_record("eq-36") # (2000 time samples, 960 channels)
r = run_job(noisy, seed=42, keep_epochs=(50,), loss="mse") # or loss="huber"
den = r["arrays"][50]
print("energy removed:", r["snaps"][50]["removed"]) # ~0.22
print("local similarity:", local_similarity_mean(den, noisy - den)) # ~0.171 (Table 1)
