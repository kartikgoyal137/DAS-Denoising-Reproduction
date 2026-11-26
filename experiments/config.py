"""Records, noise levels and seeds used in the report, shared by all experiment scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
INPUTS = RESULTS / "inputs"

SEEDS3 = (42, 43, 44)
SEEDS5 = (42, 43, 44, 45, 46)
LOSSES = ("mse", "huber")

# eq-36 and eq-68 are the paper's records; the other ten are new.
REAL = {"strong": ("eq-3", "eq-23", "eq-71", "eq-75"),
        "moderate": ("eq-10", "eq-20", "eq-32", "eq-36", "eq-68"),
        "weak": ("eq-1", "eq-44", "eq-62")}
NOISE_RECORD = "mic-105"

SNRS = (-5.0, 0.0, 5.0, 7.5, 10.0)
ACTIVITY = {"low": 2, "medium": 6, "high": 12}

EARLY_STOP_RECORDS = ("eq-75", "eq-20", "eq-36", "eq-68")


def synth_name(act, snr):
    return f"syn_{act}_{snr:+g}dB"


def job_tag(j):
    sel = f"__{j['select']}" if j.get("tag") == "sel" else ""
    return f"{j['data']}__{j['loss']}{sel}__seed{j['seed']}"
