"""PyTorch implementation of the attention-based DIP workflow for DAS denoising.

Modules
-------
data       load FORGE records (downloads missing ones on demand)
pipeline   patching, kurtosis / random patch selection, prediction, unpatching
train      one training run with snapshots at several epochs
metrics    local similarity (Chen & Fomel 2015)
synthetic  synthetic arrivals added to real event-free DAS noise
"""
