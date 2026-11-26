# Denoising DAS borehole data with a deep image prior

Kartik Goyal and Arya Talera

We reproduce and extend Cui, Waheed and Chen, *Unsupervised Deep Learning for DAS-VSP Denoising Using Attention-Based Deep Image Prior* (IEEE TGRS 63, 5904914, 2025) on more data, and test two ablations: Huber loss instead of MSE, and random instead of kurtosis-based patch selection.

---

## Setup

Python 3.10 or newer. A CUDA GPU is recommended; everything also runs on CPU, only slower.

```bash
cd Unsupervised-DAS-Denoising
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The two records used in the paper (`eq-36`, `eq-68`) are in `data/`. The other FORGE records come from the public archive [chenyk1990/dasdenoising-dataonly](https://github.com/chenyk1990/dasdenoising-dataonly). They are downloaded to `data_ext/` automatically the first time they are needed.

All commands below are run from the `Unsupervised-DAS-Denoising/` folder.

## Demo

Train one model (Huber loss, one seed, 50 epochs) on one record and plot the noisy input, the denoised output and the removed part side by side. About 40 s on a laptop GPU.

```bash
python demo/demo.py                         # eq-36, seed 42 -> demo/demo_eq-36.png
python demo/demo.py --ls                    # also print local similarity (lower is better)
python demo/demo.py --record eq-75 --seed 43   # any FORGE record, any seed
```

It prints the number of patches kept by the kurtosis filter, the training loss and the share of energy removed. On `eq-36` it gives 23% removed and LS 0.171, as in Table 1 of the report.

## Run

### 1. Quick check: denoise one record (about 1 minute on a laptop GPU) : 

```
python test.py
```

### 2. Rebuild the tables and figures from the saved results

`results/` contains the outputs of every training run in the report, so the numbers and figures can be checked without training anything:

```bash
python paper/make_figures.py                  # all generated figures -> paper/figures/
```

### 3. Re-run the experiments from scratch

I ran these files on cloud GPU. You should run these according to your own setup.

```bash
python -m experiments.prepare_inputs          # write the 13 records to results/inputs/
modal run -m experiments.run_experiments      # 182 runs -> results/final/  (Sections 3, 4, 5)
python -m experiments.analyze_experiments
```

## Repository layout

```
Unsupervised-DAS-Denoising/
├── dasdip/                  our PyTorch implementation of the workflow
│   ├── data.py              load FORGE records (auto-download)
│   ├── pipeline.py          patching, kurtosis / random selection, prediction, unpatching
│   ├── train.py             one training run (MSE or Huber), scores at several epochs
│   ├── metrics.py           local similarity (GPU implementation)
│   └── synthetic.py         synthetic arrivals on real DAS noise
├── experiments/             scripts that produce the results in the report
│   ├── config.py            records, SNRs, activity levels, seeds
│   ├── prepare_inputs.py
│   ├── run_experiments.py
│   └── run_early_stopping.py
├── paper/                   report.tex, report.pdf, make_figures.py, figures/
├── results/                 saved outputs of every run in the report
│   ├── inputs/              the 13 records as .npy
│   ├── final/               main experiments: runs.jsonl, ls.json, summary.md, saved outputs (.pkl)
│   ├── early_stopping/
│   └── ls_calibration/
├── data/                    eq-36, eq-68 (the paper's records)
├── data_ext/                other FORGE records (downloaded on demand)
│
│   original code from the authors' repository (unchanged):
├── model_torch.py           the attention DIP network (PyTorch)
├── utils.py                 patching, kurtosis, local similarity, colour map
└── USL_DIP_FORGE_EQ36_*_Torch.ipynb  their training / prediction notebooks (PyTorch)
```

Our code reuses the authors' network (`model_torch.DIPAutoencoder1D`) and helpers (`utils.py`) directly, so the architecture and patching are the same as in their release.

**Settings.** 24×24 patches with step 6, 20% of patches dropped by kurtosis, Adam with learning rate 0.001, 50 epochs, batch size 1024, record normalised by its standard deviation. Records are arranged as (time, channel). The Huber version uses `SmoothL1Loss(beta=1)` and is otherwise identical.

## Reference

```bibtex
@article{cui2025unsupervised,
  title   = {Unsupervised Deep Learning for DAS-VSP Denoising Using Attention-Based Deep Image Prior},
  author  = {Cui, Yang and Waheed, Umair Bin and Chen, Yangkang},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  volume  = {63},
  pages   = {5904914},
  year    = {2025}
}
```

The authors' original code is at [cuiyang512/Unsupervised-DAS-Denoising](https://github.com/cuiyang512/Unsupervised-DAS-Denoising) (MIT licence, see `LICENSE`).
