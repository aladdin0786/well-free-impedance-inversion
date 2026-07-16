# Well-Free Post-Stack Acoustic Impedance Inversion

A reproducible Python workflow for well-free post-stack relative acoustic impedance inversion using domain-randomized supervised learning.

The workflow trains a one-dimensional temporal convolutional network on synthetic seismic traces with known band-limited impedance labels. It also evaluates the value and limitations of a self-supervised physics-reconstruction loss when no well logs, checkshots, interpreted horizons, velocity model, or low-frequency impedance model are available.

This repository accompanies the manuscript:

> **Well-free post-stack acoustic impedance inversion by domain-randomized supervised learning, and the limits of a physics-reconstruction loss**

## Overview

Most supervised deep-learning methods for seismic impedance inversion require well-log impedance labels. This workflow addresses the fully well-free case by replacing well labels with a domain-randomized synthetic training population.

The synthetic models include variations in:

- layer thickness;
- reflectivity contrast;
- compaction trend;
- wavelet frequency;
- wavelet phase;
- seismic noise.

The primary model is trained only on synthetic seismic–impedance pairs. A separate physics-guided model adds a reconstruction loss on unlabelled field traces and is evaluated through controlled ablation experiments.

The recoverable target is **relative, band-limited log-impedance**. Absolute impedance and its low-frequency trend cannot be recovered without external information such as well logs, checkshots, migration velocities, or a low-frequency model.

## Main findings

The workflow was designed to test four main questions:

1. Can a neural network trained only on synthetic data invert well-free field seismic data?
2. How does the network compare with conventional well-free inversion methods?
3. Under which geological, wavelet, and noise conditions does the learned prior generalize or fail?
4. Does a physics-reconstruction loss improve impedance accuracy when no well-based constraint is available?

The experiments show that:

- domain-randomized supervised learning outperforms the tested well-free classical baselines on held-out synthetic data;
- a physics-only network does not recover impedance reliably from trace reconstruction alone;
- under the tested well-free and band-limited conditions, adding reconstruction loss improves trace fit but does not improve impedance fidelity;
- the trained model is robust to substantial frequency mismatch, noise, amplitude gain, reflectivity contrast, and compaction variation;
- performance degrades for sub-resolution beds, non-blocky fractal geology, and large wavelet-phase errors;
- the output must be interpreted as relative band-limited impedance rather than absolute acoustic impedance.

## Repository structure

```text
well-free-impedance-inversion/
│
├── README.md
├── LICENSE
├── requirements.txt
├── CITATION.cff
├── .gitignore
│
├── scripts/
│   ├── 00_data_diagnostics.py
│   ├── 01_make_synthetic_training_data.py
│   ├── 02_train_inversion.py
│   ├── 03_apply_to_field.py
│   ├── 04_benchmark_synthetic.py
│   ├── 05_ablation_reconstruction_loss.py
│   ├── 06_recon_weight_sweep.py
│   ├── 07_train_supervised_only.py
│   ├── 08_stress_tests.py
│   ├── 09_extra_baselines.py
│   ├── 10_uncertainty.py
│   └── inv_common.py
│
├── data/
│   ├── synthetic/
│   └── README.md
│
├── models/
│
├── results/
│   ├── metrics/
│   └── figures/
│
└── configs/
```

## Script descriptions

| Script | Purpose |
|---|---|
| `00_data_diagnostics.py` | Examines SEG-Y geometry, sample interval, amplitude spectrum, bandwidth, and the possible presence of velocity information. |
| `01_make_synthetic_training_data.py` | Generates domain-randomized impedance profiles, forward-modelled seismic traces, field-matched wavelets, and band-limited training labels. |
| `02_train_inversion.py` | Trains the reconstruction-augmented physics-guided model using synthetic supervised loss and optional field reconstruction and lateral-smoothness terms. |
| `03_apply_to_field.py` | Applies the trained model to full field traces and calculates reconstruction consistency and lateral coherence. |
| `04_benchmark_synthetic.py` | Compares the CNN with recursive and Wiener inversion and evaluates noise robustness and the low-frequency null space. |
| `05_ablation_reconstruction_loss.py` | Compares supervised-only and reconstruction-augmented models on a domain-shifted synthetic target with known impedance. |
| `06_recon_weight_sweep.py` | Measures the trade-off between target-domain impedance accuracy and field-trace reconstruction as the reconstruction-loss weight increases. |
| `07_train_supervised_only.py` | Trains the primary and recommended supervised-only inversion model. |
| `08_stress_tests.py` | Tests generalization under wavelet-phase error, frequency mismatch, noise, gain, layer-thickness changes, contrast variation, compaction variation, and fractal geology. |
| `09_extra_baselines.py` | Adds coloured inversion, sparse-spike inversion, a physics-only CNN, and the physics-guided CNN to the benchmark. |
| `10_uncertainty.py` | Performs bootstrap confidence-interval analysis and repeated-seed training experiments. |
| `inv_common.py` | Contains the shared TCN architecture, normalization, differentiable forward model, random-seed control, device selection, and SEG-Y reading functions. |

## Requirements

The workflow requires Python 3.10 or later.

Main dependencies include:

- NumPy;
- SciPy;
- scikit-learn;
- Matplotlib;
- PyTorch;
- segyio, when compatible with the input SEG-Y files.

A custom tolerant binary SEG-Y reader is included for files with non-standard headers or sample formats.

Install the required packages with:

```bash
pip install -r requirements.txt
```

A CUDA-compatible GPU is optional. The code automatically uses a GPU when available and otherwise runs on the CPU.

## Data

### Synthetic data

The released synthetic data include:

- synthetic seismic traces;
- full log-impedance profiles;
- band-limited log-impedance labels;
- estimated wavelet;
- sampling interval;
- normalization statistics;
- generation configuration.

Place the released synthetic archive at:

```text
outputs_inv/synthetic_train.npz
```

Alternatively, regenerate it by running:

```bash
python scripts/01_make_synthetic_training_data.py
```

### Field seismic data

The four field SEG-Y lines used in the manuscript are proprietary and are not included in this repository.

The scripts expect the following filenames by default:

```text
my_data_1.sgy
my_data_2.sgy
my_data_3.sgy
my_data_4.sgy
```

Users with access to the original files should place them in the project root or update the `SEGY_FILES` paths in the relevant scripts.

The synthetic benchmarks, stress tests, and most quantitative results can be reproduced from the released synthetic data, configurations, and model weights without access to the proprietary SEG-Y files.

## Workflow

### 1. Diagnose the field data

```bash
python scripts/00_data_diagnostics.py
```

This step reports:

- SEG-Y geometry and header reliability;
- sample interval;
- dominant frequency and usable bandwidth;
- possible line intersections;
- possible velocity information;
- whether the inversion target should remain relative and band-limited.

Outputs are written to:

```text
outputs_diag/
```

### 2. Generate synthetic training data

```bash
python scripts/01_make_synthetic_training_data.py
```

Main output:

```text
outputs_inv/synthetic_train.npz
```

This script requires access to the field data when the synthetic wavelet is estimated directly from the measured field amplitude spectrum.

Users reproducing the published synthetic experiments may instead use the released `synthetic_train.npz` archive.

### 3. Train the primary supervised-only model

```bash
python scripts/07_train_supervised_only.py
```

Main output:

```text
outputs_inv/inversion_model_supervised.pt
```

This is the primary model used for the recommended impedance product.

### 4. Apply the model to field data

```bash
python scripts/03_apply_to_field.py
```

This step generates:

- relative band-limited impedance sections;
- reconstructed seismic sections;
- reconstruction residuals;
- lateral-coherence metrics;
- cross-line consistency figures.

Field results are consistency measures rather than independent measures of impedance accuracy because no well-log ground truth is available.

### 5. Run the primary synthetic benchmark

```bash
python scripts/04_benchmark_synthetic.py
```

This benchmark evaluates:

- Pearson correlation coefficient;
- coefficient of determination;
- mean-squared error;
- recursive inversion;
- Wiener inversion;
- noise robustness;
- the low-frequency null space.

### 6. Train the reconstruction-augmented model

```bash
python scripts/02_train_inversion.py
```

Main output:

```text
outputs_inv/inversion_model.pt
```

This model is retained for comparison and ablation. It is not the recommended primary impedance model.

### 7. Run the reconstruction-loss ablation

```bash
python scripts/05_ablation_reconstruction_loss.py
```

This experiment compares supervised-only and reconstruction-augmented models on a shifted synthetic target whose true impedance is known.

### 8. Sweep the reconstruction-loss weight

```bash
python scripts/06_recon_weight_sweep.py
```

This experiment measures how increasing reconstruction weight affects:

- ground-truthed impedance accuracy;
- field-trace reconstruction consistency.

### 9. Run the generalization stress tests

```bash
python scripts/08_stress_tests.py
```

The tested factors include:

- wavelet phase from 0° to 180°;
- polarity reversal;
- dominant-frequency mismatch;
- signal-to-noise ratio;
- amplitude gain;
- layer thickness;
- reflectivity contrast;
- compaction gradient;
- blocky versus fractal geology.

### 10. Run the extended baseline comparison

```bash
python scripts/09_extra_baselines.py
```

This adds:

- coloured inversion;
- sparse-spike inversion;
- physics-only CNN;
- physics-guided CNN;
- supervised-only CNN.

### 11. Run uncertainty and repeatability analysis

```bash
python scripts/10_uncertainty.py
```

This script performs:

- bootstrap resampling;
- paired confidence intervals;
- repeated training with different random seeds;
- supervised versus physics-guided seed comparisons.

## Recommended execution order

For the primary supervised workflow:

```text
00 → 01 → 07 → 03 → 04 → 08 → 09 → 10
```

For the reconstruction-loss experiments:

```text
00 → 01 → 02 → 05 → 06 → 09 → 10
```

When the released synthetic data and trained models are used, the data-generation and training stages may be skipped.

## Output directories

The scripts create two main output directories:

```text
outputs_diag/
outputs_inv/
```

Typical outputs include:

- model checkpoints;
- JSON configuration files;
- CSV metric tables;
- synthetic-data archives;
- field inversion sections;
- benchmark figures;
- ablation figures;
- stress-test figures;
- bootstrap and seed-variability results.

## Reproducibility

Random seeds are fixed for Python, NumPy, and PyTorch. The PyTorch deterministic mode is enabled where applicable.

The repository includes:

- source code;
- synthetic training data;
- model configurations;
- trained model weights;
- quantitative metric files;
- figures generated from the released data.

Small numerical differences may occur across operating systems, PyTorch versions, CPU and GPU implementations, and hardware configurations.

## Scientific limitations

The workflow has several important limitations:

1. The predicted quantity is relative, band-limited log-impedance.
2. Absolute impedance requires an external low-frequency model.
3. The synthetic prior represents broadly blocky deep-clastic geology and is not a site-specific geological model.
4. The model may underperform conventional inversion for sub-resolution beds or strongly non-blocky geology.
5. Approximate wavelet phase and polarity must be established before field application.
6. Field reconstruction consistency does not prove unique or correct impedance.
7. The field application has no independent well-log validation.
8. The one-dimensional model does not learn explicit lateral structural relationships.

These limitations should be considered when transferring the workflow to other geological settings.

## Citation

When using this repository, please cite the accompanying manuscript and dataset:

```bibtex
@article{nasibov_well_free_inversion_2026,
  title   = {Well-free post-stack acoustic impedance inversion by domain-randomized supervised learning, and the limits of a physics-reconstruction loss},
  author  = {Nasibov, Aladdin Zahir and Shakarov, Hafiz Ismayil},
  journal = {Geophysical Prospecting},
  year    = {2026},
  note    = {Manuscript submitted}
}
```

Dataset citation:

```bibtex
@dataset{nasibov_well_free_dataset_2026,
  author    = {Nasibov, Aladdin Zahir and Shakarov, Hafiz Ismayil},
  title     = {Well-free post-stack acoustic impedance inversion: code, synthetic data and trained models},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {TO BE ADDED}
}
```

Replace the DOI and publication details after the repository has been archived and the manuscript status is updated.

## Data availability

The source code, synthetic data, trained models, configuration files, quantitative metrics, and manuscript figures are publicly available in this repository and its associated archival release.

The original field SEG-Y data are not publicly available because they are subject to third-party restrictions.

## License

Add the selected open-source license to the `LICENSE` file.

For scientific code, a permissive license such as the MIT License or BSD 3-Clause License is generally appropriate.

## Authors

**Aladdin Zahir Nasibov**  
Azerbaijan State Oil and Industry University  
Email: aladdin.nasibov.za@asoiu.edu.az

**Hafiz Ismayil Shakarov**  
Azerbaijan State Oil and Industry University  
Email: hafiz.shakarov@asoiu.edu.az

## Acknowledgements

The authors thank the Azerbaijan State Oil and Industry University for providing the field seismic data and institutional support.

Artificial-intelligence tools were used to assist with code implementation, English-language editing, and manuscript formatting. All scientific decisions, data interpretation, validation, and conclusions remain the responsibility of the authors.
