# Well-free post-stack impedance inversion

**How synthetic training diversity affects well-free post-stack impedance inversion under wavelet and noise shifts**

Aladdin Zahir Nasibov and Hafiz Ismayil Shakarov · Azerbaijan State Oil and Industry University

This repository accompanies a research manuscript. It compares synthetic training populations and examines the relation between seismic reconstruction and impedance accuracy. The target is band-pass-filtered log acoustic impedance. Performance on field data describes seismic fit and continuity. There are no tied well logs with which to verify field impedance.

## Start here

The [esin](esin/) directory contains the manuscript analysis and selected numerical results. The numbered Python files at the repository root document the earlier development workflow. Some of those files automatically choose a different model when a requested checkpoint is missing. Use the versioned analysis for the reported results.

In a Python 3.12 environment, run the following commands from the repository root.

```bash
python -m pip install -r esin/requirements.txt
python esin/verify.py
python esin/plot.py
```

The public checks need no field files or trained weights. They read numerical results, recalculate descriptive statistics and paired bootstrap intervals, and draw Figures 2, 3 and 4 in `esin/build/`. They do not run the inversion network. The [analysis notes](esin/README.md) describe which results require additional inputs.

## Experiments

| Experiment | Question | Evidence |
| --- | --- | --- |
| A · Matched training | How does broadening the generator affect a temporal convolutional network (TCN)? | Two synthetic training populations with 800 profiles and 250 updates each. A separate series varies profile count and update count together. |
| B · Fixed joint TCN | When do classical estimates outperform the trained network? | The joint TCN used synthetic labels and reconstruction on unlabelled field traces. Tests include 300 new profiles, changed geology and combined shifts in thickness, phase and noise. |
| C · Compact network | How do phase variation and reconstruction affect a second architecture? | Seven settings across three initialisations. Adaptation uses 400 documented field windows. |

The architectures and training schedules differ across experiments. Scores across A and B cannot isolate the effect of the reconstruction term. Experiment C uses separate compact networks. The full-schedule supervised-only model from legacy script 07 is outside the reported fixed-model test.

## Data and reuse

The four seismic lines remain the property of SOCAR. The manuscript uses illustrated sections with permission. The public files omit the underlying field records, field plots, field window indices, derived sections, wavelet array, model weights and training arrays. Access to restricted materials is subject to the data owner's approval.

For scientific questions, contact Aladdin Zahir Nasibov at aladdin.nasibov.za@asoiu.edu.az. Please refer to the exact commit used in any replication report.
