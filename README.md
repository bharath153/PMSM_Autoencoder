# PMSM Demagnetization Fault Detection — Autoencoder

> Reconstruction-error anomaly detection from synthetic three-phase current signatures

## Overview

This project demonstrates anomaly detection for partial demagnetization in a Permanent Magnet Synchronous Motor (PMSM).

The workflow:
- generates synthetic healthy and demagnetized three-phase current signatures;
- standardizes the flattened current vectors;
- trains an autoencoder **only on healthy samples**;
- uses reconstruction MSE as the anomaly score;
- selects a decision threshold from the ROC curve;
- evaluates detection probability as demagnetization severity increases.

## Autoencoder

The implementation uses scikit-learn's `MLPRegressor` as a feed-forward autoencoder:

```text
Input → 128 → 32 → 128 → Reconstruction
```

The 32-unit hidden layer acts as the bottleneck representation.

## Data Scope

All current signals are **synthetic and generated in code**. Healthy currents use balanced three-phase sinusoidal signals with noise; fault cases introduce magnitude reduction and harmonic distortion.

The project demonstrates the anomaly-detection methodology. It is not validated on dynamometer, inverter or vehicle measurements.

## Evaluation

![Synthetic current signatures](plots/fig1_current_signals.png)

[ROC curve](plots/fig3_roc_curve.png) · [Detection versus severity](plots/fig4_detection_vs_severity.png)

Saved outputs include:
- healthy vs. demagnetized current signatures;
- reconstruction-error distributions;
- ROC curve and threshold;
- detection probability vs. fault severity;
- ROC-AUC and accuracy in `metrics.json`.

Perfect or near-perfect scores should be interpreted in the context of the deliberately structured synthetic dataset.

## Run

```bash
git clone https://github.com/bharath153/PMSM_Autoencoder.git
cd PMSM_Autoencoder
pip install -r requirements.txt
python src/train_autoencoder.py
```

## Repository Structure

```text
PMSM_Autoencoder/
├── src/
│   └── train_autoencoder.py
├── plots/
├── docs/
├── metrics.json
├── requirements.txt
└── README.md
```

## Possible Extensions

- measured current data;
- varying speed/load operating points;
- inverter non-idealities and harmonics;
- domain-shift testing;
- comparison with one-class SVM or isolation forest;
- calibrated detection thresholds for deployment.
