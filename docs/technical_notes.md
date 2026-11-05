# Technical Notes — PMSM Demagnetization Autoencoder

## Purpose

This repository demonstrates reconstruction-error anomaly detection for partial PMSM demagnetization.

## Synthetic Signals

Healthy samples are balanced synthetic three-phase currents with added noise.

Fault samples introduce:
- current-magnitude reduction;
- harmonic distortion;
- varying demagnetization severity.

## Model

A scikit-learn `MLPRegressor` is trained as an autoencoder on healthy samples only.

Architecture:

```text
Input → 128 → 32 → 128 → Reconstruction
```

The anomaly score is mean squared reconstruction error.

## Thresholding

A ROC curve is built from healthy and fault reconstruction errors. The operating threshold is selected using Youden's J statistic.

## Limitations

The synthetic fault model makes healthy and fault classes relatively separable, so very high ROC-AUC or accuracy should not be interpreted as measured-machine performance.

Real validation would require inverter/motor current data over varying speed, load, temperature, sensor noise and fault severity.
