# PMSM Demagnetization Detection

Train an MLP autoencoder on healthy synthetic currents. Fit the scaler on training data and choose the reconstruction-error threshold using separate validation samples.

## Evaluation

The final ROC-AUC and accuracy use unseen healthy and faulty test samples. The severity plot evaluates the fixed validation threshold on newly generated samples.

## Scope

The synthetic signatures are deliberately structured and use one rated operating point. Perfect test scores do not establish detection performance on measured motors.

## Saved results

The script writes [metrics.json](metrics.json) and figures in [plots](plots/).

| Metric | Value |
|---|---|
| test_ROC_AUC | 1.0 |
| test_accuracy | 1.0 |
| validation_threshold | 16.43874227 |
| test_samples_per_class | 100 |

[Figure 1](plots/fig1_current_signals.png) · [Figure 2](plots/fig2_anomaly_scores.png) · [Figure 3](plots/fig3_roc_curve.png) · [Figure 4](plots/fig4_detection_vs_severity.png)

## Run

~~~bash
python -m pip install -r requirements.txt
python src/train_autoencoder.py
~~~

Run from the repository root. Results use fixed random seeds. Numerical results can vary across library versions.

## Notes

[Technical notes](docs/technical_notes.md) · [Interview questions](docs/qna.md)
