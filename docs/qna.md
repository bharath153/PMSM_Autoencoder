# PMSM Demagnetization Detection — Interview questions

## What does the implementation do?

Train an MLP autoencoder on healthy synthetic currents. Fit the scaler on training data and choose the reconstruction-error threshold using separate validation samples.

## How are results evaluated?

The final ROC-AUC and accuracy use unseen healthy and faulty test samples. The severity plot evaluates the fixed validation threshold on newly generated samples.

## What limits the conclusions?

The synthetic signatures are deliberately structured and use one rated operating point. Perfect test scores do not establish detection performance on measured motors.
