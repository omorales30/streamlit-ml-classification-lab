# Comparing classification models

Run the synthetic demo and compare logistic regression, SVM, random forest and gradient boosting. Cross-validation scores are estimated using only training folds. The model selected by training cross-validation is used for the displayed confusion matrix; all model metrics use the held-out partition.

## Architecture

Streamlit collects configuration and numeric data. A scikit-learn pipeline fits scaling independently in every cross-validation fold and on training data before held-out evaluation. Plotly renders ROC and precision-recall curves. Near-duplicates, related records and repeated experiments can still cause optimistic conclusions.

## Exercise

Change one setting, predict what may change, rerun the demonstration, and record your observations. Do not infer real-world performance from synthetic data.
