# Dementia Classification With and Without MRI-Derived Features

This portfolio project uses the OASIS-2 longitudinal dataset and transforms repeated visit-level records into a subject-level dataset, where each row represents one patient at their selected visit. 



The project evaluates whether MRI-derived features improve contemporaneous dementia classification beyond a compact set of clinical variables.

Two predictor sets are compared:

- `clinical`: age, raw years of education, socioeconomic status, MMSE, and sex;
- `clinical_imaging`: the clinical predictors + 	Estimated total intracranial volume (eTIV), Normalized whole-brain volume (nWBV), and Atlas scaling factor (ASF).

Five classification algorithms are evaluated across both feature sets: logistic regression, radial SVM, decision tree, random forest, and XGBoost. Balanced accuracy is used as the primary evaluation metric, with ROC-AUC, sensitivity, specificity, precision, and F1-score reported as secondary metrics.

## Main finding

## Study design

## Repository Layout

## Reproduce the pipeline

## Interpretation limits

Subjects have different lengths of follow-up, so “latest” does not represent the same disease time for everyone.
Subjects who remain in the study longer may differ from those who leave earlier.
Later visits may make dementia easier to classify because impairment is more pronounced.
It cannot support an early-detection claim.
It discards the longitudinal information between visits.

