# Dementia Classification With and Without MRI

## Public Health Motivation

Alzheimer’s disease is the most common cause of dementia. Magnetic resonance imaging (MRI) can assist in diagnostic evaluation; however, access to imaging remains limited. This raises the practical question of how much MRI measurements improve dementia classification compared with clinical information alone.

This project compared machine learning models utilizing only clinical information with models incorporating three additional MRI-derived measurements.

## Results

Adding MRI helped some models and hurt others. Among the models trained with real and synthetic data, balanced accuracy rose for three of five algorithms and fell for two. With synthetic data added to training, MRI features improved held-out balanced accuracy for three of the five algorithms. The decision tree had the highestnbalanced accuracy at 93.3% with clinical and MRI features, compared with 90.2% using clinical features alone. Sensitivity was 93.8%. It correctly identified 15 of the 16 people with dementia and missed one. Specificity was 92.9%. It correctly classified 13 of the 14 people without dementia and incorrectly flagged one.

Clinical information alone supported dementia classification in this cohort, and adding MRI measurements did not consistently improve balanced accuracy. These findings motivate further study of whether models using clinical information alone could help flag people for further assessment when MRI access is limited.
![Model Performance Metric Comparison Table](outputs/comparison_table.png)
![Held-out balanced accuracy with 95% bootstrap intervals](outputs/figures/test_balanced_accuracy_intervals.png)

The figure shows held-out balanced accuracy with 95% bootstrap confidence intervals for each model trained on real and synthetic data.

## Approach 

The study used the last recorded visit for each of the 150 [OASIS-2](https://pmc.ncbi.nlm.nih.gov/articles/PMC2895005/) participants. The data were split into 120 for training and 30 for held-out testing, using stratification to keep the proportion of dementia cases similar in both groups.

Two predictor sets are compared:

* Clinical included age, years of education, socioeconomic status, Mini-Mental State Examination (MMSE) score, and sex.
* Clinical + MRI added estimated total intracranial volume (eTIV), normalized whole-brain volume (nWBV), and atlas scaling factor (ASF).

Logistic regression, radial-basis-function SVM, decision tree, random forest, and XGBoost were compared under two training conditions: real data only and real data augmented with synthetic examples. Model settings were selected using repeated stratified cross-validation within the training set. For augmented models, synthetic examples were generated separately within each training fold, and performance was assessed on real validation participants.

Final models were then fitted using the full training partition under their respective training conditions. All 20 models were evaluated on the same 30 real held-out participants. Balanced accuracy served as the primary metric; ROC AUC, sensitivity, specificity, precision, and F1 score were also reported.

[Finding] What happened to held-out balanced accuracy?
Use one comparison between matching models and explain what you saw.

[Takeaway] How much confidence should a reader place in that result?

[Write a one-line caption explaining what the dots and intervals show.]

## Limitations

The study used 120 training participants and 30 held-out participants from a single cohort. The small training sample creates a risk of overfitting, particularly for more flexible models, so the results should be interpreted cautiously. The models classified dementia status using information from the same visit. Predicting who will develop dementia later would require a longitudinal study design. Future work should repeat the comparison in a larger, independent cohort to assess whether adding MRI measurements improves balanced accuracy.

Python 3.12 or newer is required by the canonical XGBoost 3.4.0, SHAP 0.52.0,
and SDV 1.37.3 environment.

## Repository layout

```text
config/          YAML experiment and path configuration
data/            Local raw, cleaned, and processed data
outputs/         Generated metrics, tables, predictions, and figures 
report/          Quarto report source
src/             Cleaning, modeling, evaluation, validation, and explanation
tests/           Targeted unit and artifact-contract tests
```

