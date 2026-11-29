# Week 2 Report: Feature Engineering and Predictive Modeling

## 1. Objective

Prepare the AI4I 2020 Predictive Maintenance Dataset for machine learning, engineer useful sensor features, investigate anomalies, and compare supervised and unsupervised predictive models.

## 2. Data Preprocessing

- Input dataset: AI4I 2020 Predictive Maintenance Dataset
- Total observations: 10,000
- Sensor measurements: 5
- Target variable: `Machine failure`
- Removed identifiers and failure-mode columns to prevent data leakage.
- Applied one-hot encoding to the machine Type category in the processed dataset.

## 3. Feature Engineering

Created two additional features:

1. Temperature difference = Process temperature - Air temperature
2. Mechanical power = Torque × Angular velocity

The final processed dataset contains 10 features and one target column.

## 4. Outlier Analysis

Applied the Interquartile Range (IQR) method.

| Feature | Outliers |
|---|---:|
| Air temperature | 0 |
| Process temperature | 0 |
| Rotational speed | 418 |
| Torque | 69 |
| Tool wear | 0 |
| Temperature difference | 0 |
| Mechanical power | 60 |

Outliers were retained because unusual sensor values may represent meaningful machine operating conditions.

## 5. Isolation Forest

Isolation Forest was trained using normal training observations.

The model was tuned using validation F1-score.

Best configuration:
- Estimators: 400
- Max samples: 0.8
- Max features: 0.8
- Validation F1-score: 0.4065

Test performance:
- Precision: 0.46
- Recall: 0.26
- F1-score: approximately 0.34
- Accuracy: 0.96

## 6. Random Forest Classifier

A supervised Random Forest classifier was trained to predict machine failures.

Configuration:
- Estimators: 400
- Class weighting: balanced_subsample
- Minimum samples per leaf: 2
- Random state: 42
- Threshold selection metric: F1-score

The classification threshold was selected using validation data.

Selected threshold: 0.38534246

### Test Results

| Metric | Result |
|---|---:|
| Precision | 0.84 |
| Recall | 0.75 |
| F1-score | 0.7907 |
| Accuracy | 0.99 |

Confusion matrix:

```text
[[1922   10]
 [  17   51]]
```

The Random Forest model performed better than Isolation Forest on the held-out test dataset.

## 7. Feature Importance

The most influential features were:

1. Torque
2. Mechanical power
3. Rotational speed
4. Tool wear
5. Temperature difference
6. Air temperature
7. Process temperature

Feature importance represents the model's use of these features, not a causal relationship with machine failure.

## 8. Model Selection

Random Forest was selected as the primary machine failure prediction model because it achieved a higher test F1-score and a better balance between precision and recall.

Isolation Forest is retained as a secondary unsupervised anomaly detection experiment.

## 9. Limitations

- AI4I 2020 is a synthetic dataset.
- The dataset does not provide actual chronological machine telemetry.
- Evaluation used a stratified random split rather than chronological validation.
- External industrial data validation has not been performed.
- Feature importance does not establish causation.
- Real-world deployment readiness has not yet been demonstrated.

## 10. Week 2 Conclusion

Week 2 successfully completed data preprocessing, feature engineering, outlier analysis, anomaly detection, supervised classification, model comparison, and feature importance analysis.

The trained Random Forest model will be used as the primary model for the predictive maintenance API in Week 3.
