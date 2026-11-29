
# Week 1: Telemetry Data Ingestion and EDA

## 1. Project Overview

Predictive Maintenance System for Industrial Rotating Equipment.

Dataset: AI4I 2020 Predictive Maintenance Dataset.

## 2. Dataset Information

- Total records: 10,000
- Total columns: 14
- Missing values: 0
- Duplicate records: 0
- Machine failures: 339
- Normal records: 9,661

## 3. Data Ingestion

Implemented:
- CSV dataset loading
- Column validation
- Data quality checking
- Data quality report generation

## 4. Exploratory Data Analysis

Generated:
- Numerical statistical summary
- Machine failure distribution
- Sensor distribution plots
- Correlation heatmap

## 5. Failure Analysis

| Sensor | Normal | Failure |
|---|---:|---:|
| Air Temperature (K) | 299.97 | 300.89 |
| Process Temperature (K) | 310.00 | 310.29 |
| Rotational Speed (rpm) | 1540.26 | 1496.49 |
| Torque (Nm) | 39.63 | 50.17 |
| Tool Wear (min) | 106.69 | 143.78 |

## 6. Key Findings

- Failed machines have higher average torque.
- Failed machines have higher average tool wear.
- Failed machines have slightly lower average rotational speed.
- Machine failure records represent only 3.39% of the dataset.

## 7. Generated Outputs

- data_quality_report.txt
- numerical_summary.csv
- failure_distribution.png
- correlation_heatmap.png
- Sensor distribution plots
- Failure comparison plots

## 8. Week 1 Conclusion

Successfully completed dataset ingestion, validation,
exploratory analysis, visualization, and failure analysis.

Next: Feature Engineering and Anomaly Detection.
