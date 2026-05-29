# healthcare-ai-bias-audit

![GitHub license](https://img.shields.io/github/license/ChapaMchivi/healthcare-ai-bias-audit)
![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Fairlearn](https://img.shields.io/badge/fairlearn-v0.7.0-brightgreen)

## Project Overview
This repository contains an automated auditing pipeline designed to evaluate AI-driven healthcare triage models for systematic bias. By leveraging fairness metrics like **Demographic Parity** and **Equalized Odds**, this project quantifies performance disparities across patient cohorts, including race and insurance status.

## Bias Assessment Findings
Our audit across five healthcare datasets revealed systematic performance gaps:
- **Disparity Detection**: We identified significant variation in `Selection_Rate` and `True_Positive_Rate` across demographic groups.
- **Root Cause Indicators**: Discrepancies in `False_Positive_Rate` suggest that the models may be exhibiting differential error rates that could lead to undertriage or overtriage for vulnerable populations.
- **Intersectional Impact**: Performance variance was observed not only by race but also by insurance status, highlighting the need for intersectional bias auditing in clinical AI.

## Pipeline Components
- `notebooks/fairness_metrics_audit.ipynb`: Master execution loop for stratification and metric calculation.
- `src/utils.py`: Custom plotting functions for visualizing `MetricFrame` results.
- `images/`: Persistent repository of generated fairness disparity profiles.

## Methodology
The pipeline uses the `fairlearn` library to calculate:
1. **Selection Rates**: Identifying allocation bias.
2. **Equalized Odds**: Comparing error consistency across cohorts.
3. **Stratified Accuracy**: Evaluating the model's reliability across protected attributes.

## Tags
#healthcare-ai #fairness-audit #algorithmic-bias #fairlearn #clinical-ai #responsible-ai