# Used Car Price Prediction

A comparative and explainable machine learning project for predicting used-car selling prices from structured vehicle attributes.

**Authors:** Beyza Tatlıdil and Tuana Atalay  
**Institution:** İzmir Katip Çelebi University — Computer Engineering  
**Project:** Machine Learning coursework, May 2026

## Quick Navigation

| Resource | Description |
|---|---|
| [Machine Learning Notebook](car_price.ipynb) | Original modelling and evaluation workflow |
| [Model Results](results/model_results.csv) | Archived regression performance metrics |
| [Dataset Instructions](data/README.md) | Dataset acquisition and setup |
| [Turkish Market Benchmark](turkish_market/README.md) | Independent follow-up study on Turkish vehicle listings |
| [Reproducibility](#reproduce-the-workflow) | Installation and execution instructions |

## Overview

- Exploratory data analysis of the 301-record CarDekho dataset
- Duplicate removal, categorical encoding, car-age feature engineering and an 80/20 train/test split
- Five regressors: Linear Regression, Decision Tree, Random Forest, XGBoost and LightGBM
- Evaluation with MAE, MSE, RMSE and R²; five-fold cross-validation for ensemble models
- Model interpretation using feature importance, SHAP and LIME

## Archived notebook results

These numbers were recovered from the original notebook's saved output, not produced by a new training run.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 2.507 | 3.825 | 0.432 |
| Decision Tree | 1.333 | 2.978 | 0.656 |
| Random Forest | 1.396 | 3.374 | 0.558 |
| **XGBoost** | **0.970** | **2.089** | **0.831** |
| LightGBM | 1.425 | 2.853 | 0.684 |

![Archived model performance comparison](results/figures/model_performance.png)

![Archived actual versus predicted prices](results/figures/actual_vs_predicted.png)

## Reproduce the workflow

1. Obtain the original `car data.csv` file and put it in `data/` (see [dataset instructions](data/README.md)).
2. From the repository root, create an environment and install dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   jupyter notebook car_price.ipynb
   ```

3. Run the notebook cells in order.

## Repository contents

- `car_price.ipynb` — original notebook source adapted for local data loading; saved outputs cleared
- `results/model_results.csv` — archived metrics
- `results/figures/` — figures recovered from saved notebook outputs
- `requirements.txt` — dependency list

## Interpretation of Results

- MAE represents the average absolute prediction error in the dataset's target units.
- RMSE penalizes larger prediction errors more heavily than MAE.
- R² measures how much of the observed target variance is explained by the model.
- XGBoost achieved the strongest performance among the five models in the archived evaluation.
- Results from the original dataset and the Turkish market benchmark should not be compared directly without accounting for differences in data sources, target units, and preprocessing.

## Reproducibility and limitations

- The dataset and exact historical package versions are not included. A fresh end-to-end execution has not yet been verified.
- The notebook preserves the historical preprocessing and modelling code, including separate train/test dummy encoding and a union of their columns. A future revision should fit feature transformations exclusively on training folds in a scikit-learn pipeline.
- The available written report disagrees with the notebook on model labels in the results table. This repository reports the notebook's saved values, pending verification against the original CSV and final code.
- The limited dataset size means these benchmark results should not be interpreted as reliable present-market pricing.


## Turkish Used-Car Market Benchmark

An independent follow-up study using 385 real-world vehicle listings collected from the Turkish automotive market.

- 31 vehicle brands and 37 districts
- Five regression algorithms
- 80/20 train-test split
- Five-fold cross-validation
- Leakage-aware preprocessing pipelines
- Comparative evaluation and performance visualization

[Explore the Turkish Market Benchmark](turkish_market/README.md)

![Model Comparison](turkish_market/results/benchmark_comparison.png)

