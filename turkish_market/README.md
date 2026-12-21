# Turkish Used-Car Market Benchmark

A reproducibility-oriented follow-up to the original CarDekho coursework by Beyza Tatlıdil and Tuana Atalay. This new experiment was run in December 2026 using the team's recovered June 2026 Turkish car-listing data. It does not reproduce the original external-validation experiment, and no CarDekho weights were transferred.

## Dataset and scope

- 385 records collected from Arabam.com on 4 June 2026; 31 brands, 37 districts.
- Target: listed asking price in Turkish lira (TRY), not verified transaction price.
- Features: brand, color, district, seller type, vehicle age and kilometres driven.
- Year is omitted because it duplicates age; free-text descriptions and listing URLs are excluded. The source workbook is not distributed because redistribution permission has not been verified.
- Workbook: `arabam_project_clean.xlsx`, worksheet `Clean_Data`. Keep the workbook locally in `turkish_market/data/` (ignored by Git).

## Experimental protocol

Fixed random seed 42, an 80/20 split (308 train, 77 test), five-fold CV on training only, and train-fitted one-hot encoding/scaling. The six benchmarks comprise a median baseline and five regression models. No test-set-based tuning was performed. The archived benchmark was executed using Python 3.12 and package versions listed in requirements.txt.

| Model | Test MAE (TRY) | Test RMSE (TRY) | Test R² |
|---|---:|---:|---:|
| Median baseline | 685,495 | 1,794,308 | -0.036 |
| Linear Regression | 460,495 | 1,632,290 | 0.142 |
| Decision Tree | 511,469 | 1,720,970 | 0.047 |
| Random Forest | 413,810 | 1,641,502 | 0.133 |
| XGBoost | 408,282 | 1,641,367 | 0.133 |
| LightGBM | 519,857 | 1,655,591 | 0.118 |

Rounded results; exact metrics and training-fold CV variability are provided in [benchmark_metrics.csv](results/benchmark_metrics.csv).

![Model comparison](results/benchmark_comparison.png)

## Reproduce

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r turkish_market/requirements.txt
python turkish_market/train.py --dataset turkish_market/data/arabam_project_clean.xlsx
```

Alternatively, run `turkish_market_benchmark.ipynb` in Jupyter with the same Python environment and local workbook. Install Jupyter separately if necessary.

## Limitations

A small, geographically concentrated listing dataset is not representative of all Turkish vehicles. Brand alone cannot capture vehicle trim, equipment, condition or accident history. The price range is highly skewed and the holdout metrics are sensitive to expensive listings. XGBoost minimizes holdout MAE, while Linear Regression has the highest holdout R²; overall accuracy is limited. Results should not be presented as evidence of reliable real-world pricing or cross-market generalization. The original external-validation code remains unrecovered.
