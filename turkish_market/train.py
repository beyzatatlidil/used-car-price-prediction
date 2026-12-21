"""Independent Turkish-market benchmark (new analysis, not cross-market validation)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

HERE = Path(__file__).resolve().parent
SEED = 42
CAT = ["Brand", "Color", "District", "Seller_Type"]
NUM = ["Car_Age", "Kms_Driven"]
TARGET = "Selling_Price"


def make_models():
    models = {
        "Median baseline": DummyRegressor(strategy="median"),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=1),
        "XGBoost": XGBRegressor(n_estimators=200, learning_rate=.05, max_depth=6, random_state=SEED, n_jobs=1),
        "LightGBM": LGBMRegressor(n_estimators=200, learning_rate=.05, random_state=SEED, n_jobs=1, verbosity=-1),
    }
    for name, model in models.items():
        prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
            ("num", StandardScaler(), NUM),
        ])
        yield name, Pipeline([("preprocess", prep), ("regressor", model)])


def run(dataset, output):
    df = pd.read_excel(dataset, sheet_name="Clean_Data", engine="openpyxl")
    required = CAT + NUM + [TARGET]
    if df[required].isna().any().any():
        raise ValueError("Required features contain missing values.")
    if (df[TARGET] <= 0).any():
        raise ValueError("Expected positive listing prices.")
    if "Listing_URL" in df and df["Listing_URL"].duplicated().any():
        raise ValueError("Duplicate listings detected.")
    X, y = df[CAT + NUM], df[TARGET].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=SEED)
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, estimator in make_models():
        # Cross-validation is performed on training data only; preprocessing fits within each fold.
        scores = cross_validate(estimator, X_train, y_train, cv=cv, scoring={"r2": "r2", "mae": "neg_mean_absolute_error"}, error_score="raise")
        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_test)
        rows.append({
            "model": name,
            "test_mae_tl": mean_absolute_error(y_test, pred),
            "test_rmse_tl": np.sqrt(mean_squared_error(y_test, pred)),
            "test_r2": r2_score(y_test, pred),
            "train_cv_r2_mean": np.mean(scores["test_r2"]),
            "train_cv_r2_std": np.std(scores["test_r2"]),
            "train_cv_mae_tl": -np.mean(scores["test_mae"]),
        })
    results = pd.DataFrame(rows)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "benchmark_metrics.csv", index=False, float_format="%.6f")
    summary = {"rows": len(df), "train_rows": len(X_train), "test_rows": len(X_test), "seed": SEED, "features": CAT + NUM, "target": TARGET, "target_unit": "TRY (asking price)", "cv_folds": 5, "cv_scope": "training subset only"}
    (output / "protocol.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    colors = ["#94a3b8"] + ["#2879a8"] * 5
    axes[0].barh(results.model, results.test_mae_tl / 1000, color=colors)
    axes[0].set_xlabel("Test MAE (thousand TRY; lower is better)")
    axes[1].barh(results.model, results.test_r2, color=colors)
    axes[1].axvline(0, color="#555555", linewidth=.8)
    axes[1].set_xlabel("Test R² (higher is better)")
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Turkish used-car listing prices | fixed 80/20 holdout")
    fig.savefig(output / "benchmark_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(results.to_string(index=False))
    print(json.dumps(summary))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, default=HERE / "results")
    args = p.parse_args()
    run(args.dataset, args.output)
