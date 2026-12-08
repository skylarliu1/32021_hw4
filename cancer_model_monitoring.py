"""
HW4 - Predict TARGET_deathRate on cancer_reg.csv and monitor the model with Evidently.

Steps
1. Load and clean data, train/test split (80/20).
2. Train a regression model and evaluate it on the untouched test set.
3. Build three perturbed copies of the test set:
     Instance 1: A          (medIncome - 40,000)
     Instance 2: A + B      (+ povertyPercent + 20)
     Instance 3: A + B + C  (+ AvgHouseholdSize + 2)
4. For each instance: re-score the model (RMSE / MAE / R2) and run an Evidently
   report (DataDriftPreset + RegressionPreset) that compares it against the
   reference data (training set + model predictions) to detect input drift,
   prediction (output) drift and the drop in quality.

HTML reports are written to ./reports/.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evidently import DataDefinition, Dataset, Regression, Report
from evidently.presets import DataDriftPreset, RegressionPreset

warnings.filterwarnings("ignore")  # silence sklearn/Evidently R2 chatter
RANDOM_STATE = 42
TARGET = "TARGET_deathRate"
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 1. data
df = pd.read_csv("cancer_reg.csv", encoding="latin-1")

# Geography is an ID (county name); binnedInc is just a bucketed copy of
# medIncome (and would silently disagree with it after change A).
df = df.drop(columns=["Geography", "binnedInc"])

# PctSomeCol18_24 is ~75% missing -> drop. Remaining gaps are median-imputed
# inside the pipeline (fit on training data only, so no leakage).
df = df.drop(columns=["PctSomeCol18_24"])

X = df.drop(columns=[TARGET])
y = df[TARGET]
FEATURES = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"Train rows: {len(X_train)}, Test rows: {len(X_test)}, Features: {len(FEATURES)}")

# ---------------------------------------------------------------- 2. model
models = {
    "LinearRegression": make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()
    ),
    "RandomForest": make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
    ),
}


def score(y_true, y_pred):
    return {
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


print("\nBaseline test-set accuracy per candidate model:")
for name, m in models.items():
    m.fit(X_train, y_train)
    s = score(y_test, m.predict(X_test))
    print(f"  {name:17s} RMSE={s['RMSE']:.2f}  MAE={s['MAE']:.2f}  R2={s['R2']:.3f}")

best_name = max(models, key=lambda n: r2_score(y_test, models[n].predict(X_test)))
model = models[best_name]
print(f"\nSelected model: {best_name}")

# ---------------------------------------------------------------- 3. scenarios
def change_a(d):  # medIncome down 40,000
    d = d.copy()
    d["medIncome"] = d["medIncome"] - 40000
    return d


def change_b(d):  # povertyPercent up 20 points
    d = d.copy()
    d["povertyPercent"] = d["povertyPercent"] + 20
    return d


def change_c(d):  # AvgHouseholdSize up 2
    d = d.copy()
    d["AvgHouseholdSize"] = d["AvgHouseholdSize"] + 2
    return d


scenarios = {
    "baseline_test": X_test,
    "instance1_A": change_a(X_test),
    "instance2_A_B": change_b(change_a(X_test)),
    "instance3_A_B_C": change_c(change_b(change_a(X_test))),
}

# ---------------------------------------------------------------- 4. monitoring
data_definition = DataDefinition(
    numerical_columns=FEATURES + [TARGET, "prediction"],
    regression=[Regression(target=TARGET, prediction="prediction")],
)


def to_frame(X_part, y_part):
    out = X_part.copy()
    out[TARGET] = y_part.values
    out["prediction"] = model.predict(X_part)
    return out


reference = Dataset.from_pandas(to_frame(X_train, y_train), data_definition=data_definition)
WATCH = ["medIncome", "povertyPercent", "AvgHouseholdSize", "prediction"]


def drift_summary(snapshot):
    """Pull drift share and per-column drift results out of an Evidently snapshot.

    With >1000 reference rows Evidently uses the normed Wasserstein distance
    (drift if distance >= 0.1); for small data it uses K-S p-values (drift if
    p < 0.05). We read the method and threshold from each metric's config.
    """
    drifted_count, drifted_share, col_scores = None, None, {}
    for m in snapshot.dict()["metrics"]:
        name, val = m["metric_name"], m["value"]
        if name.startswith("DriftedColumnsCount"):
            drifted_count, drifted_share = val["count"], val["share"]
        elif name.startswith("ValueDrift"):
            cfg = m["config"]
            is_pvalue = "p_value" in cfg["method"]
            drifted = val < cfg["threshold"] if is_pvalue else val >= cfg["threshold"]
            col_scores[cfg["column"]] = (val, drifted, cfg["method"], cfg["threshold"])
    return drifted_count, drifted_share, col_scores


rows = []
for name, X_scn in scenarios.items():
    current_df = to_frame(X_scn, y_test)
    current = Dataset.from_pandas(current_df, data_definition=data_definition)

    report = Report([DataDriftPreset(), RegressionPreset()])
    snapshot = report.run(current_data=current, reference_data=reference)
    snapshot.save_html(str(REPORT_DIR / f"{name}.html"))

    s = score(y_test, current_df["prediction"])
    n_drift, share, col_scores = drift_summary(snapshot)

    print(f"\n=== {name} ===")
    print(f"  Accuracy: RMSE={s['RMSE']:.2f}  MAE={s['MAE']:.2f}  R2={s['R2']:.3f}")
    print(f"  Mean prediction: {current_df['prediction'].mean():.2f} "
          f"(actual mean {y_test.mean():.2f})")
    print(f"  Evidently: {int(n_drift)} drifted columns ({share:.0%} of columns)")
    for c in WATCH:
        val, drifted, method, thr = col_scores[c]
        print(f"    {c:17s} {method}={val:.3f} (threshold {thr})  -> "
              f"{'DRIFT DETECTED' if drifted else 'no drift'}")

    rows.append({
        "scenario": name, **{k: round(v, 3) for k, v in s.items()},
        "mean_pred": round(current_df["prediction"].mean(), 2),
        "drifted_cols": int(n_drift), "drift_share": round(share, 3),
        **{f"drift_{c}": round(col_scores[c][0], 3) for c in WATCH},
        **{f"drifted_{c}": col_scores[c][1] for c in WATCH},
    })

summary = pd.DataFrame(rows)
summary.to_csv(REPORT_DIR / "summary.csv", index=False)
print("\nSummary\n", summary.to_string(index=False))
print(f"\nEvidently HTML reports saved in ./{REPORT_DIR}/")
