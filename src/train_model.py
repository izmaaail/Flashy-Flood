"""
train_model.py — Varun ML pipeline, stage 2: training & evaluation

Model: RandomForestClassifier (scikit-learn)
Split: TIME-BASED, not random — the most recent ~20% of years (by calendar
       year, not row count) are held out as a test set, computed dynamically
       from whatever range data/processed/monsoon_features.csv actually
       covers (the fetch script pulls a rolling ~34-year window, so this
       script never assumes a fixed year like the old 1902-1999/2000-2015
       split did). A random shuffle-split would let the model see years
       right next to a test year during training, inflating apparent
       accuracy through autocorrelation. A time-based split is the honest
       choice for a task that will eventually be used to classify *new,
       future* years.

Outputs:
  models/monsoon_risk_rf.joblib   — trained pipeline (preprocessing + model)
  models/label_classes.json       — ordered class names
  outputs/confusion_matrix.png
  outputs/feature_importance.png
  outputs/classification_report.txt
  outputs/model_card.md           — full write-up: data, method, metrics, limitations
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score, accuracy_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from common import MODELS_DIR, OUTPUTS_DIR, PROCESSED_DIR, TEST_FRACTION_OF_YEARS, split_year

DATA_PATH = PROCESSED_DIR / "monsoon_features.csv"
CLASS_ORDER = ["Below Normal", "Normal", "Above Normal", "Excess"]


def time_based_split(df: pd.DataFrame, year_col: str = "YEAR",
                     test_frac: float = TEST_FRACTION_OF_YEARS):
    """Uses the one split rule in common.py, which prepare_data.py also used to
    fit the label cut points — so the labels cannot have seen the test years."""
    boundary = split_year(df[year_col].unique(), test_frac)
    return (df[df[year_col] < boundary].copy(),
            df[df[year_col] >= boundary].copy(), boundary)


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    feature_cols_num = ["jan_rain", "feb_rain", "mar_rain", "apr_rain", "may_rain", "jun_rain",
                         "prior_year_monsoon", "YEAR"]
    feature_cols_cat = ["SUBDIVISION"]
    target_col = "monsoon_category"

    train_df, test_df, boundary_year = time_based_split(df)
    print(f"Time-based split at year {boundary_year} (most recent {TEST_FRACTION_OF_YEARS:.0%} of years held out)")
    print(f"Train: {len(train_df)} rows (years {train_df.YEAR.min()}-{train_df.YEAR.max()})")
    print(f"Test:  {len(test_df)} rows (years {test_df.YEAR.min()}-{test_df.YEAR.max()})")

    X_train = train_df[feature_cols_num + feature_cols_cat]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols_num + feature_cols_cat]
    y_test = test_df[target_col]

    preprocess = ColumnTransformer([
        ("subdivision", OneHotEncoder(handle_unknown="ignore"), feature_cols_cat),
    ], remainder="passthrough")

    model = RandomForestClassifier(
        n_estimators=400, max_depth=10, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    pipe = Pipeline([("preprocess", preprocess), ("model", model)])

    # 5-fold CV on the training years only, to sanity-check stability before touching test data.
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1_macro")
    print(f"\n5-fold CV macro-F1 on training years: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    test_year_range = f"{test_df.YEAR.min()}-{test_df.YEAR.max()}"
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred, labels=CLASS_ORDER)
    print(f"\nHeld-out test years ({test_year_range}) — accuracy: {acc:.3f}, macro-F1: {macro_f1:.3f}\n")
    print(report)

    with open(OUTPUTS_DIR / "classification_report.txt", "w") as f:
        f.write(f"Train years: {train_df.YEAR.min()}-{train_df.YEAR.max()}\n")
        f.write(f"Test years: {test_year_range}\n")
        f.write(f"5-fold CV macro-F1 (train years only): {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}\n")
        f.write(f"Held-out test accuracy ({test_year_range}): {acc:.3f}\n")
        f.write(f"Held-out test macro-F1 ({test_year_range}): {macro_f1:.3f}\n\n")
        f.write(report)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, labels=CLASS_ORDER, ax=ax, cmap="Blues", xticks_rotation=25)
    ax.set_title(f"Monsoon-risk classifier — confusion matrix\n(held-out years {test_year_range})")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Feature importance
    ohe = pipe.named_steps["preprocess"].named_transformers_["subdivision"]
    subdivision_names = list(ohe.get_feature_names_out(feature_cols_cat))
    all_feature_names = subdivision_names + feature_cols_num
    importances = pipe.named_steps["model"].feature_importances_

    imp_df = pd.DataFrame({"feature": all_feature_names, "importance": importances})
    # Collapse the one-hot subdivision columns into a single aggregated importance for readability
    subdiv_importance = imp_df[imp_df.feature.isin(subdivision_names)]["importance"].sum()
    other_importance = imp_df[~imp_df.feature.isin(subdivision_names)].sort_values("importance", ascending=False)
    plot_df = pd.concat([
        pd.DataFrame([{"feature": "SUBDIVISION (all, combined)", "importance": subdiv_importance}]),
        other_importance,
    ]).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(plot_df["feature"], plot_df["importance"], color="#1b9992")
    ax.set_xlabel("Gini importance")
    ax.set_title("Feature importance — monsoon-risk RandomForest")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    joblib.dump(pipe, MODELS_DIR / "monsoon_risk_rf.joblib")
    with open(MODELS_DIR / "label_classes.json", "w") as f:
        json.dump(CLASS_ORDER, f)
    with open(MODELS_DIR / "feature_columns.json", "w") as f:
        json.dump({"numeric": feature_cols_num, "categorical": feature_cols_cat}, f)
    # Serve.py reads this so its API-level caveat text always reflects the
    # model actually loaded, instead of a hardcoded number that goes stale
    # the next time this script is re-run on fresher data.
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump({
            "train_years": f"{train_df.YEAR.min()}-{train_df.YEAR.max()}",
            "test_years": test_year_range,
            "cv_macro_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_macro_f1_std": round(float(cv_scores.std()), 4),
            "test_accuracy": round(float(acc), 4),
            "test_macro_f1": round(float(macro_f1), 4),
            "chance_baseline": round(1 / len(CLASS_ORDER), 4),
        }, f, indent=2)

    print("\nSaved: models/monsoon_risk_rf.joblib, outputs/confusion_matrix.png, outputs/feature_importance.png")

    update_model_card(train_df, test_df, test_year_range, cv_scores, acc, macro_f1)


def update_model_card(train_df, test_df, test_year_range, cv_scores, acc, macro_f1):
    """Fill in the METRICS_START/METRICS_END block in outputs/model_card.md
    with this run's real numbers, so the model card never silently goes
    stale after a re-run on fresher data."""
    card_path = OUTPUTS_DIR / "model_card.md"
    try:
        with open(card_path) as f:
            card = f.read()
    except FileNotFoundError:
        return  # model card template not present; skip rather than fail training

    chance_baseline = 1 / len(CLASS_ORDER)
    verdict = ("close to the chance baseline — this replicates the weak-skill finding from the "
               "original run" if acc < chance_baseline * 1.3 else
               "meaningfully above the chance baseline — worth digging into which features are "
               "actually driving it (see outputs/feature_importance.png) before trusting it too far")

    block = f"""Train years: {train_df.YEAR.min()}-{train_df.YEAR.max()} ({len(train_df)} rows)
Test years: {test_year_range} ({len(test_df)} rows)

| Metric | Value |
|---|---|
| 5-fold CV macro-F1 (train years) | {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f}) |
| Held-out test accuracy | {acc:.3f} |
| Held-out test macro-F1 | {macro_f1:.3f} |
| Chance baseline ({len(CLASS_ORDER)} balanced classes) | {chance_baseline:.3f} |

This run's test accuracy is **{verdict}**.

Full per-class report: `outputs/classification_report.txt`. Confusion matrix:
`outputs/confusion_matrix.png`. Feature importance: `outputs/feature_importance.png`."""

    start_marker, end_marker = "<!-- METRICS_START -->", "<!-- METRICS_END -->"
    if start_marker in card and end_marker in card:
        pre = card.split(start_marker)[0]
        post = card.split(end_marker)[1]
        card = f"{pre}{start_marker}\n{block}\n{end_marker}{post}"
        with open(card_path, "w") as f:
            f.write(card)
        print("Updated outputs/model_card.md with this run's real metrics.")


if __name__ == "__main__":
    main()
