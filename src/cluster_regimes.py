"""
cluster_regimes.py — Varun ML pipeline, complementary model: rainfall-regime clustering

Unlike train_model.py (supervised, year-to-year forecasting — and honestly
weak, see model_card.md), this is an UNSUPERVISED task where the signal in
this dataset is genuinely strong: grouping India's 36 IMD subdivisions into
climate-regime archetypes based on their multi-decade average monthly rainfall
SHAPE (not raw totals — the shape of the year, normalised, so a wet coastal
region and a wet northeastern region with different seasonal timing don't
get merged just because both are "wet").

This is real, useful output: it's the kind of regional grouping a
hydrologist would use to decide which subdivisions are comparable when
transferring lessons or flood-response plans from one region to another.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from common import MODELS_DIR, OUTPUTS_DIR, PROCESSED_DIR, RAW_DIR

RAW_PATH = RAW_DIR / "rainfall_india.csv"
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_PATH)
    df.columns = [c.strip() for c in df.columns]
    df["SUBDIVISION"] = df["SUBDIVISION"].str.strip()

    # Only complete calendar years enter the climatology. The current year is
    # still in progress at fetch time, and averaging in a year that has no
    # October-December would bias every subdivision's seasonal shape towards
    # the first half of the year — subtly, invisibly, and in the exact months
    # that distinguish the winter-rainfall regimes from the monsoon ones.
    complete = df.dropna(subset=MONTHS)
    dropped_years = sorted(set(df["YEAR"]) - set(complete["YEAR"]))
    if dropped_years:
        print(f"Excluding incomplete year(s) {dropped_years} from the climatology.")
    df = complete

    # Long-term mean monthly rainfall per subdivision
    climatology = df.groupby("SUBDIVISION")[MONTHS].mean()

    # Normalise each subdivision's profile to SHAPE (proportion of annual rainfall
    # falling in each month), so clustering groups by seasonal pattern, not just
    # by how wet the region is overall.
    shape = climatology.div(climatology.sum(axis=1), axis=0)

    scaler = StandardScaler()
    X = scaler.fit_transform(shape.values)

    # Pick k by silhouette score over a small candidate range — documented, not just assumed.
    best_k, best_score, scores = None, -1, {}
    for k in range(3, 8):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        score = silhouette_score(X, labels)
        scores[k] = score
        if score > best_score:
            best_k, best_score = k, score

    print("Silhouette scores by k:", {k: round(v, 3) for k, v in scores.items()})
    print(f"Selected k={best_k} (silhouette={best_score:.3f})")

    km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    shape["regime"] = labels
    climatology["regime"] = labels

    # Name each regime by its dominant season AND how concentrated it is. Naming
    # by peak months alone produced two different clusters both called
    # "Peak: Jul, Aug, Sep" in an earlier run, which is useless to a reader:
    # the clusters were genuinely different (one monsoon-only, one with a
    # winter western-disturbance shoulder) and the label hid exactly the thing
    # that separated them.
    regime_names = {}
    for r in sorted(set(labels)):
        members = shape[shape["regime"] == r].drop(columns="regime")
        avg = members.mean()
        peak_months = avg.sort_values(ascending=False).head(3).index.tolist()
        monsoon_share = avg[["JUN", "JUL", "AUG", "SEP"]].sum()
        winter_share = avg[["DEC", "JAN", "FEB", "MAR"]].sum()
        if winter_share > 0.30:
            character = "winter-dominated"
        elif monsoon_share > 0.80:
            character = "monsoon-concentrated"
        elif winter_share > 0.15:
            character = "monsoon plus winter shoulder"
        else:
            character = "extended wet season"
        regime_names[int(r)] = (f"{character} (peak {', '.join(m.title() for m in peak_months)}; "
                                f"{monsoon_share:.0%} Jun-Sep, {winter_share:.0%} Dec-Mar)")

    result = climatology.reset_index()[["SUBDIVISION", "regime"]].copy()
    result["regime_name"] = result["regime"].map(regime_names)
    result.to_csv(PROCESSED_DIR / "subdivision_regimes.csv", index=False)

    print("\nRegime assignments:")
    for r in sorted(set(labels)):
        members = result[result["regime"] == r]["SUBDIVISION"].tolist()
        print(f"\nRegime {r} — {regime_names[r]} ({len(members)} subdivisions)")
        for m in members:
            print(f"  - {m}")

    # Plot: average seasonal shape per regime
    fig, ax = plt.subplots(figsize=(9, 5))
    for r in sorted(set(labels)):
        members = shape[shape["regime"] == r].drop(columns="regime")
        ax.plot(MONTHS, members.mean().values, marker="o", label=f"Regime {r}: {regime_names[r]}")
    ax.set_ylabel("Share of annual rainfall")
    n_years = df["YEAR"].nunique()
    ax.set_title(f"India rainfall regimes (k={best_k}, silhouette={best_score:.2f})\nclustered on {n_years}-year seasonal shape, not raw totals")
    ax.legend(fontsize=7, loc="upper left")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "rainfall_regimes.png", dpi=150)
    plt.close(fig)

    joblib.dump({"scaler": scaler, "kmeans": km, "months": MONTHS, "regime_names": regime_names},
                MODELS_DIR / "rainfall_regime_kmeans.joblib")
    with open(OUTPUTS_DIR / "regime_silhouette_scores.json", "w") as f:
        json.dump(scores, f)

    print("\nSaved: models/rainfall_regime_kmeans.joblib, outputs/rainfall_regimes.png, "
          "data/processed/subdivision_regimes.csv")


if __name__ == "__main__":
    main()
