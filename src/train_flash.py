"""
train_flash.py — flash-flood pipeline, stage 2: training and evaluation.

Model: HistGradientBoostingClassifier (scikit-learn). Chosen over a random
forest because it handles the missing values that are unavoidable in
multi-source sensor data natively, trains on ~600k rows in seconds, and
produces better-calibrated probabilities — which matters here, because the
output feeds an evacuation decision, not a leaderboard.

Split: TIME-BASED. The most recent 25% of years are held out entirely. A
random split would be meaningless: consecutive 3-hourly issue times from
the same storm would land on both sides of the split and the model would be
scored on rows it had effectively already seen.

Evaluation: this is a rare-event problem — a few percent of issue times are
positive — so accuracy is not reported as a headline number, because
"predict no flood, always" scores ~96% and saves nobody. What is reported:

  * PR-AUC (average precision) against the base rate, which is the honest
    chance line for a rare event.
  * ROC-AUC and Brier score.
  * Precision / recall / false-alarm ratio at an operating threshold chosen
    to hit a stated recall target, because an early-warning system is
    specified by "what fraction of events do we catch", not by F1.
  * TWO BASELINES the model has to beat, not just the base rate:
      - climatology: always predict the training base rate;
      - a simple rule a district officer could apply with a rain gauge and
        no computer ("rain in the last 24 h exceeds the village's 6-hour
        trigger depth").
    If the model cannot beat the simple rule, the honest conclusion is to
    ship the simple rule. That comparison is printed either way.

Outputs:
  models/flash_warning_hgb.joblib
  models/flash_metrics.json
  outputs/flash_pr_curve.png
  outputs/flash_reliability.png
  outputs/flash_feature_importance.png
  outputs/flash_report.txt
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score)

from common import MODELS_DIR, OUTPUTS_DIR, PROCESSED_DIR, split_year

DATA_PATH = PROCESSED_DIR / "flash_features.csv.gz"
REFERENCE_PATH = MODELS_DIR / "flash_reference.json"

FEATURES = [
    # rainfall
    "rain_3h", "rain_6h", "rain_12h", "rain_24h", "rain_72h", "api_mm",
    # soil moisture
    "soil_0_7", "soil_7_28", "soil_0_7_delta_24h", "soil_wetness_pct",
    # terrain / slope stability
    "slope_deg", "relief_m", "upslope_drop_m", "elevation_m",
    # historical disaster exposure
    "hist_flood_pct",
    # seasonality
    "month", "hour_of_day", "temp_c",
]
TARGET = "event"
RECALL_TARGET = 0.80   # catch 80% of events; precision is whatever it is


def choose_threshold(y_true, y_prob, recall_target=RECALL_TARGET) -> float:
    """Lowest-false-alarm probability cut that still reaches the recall target."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns one more precision/recall than thresholds
    ok = np.where(recall[:-1] >= recall_target)[0]
    if len(ok) == 0:
        return 0.5
    return float(thresholds[ok[-1]])


def best_f1_threshold(y_true, y_prob) -> float:
    """The probability cut that balances misses against false alarms.

    Two thresholds are needed, not one. The SENSITIVE cut (80% recall) is the
    right place to ring a bell, because a missed flash flood costs lives and a
    false alarm costs an evening. But it is far too low to use as the anchor
    of a risk *score* — everything would read "Alert" on a dry day in December,
    the dashboard would be permanently orange, and people would stop looking.
    So the risk index is anchored on this balanced cut instead, and the bell
    still rings on the sensitive one. Both are saved and both are reported.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.nanargmax(f1))]) if len(thresholds) else 0.5


def scores_at(y_true, y_prob, threshold) -> dict:
    pred = (y_prob >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "false_alarm_ratio": round(1 - precision, 4) if tp + fp else None,
        "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
        "true_positives": tp, "false_positives": fp,
        "false_negatives": fn, "true_negatives": tn,
    }


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        raise SystemExit(f"{DATA_PATH} not found — run `python src/prepare_flash.py` first.")

    df = pd.read_csv(DATA_PATH, parse_dates=["time"])
    with open(REFERENCE_PATH) as f:
        reference = json.load(f)

    first_test_year = split_year(df["year"].unique())
    train = df[df["year"] < first_test_year]
    test = df[df["year"] >= first_test_year]

    print(f"Time-based split at {first_test_year}")
    print(f"Train: {len(train):,} issue times, {train.year.min()}-{train.year.max()}, "
          f"{int(train[TARGET].sum()):,} events ({train[TARGET].mean():.2%})")
    print(f"Test:  {len(test):,} issue times, {test.year.min()}-{test.year.max()}, "
          f"{int(test[TARGET].sum()):,} events ({test[TARGET].mean():.2%})")

    X_train, y_train = train[FEATURES], train[TARGET].values
    X_test, y_test = test[FEATURES], test[TARGET].values

    def new_model():
        return HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.06, max_depth=6,
            min_samples_leaf=50, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.15,
            random_state=42,
        )

    # The warning threshold is picked on a VALIDATION slice — the most recent
    # training year — not on the training predictions themselves. Picking it
    # in-sample was the first version of this script and it was quietly
    # broken: a model is over-confident on rows it has fitted, so a cut that
    # gives 80% recall in-sample gives far less on unseen years, and the
    # system would ship believing it catches four events in five when it
    # catches one in three. Held-out years are for reporting only, so the
    # threshold has to come from a third slice.
    val_year = int(train["year"].max())
    fit = train[train["year"] < val_year]
    val = train[train["year"] == val_year]
    print(f"\nFitting on {fit.year.min()}-{fit.year.max()} to calibrate the warning "
          f"threshold on {val_year} (held-out years are never used for tuning)...")
    calib = new_model()
    calib.fit(fit[FEATURES], fit[TARGET].values)
    p_val = calib.predict_proba(val[FEATURES])[:, 1]
    threshold = choose_threshold(val[TARGET].values, p_val)
    threshold_balanced = best_f1_threshold(val[TARGET].values, p_val)
    val_op = scores_at(val[TARGET].values, p_val, threshold)
    val_bal = scores_at(val[TARGET].values, p_val, threshold_balanced)
    print(f"  sensitive cut {threshold:.4f} (rings the bell) -> validation recall "
          f"{val_op['recall']:.1%}, precision {val_op['precision']:.1%}")
    print(f"  balanced cut  {threshold_balanced:.4f} (anchors the risk score) -> recall "
          f"{val_bal['recall']:.1%}, precision {val_bal['precision']:.1%}")

    print("Refitting on all training years...")
    model = new_model()
    model.fit(X_train, y_train)

    p_test = model.predict_proba(X_test)[:, 1]

    base_rate = float(y_test.mean())
    pr_auc = float(average_precision_score(y_test, p_test))
    roc_auc = float(roc_auc_score(y_test, p_test))
    brier = float(brier_score_loss(y_test, p_test))

    op = scores_at(y_test, p_test, threshold)

    # ---- Baseline 1: climatology -----------------------------------------
    clim_pr_auc = base_rate

    # ---- Baseline 2: the rule a district officer could apply by hand ------
    trig = df["site_id"].map(lambda s: reference["sites"][s]["trigger_mm_6h"])
    df["_trigger"] = trig
    test_rule = (test["rain_24h"].values >= df.loc[test.index, "_trigger"].values).astype(int)
    rule = scores_at(y_test, test_rule.astype(float), 0.5)

    print(f"\n{'='*66}")
    print(f"HELD-OUT TEST YEARS {test.year.min()}-{test.year.max()}")
    print(f"{'='*66}")
    print(f"Event base rate (the honest chance line)   {base_rate:.3%}")
    print(f"PR-AUC (average precision)                 {pr_auc:.3f}"
          f"   [{pr_auc / base_rate:.1f}x the base rate]")
    print(f"ROC-AUC                                    {roc_auc:.3f}")
    print(f"Brier score (lower is better)              {brier:.4f}")
    print(f"\nAt the operating point (threshold {threshold:.4f}, calibrated on {val_year} "
          f"for a {RECALL_TARGET:.0%} recall target):")
    print(f"  recall (events caught)                   {op['recall']:.1%}")
    print(f"  precision                                {op['precision']:.1%}")
    print(f"  false-alarm ratio                        {op['false_alarm_ratio']:.1%}")
    print(f"  missed events                            {op['false_negatives']:,}")
    # Comparing at different recalls would be meaningless, so read the model's
    # precision off the test PR curve AT THE RULE'S OWN RECALL. This is a
    # best-case reading for the model (the point is picked with the test
    # labels in hand), and it is labelled as such — if the model cannot win
    # even here, it certainly cannot win in deployment.
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, p_test)
    matched = [pr for pr, rc in zip(prec_curve, rec_curve) if rc >= rule["recall"]]
    model_at_rule_recall = float(max(matched)) if matched else 0.0

    print(f"\nBaseline comparison:")
    print(f"  climatology PR-AUC                       {clim_pr_auc:.3f}")
    print(f"  hand rule (24h rain >= 6h trigger)       "
          f"recall {rule['recall']:.1%}, precision {rule['precision']:.1%}")
    print(f"  model at the SAME recall ({rule['recall']:.1%})          "
          f"precision {model_at_rule_recall:.1%}  [best case, read off the test curve]")
    print(f"  model at its shipped operating point     "
          f"recall {op['recall']:.1%}, precision {op['precision']:.1%}")
    beats_rule = model_at_rule_recall > rule["precision"]
    verdict = ("At matched recall the model is more precise than the hand rule, so the soil, "
               "terrain and history layers are earning their place."
               if beats_rule else
               "At matched recall the model does NOT beat the hand rule. That is the finding, "
               "and it is reported rather than buried: prefer the rule operationally until "
               "the model improves. A simple rule that works beats a model that looks "
               "sophisticated.")
    print(f"  => {verdict}")

    # ---- The question that decides whether this is a WARNING system --------
    # A model can look skilful simply by noticing that heavy rain is already
    # falling. That is a rain gauge, not a warning. So the headline numbers are
    # recomputed on the "cold start" subset only: issue times with essentially
    # no rain in the last three hours, where any skill has to come from soil
    # state, antecedent wetness, terrain and season rather than from a burst
    # already in progress.
    cold = test["rain_3h"].values < 1.0
    cold_metrics = None
    if cold.sum() > 500 and y_test[cold].sum() > 20:
        cold_pr = float(average_precision_score(y_test[cold], p_test[cold]))
        cold_base = float(y_test[cold].mean())
        cold_op = scores_at(y_test[cold], p_test[cold], threshold)
        cold_metrics = {
            "n": int(cold.sum()), "base_rate": round(cold_base, 5),
            "pr_auc": round(cold_pr, 4),
            "pr_auc_lift": round(cold_pr / cold_base, 2) if cold_base else None,
            "recall_at_operating_point": cold_op["recall"],
            "precision_at_operating_point": cold_op["precision"],
        }
        print(f"\nCold-start subset ({int(cold.sum()):,} issue times with <1 mm in the last "
              f"3 h — i.e. genuine lead time, not nowcasting rain already falling):")
        print(f"  base rate {cold_base:.3%}   PR-AUC {cold_pr:.3f} "
              f"[{cold_pr / cold_base:.1f}x]   recall {cold_op['recall']:.1%}   "
              f"precision {cold_op['precision']:.1%}")
        print("  This is the number to quote when someone asks whether the system warns "
              "BEFORE the rain, or merely reports it.")

    # ---- Per-village recall: hyper-local claims need per-village evidence --
    per_site = []
    test_eval = test.copy()
    test_eval["prob"] = p_test
    test_eval["pred"] = (p_test >= threshold).astype(int)
    for site_id, g in test_eval.groupby("site_id"):
        n_events = int(g[TARGET].sum())
        if n_events == 0:
            continue
        caught = int(((g["pred"] == 1) & (g[TARGET] == 1)).sum())
        fired = int((g["pred"] == 1).sum())
        per_site.append({
            "site_id": site_id, "events": n_events,
            "caught": caught, "recall": round(caught / n_events, 3),
            "warnings_issued": fired,
            "precision": round(caught / fired, 3) if fired else None,
        })
    per_site.sort(key=lambda r: r["recall"])
    print(f"\nPer-village recall on test years (worst 5 — hyper-local claims deserve "
          f"hyper-local evidence):")
    for row in per_site[:5]:
        print(f"  {row['site_id']:<16} {row['caught']}/{row['events']} events caught "
              f"({row['recall']:.0%}), {row['warnings_issued']} warnings issued")

    # ---- Plots ------------------------------------------------------------
    precision_c, recall_c, _ = precision_recall_curve(y_test, p_test)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall_c, precision_c, color="#1b6ca8", lw=2, label=f"model (PR-AUC {pr_auc:.3f})")
    ax.axhline(base_rate, color="#999", ls="--", lw=1.2,
               label=f"climatology ({base_rate:.2%})")
    ax.scatter([op["recall"]], [op["precision"]], color="#c0392b", zorder=5,
               label=f"operating point")
    ax.scatter([rule["recall"]], [rule["precision"]], color="#b8860b", marker="s", zorder=5,
               label="hand rule")
    ax.set_xlabel("Recall (events caught)")
    ax.set_ylabel("Precision")
    ax.set_title(f"Flash-flood warning — precision/recall\nheld-out years "
                 f"{test.year.min()}-{test.year.max()}")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "flash_pr_curve.png", dpi=150)
    plt.close(fig)

    # Reliability / calibration
    bins = np.linspace(0, 1, 11)
    idx = np.digitize(p_test, bins) - 1
    obs, pred_mid, counts = [], [], []
    for b in range(10):
        m = idx == b
        if m.sum() >= 30:
            obs.append(y_test[m].mean())
            pred_mid.append(p_test[m].mean())
            counts.append(int(m.sum()))
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], ls="--", color="#999", label="perfectly calibrated")
    ax.plot(pred_mid, obs, marker="o", color="#1b9992", label="model")
    ax.set_xlabel("Predicted probability of an event")
    ax.set_ylabel("Observed event frequency")
    ax.set_title(f"Calibration (Brier {brier:.4f})\nDoes a '30% chance' really happen 30% of the time?")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "flash_reliability.png", dpi=150)
    plt.close(fig)

    # Permutation importance on a sample (real importance, not impurity proxy)
    print("\nComputing permutation importance on a 40k-row test sample...")
    sample = test.sample(min(40_000, len(test)), random_state=42)
    perm = permutation_importance(
        model, sample[FEATURES], sample[TARGET].values,
        scoring="average_precision", n_repeats=5, random_state=42, n_jobs=-1)
    imp = (pd.DataFrame({"feature": FEATURES, "importance": perm.importances_mean})
           .sort_values("importance"))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(imp["feature"], imp["importance"], color="#1b6ca8")
    ax.set_xlabel("Drop in PR-AUC when the feature is shuffled")
    ax.set_title("What the warning model actually uses")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "flash_feature_importance.png", dpi=150)
    plt.close(fig)
    print("Top 5 features: " + ", ".join(imp.tail(5)["feature"].tolist()[::-1]))

    # ---- Persist ----------------------------------------------------------
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES,
                 "threshold": threshold, "threshold_balanced": threshold_balanced},
                MODELS_DIR / "flash_warning_hgb.joblib")

    metrics = {
        "train_years": f"{int(train.year.min())}-{int(train.year.max())}",
        "test_years": f"{int(test.year.min())}-{int(test.year.max())}",
        "n_train": int(len(train)), "n_test": int(len(test)),
        "lead_hours": reference["lead_hours"],
        "event_base_rate": round(base_rate, 5),
        "pr_auc": round(pr_auc, 4),
        "pr_auc_lift_over_base_rate": round(pr_auc / base_rate, 2),
        "roc_auc": round(roc_auc, 4),
        "brier": round(brier, 5),
        "validation_year": val_year,
        "operating_point_validation": val_op,
        "threshold_sensitive": round(float(threshold), 5),
        "threshold_balanced": round(float(threshold_balanced), 5),
        "operating_point_balanced": scores_at(y_test, p_test, threshold_balanced),
        "operating_point": op,
        "baseline_hand_rule": rule,
        "model_precision_at_hand_rule_recall": round(model_at_rule_recall, 4),
        "model_beats_hand_rule": bool(beats_rule),
        "cold_start": cold_metrics,
        "per_village": per_site,
        "verdict": verdict,
    }
    with open(MODELS_DIR / "flash_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    with open(OUTPUTS_DIR / "flash_report.txt", "w") as f:
        f.write(json.dumps(metrics, indent=2))

    update_model_card(metrics)

    print(f"\nSaved: models/flash_warning_hgb.joblib, models/flash_metrics.json, "
          f"outputs/flash_*.png")
    print("Next: python src/cluster_regimes.py  (then: make serve)")


def update_model_card(m: dict) -> None:
    """Write this run's real numbers into outputs/model_card.md, between the
    FLASH_METRICS markers. A hand-typed metric in a model card is a metric
    that will be wrong within a week and quoted for a year."""
    card_path = OUTPUTS_DIR / "model_card.md"
    if not card_path.exists():
        return
    card = card_path.read_text(encoding="utf-8")
    op, rule, cold = m["operating_point"], m["baseline_hand_rule"], m.get("cold_start")

    cold_block = ("\n| **Cold start** (<1 mm in last 3 h) PR-AUC | "
                  f"{cold['pr_auc']:.3f} vs {cold['base_rate']:.2%} base rate "
                  f"({cold['pr_auc_lift']}x) |"
                  f"\n| **Cold start** recall / precision | "
                  f"{cold['recall_at_operating_point']:.1%} / "
                  f"{cold['precision_at_operating_point']:.1%} |") if cold else ""

    worst = m["per_village"][:3]
    worst_txt = ", ".join(f"{r['site_id']} {r['recall']:.0%}" for r in worst) or "n/a"

    block = f"""Trained on {m['train_years']} ({m['n_train']:,} issue times), evaluated on
**held-out years {m['test_years']}** ({m['n_test']:,} issue times). Warning horizon
{m['lead_hours']} h.

| Metric | Value |
|---|---|
| Event base rate (the chance line) | {m['event_base_rate']:.2%} |
| PR-AUC (average precision) | **{m['pr_auc']:.3f}** ({m['pr_auc_lift_over_base_rate']}x the base rate) |
| ROC-AUC | {m['roc_auc']:.3f} |
| Brier score | {m['brier']:.4f} |
| Recall at the shipped operating point | **{op['recall']:.1%}** ({op['true_positives']:,} of {op['true_positives'] + op['false_negatives']:,} events) |
| Precision at the same point | {op['precision']:.1%} |
| Events missed | {op['false_negatives']:,} |{cold_block}
| Hand-rule baseline (24 h rain >= 6 h trigger) | recall {rule['recall']:.1%}, precision {rule['precision']:.1%} |
| Model precision at the hand rule's recall | {m['model_precision_at_hand_rule_recall']:.1%} (best case) |
| Worst three villages by recall | {worst_txt} |

**Verdict from this run:** {m['verdict']}

Plots: `outputs/flash_pr_curve.png`, `outputs/flash_reliability.png`,
`outputs/flash_feature_importance.png`. Full JSON: `models/flash_metrics.json`."""

    start, end = "<!-- FLASH_METRICS_START -->", "<!-- FLASH_METRICS_END -->"
    if start in card and end in card:
        card = card.split(start)[0] + start + "\n" + block + "\n" + end + card.split(end)[1]
        card_path.write_text(card, encoding="utf-8")
        print("Updated outputs/model_card.md with this run's real metrics.")


if __name__ == "__main__":
    main()
