"""
RQ1 at the severe threshold: Kp >= 7.

RQ1 names two thresholds, onset at Kp >= 5 and severe at Kp >= 7, and the
interim answered only the first while stating that RQ1 was answered. The mentor
was right to object. This module supplies the missing half, under the identical
protocol: same features, same chronological splits, same baselines, same tests,
so that the two thresholds are comparable and any difference between them is a
property of the target rather than of the treatment.

What makes this hard, and why the answer is expected to be weaker
----------------------------------------------------------------
Severe storms are rare. Kp >= 7 occurs in 1.32% of labelled hours against
10.09% for Kp >= 5, and the record holds 107 independent severe events against
694 at onset. Rarity hurts twice. It removes the positive examples the model
learns from, and it removes the positive examples the evaluation is scored on,
so the confidence interval widens even where skill is unchanged. Reporting a
point estimate here without its interval would be the single most misleading
thing this study could do.

The count that governs the evidence is not the number of positive hours, which
the 24-hour window inflates by roughly an order of magnitude, but the number of
independent severe events falling inside the test window. That number is
computed and printed, because it, not n = 52,584, is what the reader should
weigh.

Class weighting is still refused
--------------------------------
The temptation at 1.32% is to weight the positive class. This study needs the
probability scale to mean what it says, because RQ4 feeds it to a cost model,
and weighting buys ranking metrics by distorting exactly that scale. Imbalance
is handled where it was handled at the onset threshold: in the decision
threshold, against an explicit cost ratio. What changes at the severe threshold
is the cost ratio, not the estimator.

Run:  python src/severe.py
"""
import os
import sys
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viz  # noqa: E402
from viz import BLUE, ORANGE, AQUA, REFERENCE, INK_SECONDARY, save, series_style  # noqa: E402
import models  # noqa: E402
import reliability  # noqa: E402
from solar_cycle import storm_events  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

IMG, RES = "images", "results"
TARGET = "Y_kp7"
KP_THRESHOLD = 7.0


# --------------------------------------------------------------------------
def independent_events_in_window(start, end, threshold=KP_THRESHOLD):
    """Independent severe events whose onset falls in the evaluation window.

    Uses the same definition as the sample-size accounting: consecutive hours
    above the threshold are one event, and two episodes separated by less than
    24 quiet hours are not independent draws.
    """
    df = pd.read_parquet(models.CLEAN)
    ev = storm_events(df, threshold=threshold)
    inside = ev[(ev["onset"] >= start) & (ev["onset"] <= end)]
    return len(ev), len(inside)


# --------------------------------------------------------------------------
def run(tr, ca, te):
    (Xtr, ytr, _), (Xca, yca, _), (Xte, yte, mte) = tr, ca, te
    print(f"      train {Xtr.shape}  prevalence {ytr.mean():.4f}  positives {int(ytr.sum()):,}")
    print(f"      calib {Xca.shape}  prevalence {yca.mean():.4f}  positives {int(yca.sum()):,}")
    print(f"      test  {Xte.shape}  prevalence {yte.mean():.4f}  positives {int(yte.sum()):,}")

    p_clim = models.climatology(ytr, len(yte))
    preds = {"Climatology": p_clim,
             "Persistence": models.persistence(Xtr, ytr, Xte)}

    lr = Pipeline([("impute", SimpleImputer(strategy="median")),
                   ("scale", StandardScaler()),
                   ("clf", LogisticRegression(max_iter=2000, C=0.1, solver="lbfgs"))])
    print("      fitting logistic regression ...")
    lr.fit(Xtr, ytr)
    preds["Logistic regression"] = lr.predict_proba(Xte)[:, 1]

    gb = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=200, l2_regularization=1.0, random_state=models.SEED)
    print("      fitting gradient boosting ...")
    gb.fit(Xtr, ytr)
    preds["Gradient boosting"] = gb.predict_proba(Xte)[:, 1]

    nfeat = Xtr.shape[1]
    rows = [models.evaluate(
        k, yte, v, p_clim,
        f"{nfeat} engineered features" if ("regression" in k or "boosting" in k)
        else "trailing Kp only" if k == "Persistence" else "none (constant)",
        "out-of-time 2020-2025")
        for k, v in preds.items()]
    perf = pd.DataFrame(rows)
    perf.to_csv(f"{RES}/rq1_severe_model_performance.csv", index=False)
    np.savez_compressed(f"{RES}/rq1_severe_predictions.npz",
                        y=yte.to_numpy(),
                        **{k.replace(" ", "_"): v for k, v in preds.items()})
    return perf, preds, yte, mte


# --------------------------------------------------------------------------
def fig_severe_vs_onset(y5, p5, y7, p7, path=f"{IMG}/fig17_severe_vs_onset.png"):
    """Precision-recall at both thresholds, each against its own no-skill line.

    ROC curves are omitted here on purpose. At a 1.3% base rate the ROC is
    dominated by the true-negative mass and looks almost as good as it does at
    10%, which flatters the severe model; precision-recall does not, because
    its no-skill reference is the prevalence itself and therefore falls with
    it. Showing the two panels side by side makes the real cost of rarity
    visible rather than hiding it in a summary statistic.
    """
    from sklearn.metrics import precision_recall_curve, average_precision_score

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2),
                             gridspec_kw={"wspace": 0.28})
    for ax, (y, preds, title) in zip(
            axes, [(y5, p5, "Onset, Kp $\\geq$ 5"), (y7, p7, "Severe, Kp $\\geq$ 7")]):
        base = float(np.mean(y))
        for i, name in enumerate(["Persistence", "Logistic regression",
                                  "Gradient boosting"]):
            pr, rc, _ = precision_recall_curve(y, preds[name])
            st = series_style(i)
            ax.plot(rc, pr, color=st["color"], dashes=st["dashes"], lw=1.6,
                    label=f"{name} ({average_precision_score(y, preds[name]):.3f})")
        ax.axhline(base, color=REFERENCE, lw=1.0, ls=":")
        ax.text(0.02, base, f"no skill {base:.3f}", fontsize=7.5,
                color=INK_SECONDARY, ha="left", va="bottom")
        ax.set_xlabel("Recall")
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper right")
    axes[0].set_ylabel("Precision")
    save(fig, path)


# --------------------------------------------------------------------------
def main():
    viz.use_report_style()
    os.makedirs(IMG, exist_ok=True); os.makedirs(RES, exist_ok=True)

    print("[1/5] assembling the design matrix at the severe threshold ...")
    X, y, meta = models.assemble(target=TARGET)
    print(f"      {X.shape[0]:,} labelled hours x {X.shape[1]} features, "
          f"prevalence {y.mean():.4f}")
    tr, ca, te = models.split(X, y, meta)

    print("[2/5] effective sample size in the test window")
    n_all, n_test = independent_events_in_window(*models.TEST)
    print(f"      {n_all} independent Kp>={KP_THRESHOLD:.0f} events in the record, "
          f"{n_test} with onset inside 2020-2025")
    print(f"      the test window carries {int(te[1].sum()):,} positive hours, "
          f"which the 24-hour label window inflates from those {n_test} events")

    print("[3/5] models at the severe threshold")
    perf, preds, yte, mte = run(tr, ca, te)
    print("\n" + perf.to_string(index=False) + "\n")

    print("[4/5] hypothesis tests against the naive references")
    tests = {}
    for ref in ["Persistence", "Climatology"]:
        tests[f"AUC: Gradient boosting vs {ref} (block bootstrap)"] = \
            models.block_bootstrap_auc_test(yte, preds["Gradient boosting"],
                                            preds[ref], yte.index)
    with open(f"{RES}/rq1_severe_hypothesis_tests.json", "w") as f:
        json.dump(tests, f, indent=2)
    print(json.dumps(tests, indent=2))

    print("[5/5] calibration at the severe threshold, and figure 17")
    rows = []
    for name in ["Persistence", "Logistic regression", "Gradient boosting"]:
        rec = {"model": name}
        rec.update(reliability.audit(yte.to_numpy(), preds[name], bins=10))
        rows.append(rec)
    cal = pd.DataFrame(rows).round(6)
    cal.to_csv(f"{RES}/rq1_severe_calibration.csv", index=False)
    print(cal[["model", "brier", "reliability", "resolution",
               "calibration_intercept", "calibration_slope", "ece"]].to_string(index=False))

    onset = np.load(f"{RES}/rq1_predictions.npz")
    p5 = {"Persistence": onset["Persistence"],
          "Logistic regression": onset["Logistic_regression"],
          "Gradient boosting": onset["Gradient_boosting"]}
    fig_severe_vs_onset(onset["y"], p5, yte.to_numpy(), preds)

    summary = {
        "target": TARGET, "kp_threshold": KP_THRESHOLD,
        "prevalence_all": float(y.mean()),
        "prevalence_test": float(yte.mean()),
        "positive_hours_test": int(yte.sum()),
        "independent_events_record": n_all,
        "independent_events_test_window": n_test,
        "performance": perf.to_dict(orient="records"),
        "tests": tests,
        "calibration": cal.to_dict(orient="records"),
    }
    with open(f"{RES}/rq1_severe_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)


if __name__ == "__main__":
    main()
