"""
Measuring calibration, rather than asserting it.

The interim report showed a reliability diagram and compared Brier scores, and
concluded from them that the forecast is calibrated. That is weaker evidence
than the claim needs: a reliability diagram is read by eye, and the Brier score
confounds calibration with discrimination, so two forecasts with identical
Brier scores can differ sharply in how honest their probabilities are. This
module supplies the measurement the claim requires.

Three instruments, because they fail in different ways
------------------------------------------------------
The Murphy (1973) decomposition splits the Brier score into reliability, how
far observed frequency departs from forecast probability; resolution, how far
the forecast moves away from the base rate; and uncertainty, the irreducible
variance of the event itself. It is the decomposition that separates the two
properties the interim conflated, and it is reported first because it is the
one that answers "is the probability honest" independently of "is the forecast
useful".

Calibration slope and intercept come from the logistic recalibration of Cox
(1958): regress the outcome on the logit of the forecast. A slope of one and an
intercept of zero is perfect. A slope below one means the forecast is
overconfident, spreading probabilities wider than the outcomes justify, and the
intercept measures calibration-in-the-large, whether the forecast is right on
average. Unlike the decomposition these come with standard errors, so the
departure from perfect calibration can be tested rather than eyeballed.

Expected calibration error is the weighted mean absolute gap between forecast
and observed frequency across bins. It is reported because it is the number the
machine-learning literature quotes (Guo et al., 2017), so it makes this study
comparable to that literature, but it is reported last: it is not a proper
score and it is sensitive to the binning, which is exactly why it should not
carry the argument alone.

Binning
-------
Quantile bins, not equal-width. Under a 9.2% base rate almost every forecast
falls below 0.2, so equal-width bins leave the upper bins nearly empty and
their observed frequencies become noise that the decomposition then reads as
unreliability. Quantile bins put comparable mass in each. The decomposition is
approximate under any binning, and the bin count is swept so the reader can see
how much of the result is the binning's doing.

Run:  python src/reliability.py
"""
import os
import sys
import json
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viz  # noqa: E402
from viz import BLUE, ORANGE, AQUA, REFERENCE, INK_SECONDARY, save  # noqa: E402
import models  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

IMG, RES = "images", "results"
BINS = 12
BIN_SWEEP = [5, 10, 12, 20, 50]
EPS = 1e-6

# The forecasts to audit, in the order the report discusses them.
SERIES = ["Persistence", "Logistic_regression", "Gradient_boosting",
          "Gradient_boosting_(Platt)", "Gradient_boosting_(isotonic)"]
LABELS = {"Persistence": "Persistence",
          "Logistic_regression": "Logistic regression",
          "Gradient_boosting": "Gradient boosting",
          "Gradient_boosting_(Platt)": "Gradient boosting (Platt)",
          "Gradient_boosting_(isotonic)": "Gradient boosting (isotonic)"}


# --------------------------------------------------------------------------
def brier_decomposition(y, p, bins=BINS):
    """Murphy's (1973) three-term decomposition, on quantile bins.

    Returns reliability (lower is better, 0 is perfect), resolution (higher is
    better) and uncertainty (a property of the sample, not of the forecast).
    The identity reliability - resolution + uncertainty = Brier holds up to the
    discretisation error introduced by binning, which is returned so it can be
    checked rather than assumed.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    n = len(y)
    base = y.mean()

    q = pd.qcut(pd.Series(p), bins, labels=False, duplicates="drop")
    df = pd.DataFrame({"p": p, "y": y, "q": q.to_numpy()})
    g = df.groupby("q", observed=True).agg(nk=("y", "size"), pk=("p", "mean"),
                                           ok=("y", "mean"))
    rel = float((g.nk * (g.pk - g.ok) ** 2).sum() / n)
    res = float((g.nk * (g.ok - base) ** 2).sum() / n)
    unc = float(base * (1 - base))
    brier = float(np.mean((p - y) ** 2))
    return {"brier": brier, "reliability": rel, "resolution": res,
            "uncertainty": unc, "n_bins_used": int(len(g)),
            "decomposition_residual": brier - (rel - res + unc)}


def calibration_slope_intercept(y, p):
    """Logistic recalibration: slope 1 and intercept 0 is perfect calibration.

    A slope below one is the signature of overconfidence. Standard errors come
    from the fit, so the departure can be tested; the test is reported as a
    Wald z against slope = 1, not against slope = 0, because slope = 0 is the
    hypothesis that the forecast carries no information at all and is not in
    question here.
    """
    import statsmodels.api as sm

    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    x = sm.add_constant(np.log(p / (1 - p)))
    fit = sm.Logit(np.asarray(y, dtype=float), x).fit(disp=0)
    a, b = float(fit.params[0]), float(fit.params[1])
    se_a, se_b = float(fit.bse[0]), float(fit.bse[1])
    from scipy.stats import norm
    z_slope = (b - 1.0) / se_b
    z_int = a / se_a
    return {"calibration_intercept": a, "intercept_se": se_a,
            "intercept_z_vs_0": z_int,
            "intercept_p": float(2 * norm.sf(abs(z_int))),
            "calibration_slope": b, "slope_se": se_b,
            "slope_z_vs_1": z_slope,
            "slope_p": float(2 * norm.sf(abs(z_slope)))}


def expected_calibration_error(y, p, bins=BINS):
    """Weighted mean and maximum absolute gap between forecast and outcome."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    q = pd.qcut(pd.Series(p), bins, labels=False, duplicates="drop")
    df = pd.DataFrame({"p": p, "y": y, "q": q.to_numpy()})
    g = df.groupby("q", observed=True).agg(nk=("y", "size"), pk=("p", "mean"),
                                           ok=("y", "mean"))
    gap = (g.pk - g.ok).abs()
    return {"ece": float((g.nk * gap).sum() / len(y)), "mce": float(gap.max())}


def audit(y, p, bins=BINS):
    out = {}
    out.update(brier_decomposition(y, p, bins))
    out.update(calibration_slope_intercept(y, p))
    out.update(expected_calibration_error(y, p, bins))
    out["mean_forecast"] = float(np.mean(p))
    out["observed_frequency"] = float(np.mean(y))
    # Forecasts of exactly 0 or 1 have infinite logits and must be clipped
    # before the recalibration fit, which biases the slope towards zero. Only
    # isotonic regression produces them, because it is a step function on the
    # calibration sample; the count is carried in the output so that its slope
    # is never compared with the others as though it were measured the same
    # way.
    p = np.asarray(p, dtype=float)
    out["n_saturated"] = int(((p <= EPS) | (p >= 1 - EPS)).sum())
    return out


# --------------------------------------------------------------------------
def fig_reliability_gap(y, preds, path=f"{IMG}/fig15_calibration_gap.png"):
    """Signed gap between forecast and observed frequency, by forecast decile.

    The reliability diagram in the interim plots observed against forecast, so
    the departure from the diagonal has to be judged by eye against a 45-degree
    line, and under a 9.2% base rate almost all the mass sits in the bottom
    corner where that judgement is hardest. Plotting the gap directly puts the
    perfect forecast on a horizontal line at zero and gives the whole vertical
    range to the error.
    """
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.axhline(0, color=REFERENCE, lw=1.0, ls=":")
    styles = [(BLUE, (None, None), "o"), (ORANGE, (5, 2), "s"),
              (AQUA, (1.5, 1.5), "^")]
    for (name, (c, dash, mk)) in zip(
            ["Gradient_boosting", "Gradient_boosting_(Platt)",
             "Gradient_boosting_(isotonic)"], styles):
        p = preds[name]
        q = pd.qcut(pd.Series(p), 12, labels=False, duplicates="drop")
        g = pd.DataFrame({"p": p, "y": y, "q": q.to_numpy()}).groupby(
            "q", observed=True).agg(pk=("p", "mean"), ok=("y", "mean"))
        ax.plot(g.pk, g.pk - g.ok, color=c, dashes=dash, marker=mk,
                markersize=4, lw=1.5, label=LABELS[name])
    ax.set_xscale("log")
    ax.set_xlabel("Mean forecast probability in bin (log scale)")
    ax.set_ylabel("Forecast $-$ observed frequency")
    ax.legend(loc="upper left")
    save(fig, path)


# --------------------------------------------------------------------------
def main():
    viz.use_report_style()
    os.makedirs(IMG, exist_ok=True); os.makedirs(RES, exist_ok=True)

    print("[1/4] loading the stored RQ1 test-period forecasts ...")
    d = np.load(f"{RES}/rq1_predictions.npz")
    y = d["y"]
    preds = {k: d[k] for k in SERIES}
    print(f"      {len(y):,} test hours, observed frequency {y.mean():.4f}")

    print("[2/4] calibration audit by forecast")
    rows = []
    for k in SERIES:
        rec = {"model": LABELS[k]}
        rec.update(audit(y, preds[k]))
        rows.append(rec)
    tab = pd.DataFrame(rows).round(6)
    tab.to_csv(f"{RES}/rq1_calibration_metrics.csv", index=False)
    show = ["model", "brier", "reliability", "resolution",
            "calibration_intercept", "calibration_slope", "slope_p", "ece"]
    print(tab[show].to_string(index=False))

    print("[3/4] sensitivity of the decomposition to the bin count")
    sweep = []
    for b in BIN_SWEEP:
        r = brier_decomposition(y, preds["Gradient_boosting"], b)
        sweep.append({"bins": b, "reliability": r["reliability"],
                      "resolution": r["resolution"],
                      "residual": r["decomposition_residual"]})
    sw = pd.DataFrame(sweep).round(8)
    sw.to_csv(f"{RES}/rq1_calibration_bin_sweep.csv", index=False)
    print(sw.to_string(index=False))

    print("[4/4] calibration by solar-cycle phase, and figure 15")
    X, yy, meta = models.assemble()
    _, _, (_, yte, mte) = models.split(X, yy, meta)
    if not np.array_equal(yte.to_numpy(), y):
        raise RuntimeError("test labels differ from results/rq1_predictions.npz")
    prows = []
    for phase, idx in mte.groupby("cycle_phase", observed=True).groups.items():
        m = mte.index.isin(idx)
        if m.sum() < 500 or y[m].sum() < 20:
            continue
        rec = {"phase": phase, "n": int(m.sum())}
        rec.update(audit(y[m], preds["Gradient_boosting"][m], bins=10))
        prows.append(rec)
    ph = pd.DataFrame(prows).round(6)
    ph.to_csv(f"{RES}/rq3_calibration_by_phase.csv", index=False)
    print(ph[["phase", "n", "observed_frequency", "reliability", "resolution",
              "calibration_slope", "ece"]].to_string(index=False))

    fig_reliability_gap(y, preds)

    summary = {
        "n_test_hours": int(len(y)),
        "observed_frequency": float(y.mean()),
        "gradient_boosting": tab[tab.model == "Gradient boosting"].iloc[0].to_dict(),
        "platt": tab[tab.model == "Gradient boosting (Platt)"].iloc[0].to_dict(),
        "isotonic": tab[tab.model == "Gradient boosting (isotonic)"].iloc[0].to_dict(),
    }
    with open(f"{RES}/rq1_calibration_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)


if __name__ == "__main__":
    main()
