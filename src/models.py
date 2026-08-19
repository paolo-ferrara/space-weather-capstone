"""
Forecast models for the 24-hour geomagnetic-storm problem.

Validation protocol
-------------------
Splits are strictly chronological: train 1996-2015, calibrate 2016-2019, test
2020-2025. No random resampling enters anywhere. Two hours whose label
windows overlap are not exchangeable draws, so shuffling rows would place a
near-duplicate of an evaluated hour into the fitting set. Fitting is kept off
the calibration period on the same logic that keeps it off the test period,
since a calibration map estimated on the rows that trained a model inherits
that model's optimism.

Imbalance is not handled by class weighting. Weighting improves ranking metrics
but shifts the predicted probability scale away from the observed frequency,
and this study is about calibrated probabilities feeding a cost-weighted
decision. Imbalance is therefore handled where it belongs: in the decision
threshold, swept later against an explicit cost model, while the probability
estimate itself is left proper and audited with the Brier score and a
reliability curve.

Run:  python src/models.py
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
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, roc_curve, precision_recall_curve)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viz  # noqa: E402
from viz import BLUE, ORANGE, AQUA, REFERENCE, INK_SECONDARY, save, series_style  # noqa: E402
from features import build_features  # noqa: E402
from solar_cycle import add_cycle_features, PHASES  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

CLEAN = "data/processed/omni2_clean_1996_2025.parquet"
IMG, RES = "images", "results"

TRAIN = ("1996-01-01", "2015-12-31 23:00")
CALIB = ("2016-01-01", "2019-12-31 23:00")
TEST = ("2020-01-01", "2025-12-31 23:00")

TARGET = "Y_kp5"
SEED = 42


# --------------------------------------------------------------------------
# data assembly
# --------------------------------------------------------------------------
def assemble(target=TARGET):
    """Design matrix, labels and the metadata the figures need.

    `target` is a parameter so the severe threshold (Kp >= 7) reuses this
    exactly rather than re-deriving it. The default reproduces the reported
    RQ1 results unchanged.
    """
    df = pd.read_parquet(CLEAN)
    df = add_cycle_features(df)
    X = build_features(df)
    y = df.loc[X.index, target]
    meta = df.loc[X.index, ["Kp", "Dst", "cycle_phase", "min_dst_24h"]]
    ok = y.notna()
    return X[ok], y[ok].astype(int), meta[ok]


def split(X, y, meta):
    def sl(a, b):
        m = (X.index >= a) & (X.index <= b)
        return X[m], y[m], meta[m]
    return sl(*TRAIN), sl(*CALIB), sl(*TEST)


# --------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------
def climatology(y_train, n):
    """Constant forecast at the training base rate: the reference every
    probabilistic model must beat, and the reference for the Brier skill score."""
    return np.full(n, y_train.mean())


def persistence(X_train, y_train, X_eval):
    """Current disturbance state, mapped to a probability on the training set.

    The naive operational rule is "assume tomorrow resembles today". Ranking
    hours by how disturbed the last 24 hours have been, then mapping that rank
    onto a probability with an isotonic fit over the training years, turns the
    rule into a probabilistic forecast, so it can be scored against the models
    on identical terms instead of only as a hard yes/no call.
    """
    s_tr = X_train["Kp_max24"].to_numpy()
    s_ev = X_eval["Kp_max24"].to_numpy()
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    ok = ~np.isnan(s_tr)
    iso.fit(s_tr[ok], y_train.to_numpy()[ok])
    s_ev = np.where(np.isnan(s_ev), np.nanmedian(s_tr), s_ev)
    return iso.predict(s_ev)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def brier_skill(y, p, p_ref):
    return 1 - brier_score_loss(y, p) / brier_score_loss(y, p_ref)


def evaluate(name, y, p, p_clim, feature_set, validation):
    return {
        "model": name,
        "feature_set": feature_set,
        "validation": validation,
        "n": len(y),
        "prevalence": round(float(np.mean(y)), 4),
        "ROC_AUC": round(roc_auc_score(y, p), 4),
        "PR_AUC": round(average_precision_score(y, p), 4),
        "Brier": round(brier_score_loss(y, p), 5),
        "BSS_vs_climatology": round(brier_skill(y, p, p_clim), 4),
    }


def reliability(y, p, bins=12):
    """Observed frequency against forecast probability, on quantile bins."""
    p = np.asarray(p)
    y = np.asarray(y)
    q = pd.qcut(pd.Series(p), bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"p": p, "y": y, "q": q.to_numpy()}).groupby("q", observed=True)
    return d["p"].mean().to_numpy(), d["y"].mean().to_numpy(), d.size().to_numpy()


# --------------------------------------------------------------------------
# RQ1 - calibrated probabilistic classification
# --------------------------------------------------------------------------
def run_rq1(tr, ca, te):
    (Xtr, ytr, _), (Xca, yca, _), (Xte, yte, mte) = tr, ca, te
    print(f"      train {Xtr.shape}  prevalence {ytr.mean():.4f}")
    print(f"      calib {Xca.shape}  prevalence {yca.mean():.4f}")
    print(f"      test  {Xte.shape}  prevalence {yte.mean():.4f}")

    p_clim_te = climatology(ytr, len(yte))
    preds = {"Climatology": p_clim_te,
             "Persistence": persistence(Xtr, ytr, Xte)}

    # Logistic regression: median imputation and scaling fitted on train only.
    lr = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, C=0.1, solver="lbfgs")),
    ])
    print("      fitting logistic regression ...")
    lr.fit(Xtr, ytr)
    preds["Logistic regression"] = lr.predict_proba(Xte)[:, 1]

    # Gradient boosting: consumes NaN natively, so no imputation is imposed on
    # the long gaps that the causal fill deliberately left open.
    gb = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=200, l2_regularization=1.0, random_state=SEED)
    print("      fitting gradient boosting ...")
    gb.fit(Xtr, ytr)
    preds["Gradient boosting"] = gb.predict_proba(Xte)[:, 1]

    # Post-hoc calibration fitted on the held-out 2016-2019 period. The
    # estimator is frozen first so that fitting the calibrator cannot refit or
    # cross-validate the underlying model on the calibration data.
    print("      calibrating on 2016-2019 (Platt and isotonic) ...")
    for method, label in [("sigmoid", "Platt"), ("isotonic", "isotonic")]:
        cal = CalibratedClassifierCV(FrozenEstimator(gb), method=method)
        cal.fit(Xca, yca)
        preds[f"Gradient boosting ({label})"] = cal.predict_proba(Xte)[:, 1]

    nfeat = Xtr.shape[1]
    rows = [evaluate(k, yte, v, p_clim_te,
                     f"{nfeat} engineered features"
                     if ("regression" in k or "boosting" in k)
                     else "trailing Kp only" if k == "Persistence" else "none (constant)",
                     "out-of-time 2020-2025")
            for k, v in preds.items()]
    perf = pd.DataFrame(rows)
    perf.to_csv(f"{RES}/rq1_model_performance.csv", index=False)
    np.savez_compressed(f"{RES}/rq1_predictions.npz",
                        y=yte.to_numpy(),
                        **{k.replace(" ", "_"): v for k, v in preds.items()})
    return perf, preds, yte, mte, gb, Xtr.columns


# --------------------------------------------------------------------------
# figures 9-11
# --------------------------------------------------------------------------
def fig_roc_pr(y, preds):
    curves = ["Persistence", "Logistic regression", "Gradient boosting (isotonic)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"wspace": 0.28})
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=REFERENCE, lw=1.0, ls=":")
    ax.text(0.55, 0.5, "no skill", size=7.5, color=INK_SECONDARY, rotation=32)
    for i, k in enumerate(curves):
        fpr, tpr, _ = roc_curve(y, preds[k])
        st = series_style(i)
        ax.plot(fpr, tpr, color=st["color"], dashes=st["dashes"],
                label=f"{k} ({roc_auc_score(y, preds[k]):.3f})")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", title="ROC-AUC", title_fontsize=8)

    ax = axes[1]
    base = float(np.mean(y))
    ax.axhline(base, color=REFERENCE, lw=1.0, ls=":")
    ax.text(0.02, base + 0.02, f"no skill = prevalence {base:.3f}", size=7.5,
            color=INK_SECONDARY)
    for i, k in enumerate(curves):
        pr, rc, _ = precision_recall_curve(y, preds[k])
        st = series_style(i)
        ax.plot(rc, pr, color=st["color"], dashes=st["dashes"],
                label=f"{k} ({average_precision_score(y, preds[k]):.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.legend(loc="upper right", title="PR-AUC", title_fontsize=8)
    save(fig, f"{IMG}/fig09_roc_pr.png")


def fig_reliability(y, preds):
    """Reliability with a sharpness panel.

    The reliability curve alone can be satisfied by a forecast that never
    leaves the base rate, which would be perfectly calibrated and operationally
    useless. The lower panel therefore shows how the forecasts are distributed,
    so reliability and sharpness are read together.
    """
    keys = ["Persistence", "Gradient boosting", "Gradient boosting (isotonic)"]
    hi = max(float(np.max(preds[k])) for k in keys)
    lim = min(1.0, np.ceil(hi * 10) / 10)

    fig, axes = plt.subplots(2, 1, figsize=(4.6, 4.9), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12})
    ax = axes[0]
    ax.plot([0, lim], [0, lim], color=REFERENCE, lw=1.0, ls=":")
    ax.text(lim * 0.66, lim * 0.70, "perfect calibration", size=7.5,
            color=INK_SECONDARY, rotation=38)
    for i, k in enumerate(keys):
        px, py, _ = reliability(y, preds[k])
        st = series_style(i)
        ax.plot(px, py, color=st["color"], dashes=st["dashes"],
                marker=st["marker"], ms=4, label=k)
    ax.set_ylabel("Observed frequency")
    ax.set_xlim(-0.01, lim + 0.01); ax.set_ylim(-0.01, lim + 0.01)
    ax.legend(loc="upper left")

    ax = axes[1]
    bins = np.linspace(0, lim, 36)
    for i, k in enumerate(keys):
        st = series_style(i)
        ax.hist(np.clip(preds[k], 0, lim), bins=bins, histtype="step",
                color=st["color"], lw=1.3, log=True)
    ax.set_xlabel("Forecast probability")
    ax.set_ylabel("Hours\n(log)")
    save(fig, f"{IMG}/fig10_reliability.png")


def fig_phase_skill(y, preds, meta):
    """RQ3: skill of the calibrated model by solar-cycle phase."""
    p = preds["Gradient boosting (isotonic)"]
    d = pd.DataFrame({"y": y.to_numpy(), "p": p,
                      "phase": meta["cycle_phase"].to_numpy(),
                      "month": meta.index.to_period("M").to_timestamp()})
    rows = []
    for (ph, mo), g in d.groupby(["phase", "month"], observed=True):
        if g["y"].nunique() < 2 or len(g) < 200:
            continue
        rows.append({"phase": ph, "month": mo,
                     "roc_auc": roc_auc_score(g["y"], g["p"]),
                     "brier": brier_score_loss(g["y"], g["p"]),
                     "n": len(g), "prevalence": g["y"].mean()})
    m = pd.DataFrame(rows)
    m.to_csv(f"{RES}/rq3_monthly_skill_by_phase.csv", index=False)

    present = [p_ for p_ in PHASES if p_ in set(m["phase"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"wspace": 0.30})
    for ax, (col, lab) in zip(axes, [("roc_auc", "Monthly ROC-AUC"),
                                     ("brier", "Monthly Brier score")]):
        data = [m.loc[m["phase"] == p_, col].to_numpy() for p_ in present]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                        medianprops=dict(color="#0b0b0b", lw=1.2),
                        flierprops=dict(marker="o", ms=2.5,
                                        markerfacecolor=REFERENCE,
                                        markeredgecolor="none"))
        for patch in bp["boxes"]:
            patch.set_facecolor(BLUE); patch.set_alpha(0.35)
            patch.set_edgecolor(BLUE); patch.set_linewidth(1.0)
        for w in bp["whiskers"] + bp["caps"]:
            w.set_color(BLUE); w.set_linewidth(0.9)
        ax.set_xticklabels([p_.capitalize() for p_ in present], size=8)
        ax.set_ylabel(lab)
        for i, p_ in enumerate(present):
            v = m.loc[m["phase"] == p_, col]
            ax.text(i + 1, ax.get_ylim()[1], f"n={len(v)}", ha="center",
                    va="bottom", size=7, color=INK_SECONDARY)
    save(fig, f"{IMG}/fig11_phase_skill.png")
    return m


# --------------------------------------------------------------------------
# RQ2 - drivers of storm severity
# --------------------------------------------------------------------------
def block_bootstrap_auc_test(y, p_model, p_ref, index, block="7D",
                             n_boot=1000, seed=SEED):
    """Test H0: the model's ROC-AUC does not exceed the reference's.

    Hourly forecasts are strongly autocorrelated. Drawing single rows with
    replacement would therefore pile up near-duplicates and shrink the standard
    error by a large factor. Contiguous blocks are drawn instead, preserving the
    dependence inside a storm while breaking it between storms. The test is
    paired: both forecasts are evaluated on the same resampled blocks, so the
    comparison is unaffected by which storms a given resample happens to draw.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p_model = np.asarray(p_model); p_ref = np.asarray(p_ref)
    keys = pd.Series(index).dt.to_period(
        "W" if block == "7D" else "M").astype(str).to_numpy()
    uniq = np.unique(keys)
    groups = {k: np.where(keys == k)[0] for k in uniq}

    observed = roc_auc_score(y, p_model) - roc_auc_score(y, p_ref)
    diffs = np.empty(n_boot)
    n_valid = 0
    for b in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([groups[k] for k in draw])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        diffs[n_valid] = (roc_auc_score(yb, p_model[idx])
                          - roc_auc_score(yb, p_ref[idx]))
        n_valid += 1
    diffs = diffs[:n_valid]
    # one-sided p-value for Ha: model > reference
    p_value = float((np.sum(diffs <= 0) + 1) / (n_valid + 1))
    return {"delta_auc": round(float(observed), 4),
            "ci_low": round(float(np.percentile(diffs, 2.5)), 4),
            "ci_high": round(float(np.percentile(diffs, 97.5)), 4),
            "p_value_one_sided": p_value,
            "n_blocks": int(len(uniq)), "n_resamples": n_valid}


def two_proportion_test(y, p_model, p_ref, threshold_mode="prevalence"):
    """Two-proportion z-test on accuracy, the design the sample-size plan assumed.

    Each forecast is converted to a decision at the threshold that matches the
    training prevalence, so both are compared as classifiers issuing the same
    number of alarms in expectation rather than at arbitrary cut-points.
    """
    y = np.asarray(y)
    thr_m = np.quantile(p_model, 1 - y.mean()) if threshold_mode == "prevalence" else 0.5
    thr_r = np.quantile(p_ref, 1 - y.mean()) if threshold_mode == "prevalence" else 0.5
    a1 = float(np.mean((p_model >= thr_m).astype(int) == y))
    a2 = float(np.mean((p_ref >= thr_r).astype(int) == y))
    n = len(y)
    pbar = (a1 + a2) / 2
    se = np.sqrt(2 * pbar * (1 - pbar) / n)
    z = (a1 - a2) / se
    from scipy.stats import norm
    return {"accuracy_model": round(a1, 4), "accuracy_reference": round(a2, 4),
            "n": n, "z": round(float(z), 2),
            "p_value_one_sided": float(norm.sf(z))}


def feature_block(f):
    """Map a feature name to the block it belongs to.

    The blocks are how the importance result is read: they answer where the
    signal at a 24-hour horizon comes from, which is the question the
    superposed-epoch analysis raised.
    """
    if f.endswith("_imputed"):
        return "missingness indicator"
    if "_rot27" in f:
        return "27-day recurrence"
    if any(f.endswith(f"_lag{L}") for L in [1, 3, 6, 12, 24]):
        return "lags"
    if any(s in f for s in ["_mean", "_max", "_min", "_std"]):
        return "trailing statistics" if "27d" not in f and "365d" not in f else "solar context"
    if any(f.endswith(f"_d{p}") for p in [1, 3, 6]):
        return "rates of change"
    if f in ("hour_sin", "hour_cos", "doy_sin", "doy_cos"):
        return "calendar"
    if f in ("ssn_trend",):
        return "solar context"
    return "raw drivers and coupling"


def feature_importance(model, X, y, n_sample=12000, top=20):
    """Permutation importance on a random subsample of the test period.

    Permutation is used rather than the split-count importances a tree ensemble
    reports internally, because those are biased towards high-cardinality
    features and are computed on the training data. Grouping the result by
    feature block additionally shows where the signal at a 24-hour horizon
    actually comes from, which is the question the superposed-epoch analysis
    raised.
    """
    from sklearn.inspection import permutation_importance
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), size=min(n_sample, len(X)), replace=False)
    r = permutation_importance(model, X.iloc[idx], y.iloc[idx], n_repeats=5,
                               random_state=SEED, scoring="roc_auc", n_jobs=-1)
    imp = (pd.DataFrame({"feature": X.columns,
                         "importance": r.importances_mean.round(5),
                         "sd": r.importances_std.round(5)})
           .sort_values("importance", ascending=False))

    imp["block"] = imp["feature"].map(feature_block)
    by_block = (imp.groupby("block")["importance"].sum()
                .sort_values(ascending=False).round(5))
    imp.head(top).to_csv(f"{RES}/rq1_feature_importance_top.csv", index=False)
    by_block.to_csv(f"{RES}/rq1_importance_by_block.csv")
    return imp.head(top), by_block


def fig_importance(top, by_block):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6),
                             gridspec_kw={"wspace": 0.62, "width_ratios": [1.25, 1]})
    ax = axes[0]
    t = top.head(12).iloc[::-1]
    ax.barh(range(len(t)), t["importance"], color=BLUE, height=0.66)
    ax.set_yticks(range(len(t))); ax.set_yticklabels(t["feature"], size=7.5)
    ax.set_xlabel("Drop in ROC-AUC when permuted")

    ax = axes[1]
    b = by_block.iloc[::-1]
    ax.barh(range(len(b)), b.values, color=AQUA, height=0.66)
    ax.set_yticks(range(len(b))); ax.set_yticklabels(b.index, size=7.5)
    ax.set_xlabel("Summed importance by block")
    for i, v in enumerate(b.values):
        ax.text(v, i, f" {v:.3f}", va="center", size=7, color=INK_SECONDARY)
    save(fig, f"{IMG}/fig12_importance.png")


def run_rq2(meta_tr, X_tr, meta_te, X_te):
    """OLS of the 24-hour minimum Dst on the physical drivers, with VIF.

    Restricted to the interpretable driver set rather than the full 302-column
    matrix: RQ2 asks which drivers matter and at what lead time, so the
    estimand is a coefficient, and a design matrix built from hundreds of
    collinear lags would make each coefficient uninterpretable.
    """
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    cols = ["Bs", "B_total", "speed", "density", "flow_press", "newell",
            "epsilon", "AE", "Kp", "Dst", "sunspot_R", "alfven_mach",
            "Bs_mean24", "speed_mean24", "AE_mean24", "Kp_rot27_mean24"]
    cols = [c for c in cols if c in X_tr.columns]

    d = pd.concat([X_tr[cols], meta_tr["min_dst_24h"]], axis=1).dropna()
    y = d.pop("min_dst_24h")
    Xs = (d - d.mean()) / d.std()          # standardized: comparable coefficients

    vif = pd.DataFrame({
        "variable": cols,
        "VIF": [round(variance_inflation_factor(Xs.to_numpy(), i), 2)
                for i in range(Xs.shape[1])]}).sort_values("VIF", ascending=False)

    model = sm.OLS(y, sm.add_constant(Xs)).fit()
    coef = pd.DataFrame({
        "variable": model.params.index,
        "beta_std": model.params.round(3).values,
        "std_err": model.bse.round(3).values,
        "t": model.tvalues.round(2).values,
        "p_value": model.pvalues.values,
        "ci_low": model.conf_int()[0].round(3).values,
        "ci_high": model.conf_int()[1].round(3).values,
    })
    coef["p_value"] = coef["p_value"].map(lambda v: f"{v:.3g}")
    coef = coef.merge(vif, on="variable", how="left")

    # honest out-of-time error, not the in-sample fit
    dte = pd.concat([X_te[cols], meta_te["min_dst_24h"]], axis=1).dropna()
    yte = dte.pop("min_dst_24h")
    Xte_s = (dte - d.mean()) / d.std()
    pred = model.predict(sm.add_constant(Xte_s))
    mae = float(np.mean(np.abs(yte - pred)))
    rmse = float(np.sqrt(np.mean((yte - pred) ** 2)))
    r2_oos = 1 - np.sum((yte - pred) ** 2) / np.sum((yte - yte.mean()) ** 2)

    coef.to_csv(f"{RES}/rq2_ols_coefficients.csv", index=False)
    stats = {"n_train": int(len(y)), "n_test": int(len(yte)),
             "R2_in_sample": round(float(model.rsquared), 4),
             "adj_R2_in_sample": round(float(model.rsquared_adj), 4),
             "F": round(float(model.fvalue), 1),
             "MAE_out_of_time_nT": round(mae, 2),
             "RMSE_out_of_time_nT": round(rmse, 2),
             "R2_out_of_time": round(float(r2_oos), 4),
             "max_VIF": float(vif["VIF"].max())}
    with open(f"{RES}/rq2_summary.json", "w") as f:
        json.dump(stats, f, indent=2)
    return coef, stats


def main():
    viz.use_report_style()
    os.makedirs(IMG, exist_ok=True); os.makedirs(RES, exist_ok=True)

    print("[1/7] assembling design matrix ...")
    X, y, meta = assemble()
    print(f"      {X.shape[0]:,} labelled hours x {X.shape[1]} features")
    tr, ca, te = split(X, y, meta)

    print("[2/7] RQ1 - calibrated probabilistic classification")
    perf, preds, yte, mte, gb, feat_names = run_rq1(tr, ca, te)
    print("\n" + perf.to_string(index=False) + "\n")

    print("[3/7] figures 9-11")
    fig_roc_pr(yte, preds)
    fig_reliability(yte, preds)
    phase_skill = fig_phase_skill(yte, preds, mte)

    print("[4/7] RQ1 - hypothesis tests against the naive references")
    tests = {}
    for ref in ["Persistence", "Climatology"]:
        tests[f"AUC: Gradient boosting vs {ref} (block bootstrap)"] =             block_bootstrap_auc_test(yte, preds["Gradient boosting"],
                                     preds[ref], yte.index)
        tests[f"Accuracy: Gradient boosting vs {ref} (two-proportion z)"] =             two_proportion_test(yte, preds["Gradient boosting"], preds[ref])
    with open(f"{RES}/rq1_hypothesis_tests.json", "w") as f:
        json.dump(tests, f, indent=2)
    print(json.dumps(tests, indent=2))

    print("[5/7] RQ1 - permutation importance")
    top, by_block = feature_importance(gb, te[0], te[1])
    fig_importance(top, by_block)
    print(top.head(12).to_string(index=False))
    print("\nimportance by feature block:\n" + by_block.to_string())

    print("[6/7] RQ2 - drivers of storm severity")
    coef, stats = run_rq2(tr[2], tr[0], te[2], te[0])
    print(coef.to_string(index=False))
    print(json.dumps(stats, indent=2))

    print("[7/7] RQ3 - skill dispersion by phase")
    summ = (phase_skill.groupby("phase", observed=True)
            .agg(n_months=("roc_auc", "size"), mean_auc=("roc_auc", "mean"),
                 sd_auc=("roc_auc", "std"), mean_brier=("brier", "mean"))
            .round(4))
    print(summ.to_string())
    summ.to_csv(f"{RES}/rq3_phase_skill_summary.csv")


if __name__ == "__main__":
    main()
