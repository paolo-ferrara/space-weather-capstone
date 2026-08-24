"""
RQ3 across the whole record: rolling-origin evaluation, 1996-2025.

Why this exists
---------------
The reported skill figures come from one out-of-time window, 2020-2025. That
window covers the rise and the maximum of cycle 25 and nothing else, so the four
solar-cycle phases enter it with 5, 24, 17 and 12 qualifying months and the
minimum phase is far too thin to carry a group mean. A one-way analysis of
variance on those groups would be arithmetic without evidence behind it, which
is why the formal RQ3 test was held back.

A rolling origin fixes the coverage problem rather than the sample-size problem
alone. Each test year is forecast by a model that saw only years before it, so
every monthly score is genuinely out of sample, and stacking twenty-one such
years reaches every phase of cycles 23, 24 and 25.

This is a robustness analysis and it does NOT replace the fixed window
----------------------------------------------------------------------
The headline numbers stay where they are. Two reasons, and both matter. The
2020-2025 results have already been read and commented on, so moving them all at
once would leave nothing stable to compare against. And a rolling origin answers
a different question: not "how well does this forecast do" but "how much does
that answer move as the training span and the regime change". Report it beside
the fixed window, never in place of it.

The protocol, held identical to the reported one
------------------------------------------------
A test year T is forecast by a model fitted on everything from 1996 up to the
end of T-3, with T-2 and T-1 reserved for calibration, and scoring happens on
that one year and nothing else. Training expands instead of sliding, because an
operator retraining a live forecast would use everything available, and because
an expanding span lets the later origins carry training sets comparable to the
twenty years behind the reported result. Seven years of training is required
before an origin qualifies, which puts the first test year at 2005 and gives
twenty-one origins through 2025.

Everything else is imported from `models.py` and not re-derived: the same
assembly path, the same 386 features, the same estimator settings, the same
seed, the same isotonic calibration on the held-out window, and the same rule
for whether a month qualifies to be scored.

Logistic regression is left out here on purpose. RQ3 asks how the reliability
and the skill of *the* forecast move across the cycle, and the forecast the
study reports is the gradient-boosted ensemble. Fitting a second estimator at
every origin would roughly double a run already measured in hours and would
answer a question nobody asked.

The dependence problem, stated rather than buried
--------------------------------------------------
Monthly scores are not independent draws. Months inside one phase run are
adjacent in time, phases arrive in contiguous blocks, and consecutive origins
share nearly all of their training data. An analysis of variance over ~250
monthly values therefore treats far more evidence as present than the record
holds, which is the same error corrected for RQ1 and RQ2 in `inference.py`.

Three tests are reported for that reason. The planned one runs over qualifying
months. The first sensitivity collapses each origin-year and phase to a single
mean, so no year speaks twice for a phase, and it is much closer to independent.
Quote them together. Where they disagree the honest reading is the conservative
one.

A month is only scorable when it holds both classes, and that rule does not fall
evenly across the cycle: near solar minimum roughly 46% of months contain no
storm at all, against 16% in the declining phase. Monthly phase means are
therefore conditioned on the months that had an event, which flatters the quiet
phases by dropping their quietest months. The second sensitivity removes that
selection by pooling every hour of one phase within one test year and scoring it
once, so a phase-year survives whenever it holds a single storm rather than
needing one in each month.

Predictions are written to results/rq3_rolling_predictions.parquet, so any
further analysis can be redone without refitting twenty-one models.

Run:  python -u src/rolling_origin.py     (expect roughly 1 to 2 hours)
"""
import os
import sys
import json
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viz  # noqa: E402,F401  (imported for its rcParams side effect)
from viz import BLUE, ORANGE, AQUA, REFERENCE, INK_SECONDARY, save  # noqa: E402
from solar_cycle import PHASES  # noqa: E402
import models  # noqa: E402
from models import assemble, climatology, persistence, brier_skill, SEED  # noqa: E402

RES, IMG = "results", "images"

# An origin needs this much training history before it is allowed to forecast.
MIN_TRAIN_YEARS = 7
CALIB_YEARS = 2
FIRST_RECORD_YEAR = 1996
LAST_RECORD_YEAR = 2025

# Identical to models.fig_phase_skill, so a month qualifies here exactly when it
# qualifies there. Changing either without the other silently makes the two
# results incomparable.
MIN_HOURS_PER_MONTH = 200


def origins():
    """Test years, with the train and calibration spans each one implies."""
    out = []
    first_test = FIRST_RECORD_YEAR + MIN_TRAIN_YEARS + CALIB_YEARS
    for t in range(first_test, LAST_RECORD_YEAR + 1):
        out.append({
            "test_year": t,
            "train": (f"{FIRST_RECORD_YEAR}-01-01",
                      f"{t - CALIB_YEARS - 1}-12-31 23:00"),
            "calib": (f"{t - CALIB_YEARS}-01-01", f"{t - 1}-12-31 23:00"),
            "test": (f"{t}-01-01", f"{t}-12-31 23:00"),
        })
    return out


def window(X, y, meta, span):
    m = (X.index >= span[0]) & (X.index <= span[1])
    return X[m], y[m], meta[m]


def fit_one(Xtr, ytr, Xca, yca, Xte):
    """The reported estimator and the reported calibration, at one origin."""
    gb = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=200, l2_regularization=1.0, random_state=SEED)
    gb.fit(Xtr, ytr)
    cal = CalibratedClassifierCV(FrozenEstimator(gb), method="isotonic")
    cal.fit(Xca, yca)
    return cal.predict_proba(Xte)[:, 1]


def monthly_scores(y, p, meta, test_year):
    """One row per qualifying calendar month, tagged with its phase."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p),
                      "phase": meta["cycle_phase"].to_numpy(),
                      "month": meta.index.to_period("M").to_timestamp()})
    rows = []
    for (ph, mo), g in d.groupby(["phase", "month"], observed=True):
        if g["y"].nunique() < 2 or len(g) < MIN_HOURS_PER_MONTH:
            continue
        rows.append({"test_year": test_year, "phase": ph, "month": mo,
                     "roc_auc": roc_auc_score(g["y"], g["p"]),
                     "brier": brier_score_loss(g["y"], g["p"]),
                     "n": len(g), "prevalence": g["y"].mean()})
    return rows


def phase_year_scores(preds):
    """One ROC-AUC per test year and phase, pooling every hour of that phase.

    Scoring a whole phase-year rather than each of its months removes the
    selection that the monthly rule imposes, because a phase-year is scorable as
    soon as it holds one storm rather than needing one every month.
    """
    rows = []
    for (yr, ph), g in preds.groupby(["test_year", "phase"], observed=True):
        if g["y"].nunique() < 2 or len(g) < MIN_HOURS_PER_MONTH:
            continue
        rows.append({"test_year": int(yr), "phase": ph,
                     "roc_auc": roc_auc_score(g["y"], g["p"]),
                     "brier": brier_score_loss(g["y"], g["p"]),
                     "n": len(g), "prevalence": float(g["y"].mean())})
    return pd.DataFrame(rows)


def month_eligibility(preds):
    """How many months each phase loses to the both-classes rule, and why."""
    d = preds.copy()
    d["month"] = d.index.to_period("M").to_timestamp()
    rows = []
    for (ph, mo), g in d.groupby(["phase", "month"], observed=True):
        rows.append({"phase": ph, "storms": int(g["y"].sum()),
                     "hours": len(g),
                     "qualifies": bool(g["y"].nunique() >= 2
                                       and len(g) >= MIN_HOURS_PER_MONTH)})
    t = pd.DataFrame(rows)
    out = (t.groupby("phase")
             .agg(months=("qualifies", "size"),
                  qualifying=("qualifies", "sum"),
                  months_without_a_storm=("storms", lambda v: int((v == 0).sum())))
             .reindex([p for p in PHASES if p in set(t["phase"])]))
    out["dropped_pct"] = (100 * (1 - out["qualifying"] / out["months"])).round(1)
    return out


def eta_squared(groups):
    """Proportion of variance between groups, the effect size RQ3 asks for."""
    allv = np.concatenate(groups)
    grand = allv.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((allv - grand) ** 2).sum()
    return float(ss_between / ss_total) if ss_total > 0 else float("nan")


def anova_block(frame, value="roc_auc", label=""):
    """One-way ANOVA, eta squared and Tukey, over whatever rows are handed in."""
    present = [p for p in PHASES if (frame["phase"] == p).sum() >= 2]
    groups = [frame.loc[frame["phase"] == p, value].to_numpy() for p in present]
    if len(groups) < 2:
        return None
    f, p_val = stats.f_oneway(*groups)
    tukey = pairwise_tukeyhsd(frame.loc[frame["phase"].isin(present), value],
                              frame.loc[frame["phase"].isin(present), "phase"])
    pairs = []
    for row in tukey.summary().data[1:]:
        pairs.append({"group1": row[0], "group2": row[1],
                      "mean_diff": float(row[2]), "p_adj": float(row[3]),
                      "ci_low": float(row[4]), "ci_high": float(row[5]),
                      "reject": bool(row[6])})
    return {
        "label": label,
        "n_observations": int(sum(len(g) for g in groups)),
        "n_per_phase": {p: int(len(g)) for p, g in zip(present, groups)},
        "mean_per_phase": {p: round(float(g.mean()), 4)
                           for p, g in zip(present, groups)},
        "sd_per_phase": {p: round(float(g.std(ddof=1)), 4)
                         for p, g in zip(present, groups)},
        "F": round(float(f), 4),
        "p_value": float(p_val),
        "eta_squared": round(eta_squared(groups), 4),
        "tukey": pairs,
    }


def fig_rolling(monthly, path=None):
    """Left: skill by phase over the whole record. Right: what one fixed window
    could see, against what twenty-one origins reach.

    The right panel sizes each marker by the number of months behind it. Without
    that, 2020 reads as an exceptional year when it rests on a single scorable
    month: near solar minimum most months hold no storm and cannot be scored at
    all, which is the same selection the eligibility table records.
    """
    path = path or f"{IMG}/fig18_rolling_origin.png"
    present = [p for p in PHASES if p in set(monthly["phase"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3),
                             gridspec_kw={"wspace": 0.34, "width_ratios": [1, 1.3]})

    ax = axes[0]
    data = [monthly.loc[monthly["phase"] == p, "roc_auc"].to_numpy() for p in present]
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
    ax.set_xticklabels([p.capitalize() for p in present], size=8)
    ax.set_ylabel("Monthly ROC-AUC")
    ax.set_ylim(0.25, 1.06)
    for i, p in enumerate(present):
        v = monthly.loc[monthly["phase"] == p, "roc_auc"]
        ax.text(i + 1, 1.02, f"n={len(v)}", ha="center", va="bottom", size=7,
                color=INK_SECONDARY)

    ax = axes[1]
    yearly = monthly.groupby("test_year")["roc_auc"].agg(["mean", "count"])
    ax.axvspan(2019.5, 2025.5, color=ORANGE, alpha=0.12, lw=0)
    ax.plot(yearly.index, yearly["mean"], color=BLUE, lw=1.1, zorder=2)
    ax.scatter(yearly.index, yearly["mean"], s=6 + 4.0 * yearly["count"],
               color=BLUE, alpha=0.55, edgecolor=BLUE, linewidth=0.7, zorder=3)
    ax.axhline(monthly["roc_auc"].mean(), color=REFERENCE, lw=1.0, ls=":", zorder=1)
    thin = yearly[yearly["count"] <= 3]
    for yr, row in thin.iterrows():
        ax.annotate(f"{int(row['count'])} month" + ("s" if row["count"] > 1 else ""),
                    (yr, row["mean"]), textcoords="offset points", xytext=(0, -11),
                    ha="center", va="top", size=6.5, color=INK_SECONDARY)
    ax.set_xlabel("Test year")
    ax.set_ylabel("Mean monthly ROC-AUC")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.02 * (hi - lo), hi + 0.07 * (hi - lo))
    ax.text(2025.4, ax.get_ylim()[1], "the reported test window", ha="right",
            va="top", size=6.5, color=INK_SECONDARY)
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], color=BLUE, lw=1.1, marker="o", ms=4,
               label="Yearly mean, marker area by months scored"),
        Line2D([], [], color=REFERENCE, lw=1.0, ls=":",
               label="Mean over all 21 origins")],
        fontsize=6.5, frameon=False, loc="lower left",
        borderaxespad=0.2, handlelength=1.8)

    fig.subplots_adjust(bottom=0.17, top=0.93, left=0.085, right=0.985)
    save(fig, path)
    return path


def main():
    t0 = time.time()
    log = []

    def say(msg):
        print(msg, flush=True)
        log.append(msg)

    say("Rolling-origin evaluation for RQ3")
    say("=" * 72)
    say("This is a robustness analysis. It does not replace the fixed")
    say("2020-2025 window, which remains the source of every reported figure.")
    say("")

    say("[1/4] assembling the design matrix once, then slicing it per origin")
    X, y, meta = assemble()
    say(f"      {X.shape[0]:,} labelled hours x {X.shape[1]} features")

    plan = origins()
    say(f"      {len(plan)} origins, test years {plan[0]['test_year']} "
        f"to {plan[-1]['test_year']}")
    say("")

    say("[2/4] fitting one model per origin")
    monthly_rows, per_origin, pred_frames = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k, o in enumerate(plan, 1):
            ts = time.time()
            Xtr, ytr, _ = window(X, y, meta, o["train"])
            Xca, yca, _ = window(X, y, meta, o["calib"])
            Xte, yte, mte = window(X, y, meta, o["test"])
            if len(yte) == 0 or yte.nunique() < 2:
                say(f"      {o['test_year']}: skipped, no usable labels")
                continue

            p = fit_one(Xtr, ytr, Xca, yca, Xte)
            p_clim = climatology(ytr, len(yte))
            p_pers = persistence(Xtr, ytr, Xte)

            auc = roc_auc_score(yte, p)
            rows = monthly_scores(yte, p, mte, o["test_year"])
            monthly_rows.extend(rows)
            pred_frames.append(pd.DataFrame({
                "test_year": o["test_year"],
                "y": yte.to_numpy(),
                "p": p,
                "phase": mte["cycle_phase"].to_numpy(),
            }, index=Xte.index))
            per_origin.append({
                "test_year": o["test_year"],
                "train_end": o["train"][1][:4],
                "n_train": int(len(ytr)),
                "n_test": int(len(yte)),
                "prevalence_train": round(float(ytr.mean()), 4),
                "prevalence_test": round(float(yte.mean()), 4),
                "roc_auc": round(float(auc), 4),
                "roc_auc_persistence": round(float(roc_auc_score(yte, p_pers)), 4),
                "brier": round(float(brier_score_loss(yte, p)), 5),
                "bss_vs_climatology": round(float(brier_skill(yte, p, p_clim)), 4),
                "qualifying_months": len(rows),
                "fit_seconds": round(time.time() - ts, 1),
            })
            say(f"      {o['test_year']}: train {len(ytr):>7,}h  "
                f"test {len(yte):>6,}h  ROC-AUC {auc:.4f}  "
                f"persistence {roc_auc_score(yte, p_pers):.4f}  "
                f"{len(rows)} months  [{time.time() - ts:.0f}s]  "
                f"({k}/{len(plan)})")

    monthly = pd.DataFrame(monthly_rows)
    origins_df = pd.DataFrame(per_origin)
    preds = pd.concat(pred_frames)
    preds.to_parquet(f"{RES}/rq3_rolling_predictions.parquet")
    monthly.to_csv(f"{RES}/rq3_rolling_monthly_skill.csv", index=False)
    origins_df.to_csv(f"{RES}/rq3_rolling_by_origin.csv", index=False)
    say("")

    say("[3/4] coverage gained, against the single fixed window")
    cov = (monthly.groupby("phase")
           .agg(months=("roc_auc", "size"),
                mean_auc=("roc_auc", "mean"),
                sd_auc=("roc_auc", "std"),
                mean_brier=("brier", "mean"),
                mean_prevalence=("prevalence", "mean"))
           .reindex([p for p in PHASES if p in set(monthly["phase"])])
           .round(4))
    fixed = monthly[monthly["test_year"] >= 2020].groupby("phase").size()
    cov["months_in_fixed_window"] = fixed.reindex(cov.index).fillna(0).astype(int)
    cov.to_csv(f"{RES}/rq3_rolling_by_phase.csv")
    say(cov.to_string())
    say("")

    say("[4/4] the formal test RQ3 asks for, and its sensitivity")
    planned = anova_block(monthly, "roc_auc", "planned: one observation per qualifying month")

    # One value per origin-year and phase, so no year speaks twice for a phase.
    collapsed = (monthly.groupby(["test_year", "phase"], observed=True)["roc_auc"]
                 .mean().reset_index())
    sens = anova_block(collapsed, "roc_auc",
                       "sensitivity A: mean of the qualifying months, per origin-year and phase")

    # Pooled, which is the version free of the monthly selection effect.
    pooled = phase_year_scores(preds)
    pooled.to_csv(f"{RES}/rq3_rolling_phase_year.csv", index=False)
    sens_pooled = anova_block(pooled, "roc_auc",
                              "sensitivity B: one pooled score per origin-year and phase")

    elig = month_eligibility(preds)
    elig.to_csv(f"{RES}/rq3_rolling_month_eligibility.csv")
    say("      month eligibility, the selection the monthly rule imposes:")
    say(elig.to_string())
    say("")

    out = {
        "design": {
            "protocol": "expanding origin; train 1996 to T-3, calibrate T-2 to T-1, test T",
            "min_train_years": MIN_TRAIN_YEARS,
            "calib_years": CALIB_YEARS,
            "n_origins": int(len(origins_df)),
            "test_years": [int(v) for v in origins_df["test_year"]],
            "estimator": "gradient boosting, isotonic calibration, settings as models.py",
            "status": "robustness analysis; the fixed 2020-2025 window remains the "
                      "source of every reported headline figure",
        },
        "month_eligibility": json.loads(elig.reset_index().to_json(orient="records")),
        "anova_roc_auc": planned,
        "anova_roc_auc_sensitivity_a": sens,
        "anova_roc_auc_sensitivity_b_pooled": sens_pooled,
    }
    with open(f"{RES}/rq3_rolling_anova.json", "w") as f:
        json.dump(out, f, indent=2)

    for name, block in (("planned", planned), ("sensitivity A", sens),
                        ("sensitivity B", sens_pooled)):
        if block is None:
            say(f"      {name}: not computed, fewer than two phases have "
                f"enough observations")
            say("")
            continue
        say(f"      {block['label']}")
        say(f"        n = {block['n_observations']}  per phase "
            f"{block['n_per_phase']}")
        say(f"        means {block['mean_per_phase']}")
        say(f"        F = {block['F']}  p = {block['p_value']:.4g}  "
            f"eta squared = {block['eta_squared']}")
        rejected = [t for t in block["tukey"] if t["reject"]]
        if rejected:
            for t in rejected:
                say(f"        Tukey {t['group1']} vs {t['group2']}: "
                    f"diff {t['mean_diff']:+.4f} "
                    f"[{t['ci_low']:+.4f}, {t['ci_high']:+.4f}] "
                    f"p adj {t['p_adj']:.4f}")
        else:
            say("        Tukey: no pair separates after adjustment")
        say("")

    say(f"wrote {fig_rolling(monthly)}")
    say(f"total {time.time() - t0:.0f}s")

    with open(f"{RES}/rq3_rolling_run_log.txt", "w") as f:
        f.write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
