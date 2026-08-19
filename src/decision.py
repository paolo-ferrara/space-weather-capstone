"""
RQ4 - the cost-weighted decision layer.

A calibrated probability is not yet a decision. This module supplies the step
between them: an explicit cost model for the high-latitude flight-operations
choice, the threshold that minimises expected cost under that model, and the
value the forecast delivers relative to the naive policies an operations centre
could follow without any model at all.

The cost-loss model
-------------------
At each decision point the operator either mitigates, at a known cost C per
exposed flight, or proceeds and risks a loss L if disturbance materialises.
Mitigating costs C whether or not the storm arrives; proceeding costs nothing
if it does not and L if it does. Expected cost is therefore C for the action
and p.L for the inaction, so acting is optimal exactly when p > C/L. The whole
economics collapses to the single ratio r = C/L, and the cost-optimal
probability threshold is r itself (Murphy, 1977; Richardson, 2000).

This is why the analysis sweeps r instead of asserting one loss figure. The
empirical anchor for C is the US$8,600 that Li et al. (2026) attribute to a
single diverted crossing, while no source gives L at flight level, and
inventing one would place a fabricated number beneath every result. Sweeping r instead makes the unknown an axis: the reader
sees the whole plausible range and locates their own operation on it. The same
sweep, normalised differently, is the decision curve of Vickers and Elkin
(2006), so the meteorological cost-loss literature and the clinical
decision-analytic literature are reported here as the two faces of one object.

Why the threshold is chosen on the calibration period
-----------------------------------------------------
The cost-optimal threshold is a parameter like any other. Selecting it on the
test period would let the evaluation data set the policy it then scores, which
is leakage of the ordinary kind and would inflate every figure below. The
threshold is therefore fitted on 2016-2019, the same held-out period that
carries the post-hoc calibration maps, and applied unchanged to 2020-2025.

This matters more here than it usually would. The calibration period runs at
7.04% prevalence against the test period's 9.21%, and that base-rate shift is
what defeated post-hoc calibration in RQ1. The same shift moves the empirical
cost-optimal threshold, so the gap between the threshold fitted on 2016-2019
and the theoretical optimum r is not noise: it is the RQ1 calibration finding
reappearing in the currency the operator actually cares about.

The unit of analysis is one exposed flight
------------------------------------------
Costs are reported per exposed flight, not per hour of record. One flight makes
one mitigate-or-proceed decision, taken at its own departure hour and covering
the 24-hour window the forecast describes. Averaging over every hour of the
test period is therefore not a count of 52,584 independent decisions; it is the
expected cost of a single flight whose departure hour is unknown, which is the
quantity an operator planning a schedule actually needs.

Stating the unit this way also disposes of an artefact. Sub-sampling the record
at a fixed cadence, say one decision each midnight, silently selects a
non-representative slice: the prevalence of the midnight hours is 10.09%
against 9.21% for the record as a whole, because geomagnetic disturbance has a
universal-time dependence. Averaging over all departure hours removes the
choice of decision hour from the result. `cadence_mask` retains the fixed-hour
view as a robustness check, and the spread across cadences is reported so the
artefact is visible rather than buried.

What the cadence does still govern is the number of genuinely independent
decisions, and hence the width of every interval. That is handled where it
belongs, in the weekly block bootstrap used for the RQ1 hypothesis tests, not
by pretending each hour is a fresh decision.

A coincidence that must not be read as a result
-----------------------------------------------
Under the cost-loss model the value of any forecast is structurally greatest
when r sits at the climatological base rate, since that is the point at which
neither constant policy holds an advantage and a forecast has most to add. The
base case r = .10 lands within a whisker of the .0921 prevalence measured over
the test years, so the
headline value score is close to the largest this forecast could report on any
cost ratio. The coincidence is arithmetical, not evidential: it follows from
anchoring C at Li et al. (2026) and choosing a ten-fold loss multiple, and it
would move if either changed. The sweep is therefore the result, and the single
base-case number is an illustration of it.


Run:  python src/decision.py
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
SEED = 42

# Cost of the protective action: one re-route to a lower latitude, taken from
# the reconstruction of 12 transatlantic diversions in the May 2024 event
# (Li et al., 2026). This is the only monetary quantity drawn from a source.
COST_MITIGATION_USD = 8600.0

# The loss L is unknown at flight level, so it enters only through r = C/L.
# r = .10 means an unmitigated storm-affected crossing costs ten times a
# planned re-route; the sweep carries the result across the plausible range.
BASE_COST_RATIO = 0.10
COST_RATIOS = [0.02, 0.05, 0.10, 0.20, 0.33, 0.50]

# Cadence 1 means every hour of the record contributes, which is how the cost
# of a flight with an unknown departure hour is obtained. The coarser cadences
# exist only to show that the fixed-hour view does not change the conclusion.
CADENCES_H = [1, 6, 24]
REPORTED_CADENCE_H = 1

# Illustrative exposure used only to express the per-flight saving as an annual
# figure. It is not a traffic statistic and no source is claimed for it; it is
# set to the scale of the Li et al. (2026) episode so the arithmetic is
# transparent and the reader can substitute their own fleet.
ILLUSTRATIVE_FLIGHTS_PER_DAY = 12

THRESHOLD_GRID = np.linspace(0.001, 0.999, 999)


# --------------------------------------------------------------------------
# probabilities on both held-out periods
# --------------------------------------------------------------------------
def forecasts():
    """Model and persistence probabilities on the calibration and test periods.

    The gradient-boosting model is refitted here rather than loaded, because
    `results/rq1_predictions.npz` stores test-period probabilities only and the
    decision threshold must be fitted on the calibration period. The refit is
    checked against the stored array: the pipeline is deterministic, so any
    difference would mean the modelling code has drifted since the reported
    results were produced, and the check fails loudly rather than silently
    costing a policy that no longer corresponds to the published model.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    X, y, meta = models.assemble()
    tr, ca, te = models.split(X, y, meta)
    (Xtr, ytr, _), (Xca, yca, _), (Xte, yte, mte) = tr, ca, te

    gb = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=200, l2_regularization=1.0, random_state=models.SEED)
    gb.fit(Xtr, ytr)

    p_ca = gb.predict_proba(Xca)[:, 1]
    p_te = gb.predict_proba(Xte)[:, 1]

    stored = np.load(f"{RES}/rq1_predictions.npz")
    if not np.array_equal(yte.to_numpy(), stored["y"]):
        raise RuntimeError("test labels differ from results/rq1_predictions.npz")
    drift = float(np.max(np.abs(p_te - stored["Gradient_boosting"])))
    if drift > 0:
        raise RuntimeError(
            f"refitted model differs from the stored RQ1 predictions by {drift:.2e}; "
            "re-run src/models.py before costing a policy against it")
    print(f"      refit reproduces the stored RQ1 predictions exactly (max |diff| = {drift:.1e})")

    return {
        "calib": {"y": yca.to_numpy(), "model": p_ca,
                  "persistence": models.persistence(Xtr, ytr, Xca),
                  "index": yca.index},
        "test": {"y": yte.to_numpy(), "model": p_te,
                 "persistence": models.persistence(Xtr, ytr, Xte),
                 "index": yte.index, "meta": mte},
        "train_base_rate": float(ytr.mean()),
    }


# --------------------------------------------------------------------------
# the cost model
# --------------------------------------------------------------------------
def expected_cost(y, act, cost_ratio, cost=COST_MITIGATION_USD):
    """Mean cost per decision, in dollars, under the cost-loss model.

    Acting costs `cost` whatever happens; not acting costs `cost / cost_ratio`
    when the event occurs and nothing when it does not.
    """
    y = np.asarray(y).astype(bool)
    act = np.asarray(act).astype(bool)
    loss = cost / cost_ratio
    return float((act.sum() * cost + (~act & y).sum() * loss) / len(y))


def reference_costs(y, cost_ratio, cost=COST_MITIGATION_USD):
    """The reference points every policy is read against.

    `climate` is the better of the two constant policies **as evaluated on the
    period being scored**, so it is the best a forecast-free operator could
    have done with hindsight. That is the harder benchmark on purpose. An
    operator who had to settle on one constant policy from history alone could
    settle on the wrong one, and crediting the model for that mistake would
    flatter it. `perfect` is the cost of acting exactly on the events
    that occur, the floor no forecast can go below.
    """
    s = float(np.mean(y))
    loss = cost / cost_ratio
    always, never = cost, s * loss
    return {"always_mitigate": always, "never_mitigate": never,
            "climate": min(always, never), "perfect": s * cost, "base_rate": s}


def value_score(y, act, cost_ratio, cost=COST_MITIGATION_USD):
    """Fraction of the attainable saving that the policy actually captures.

    1.0 is perfect foresight, 0.0 is no better than the best constant policy,
    and negative means the forecast has made the operator worse off than
    ignoring it. This is the meteorological value score (Richardson, 2000): it
    is the natural scale here because it is bounded and unit-free, so a single
    number carries across the whole sweep of r.
    """
    ref = reference_costs(y, cost_ratio, cost)
    denom = ref["climate"] - ref["perfect"]
    if denom <= 0:
        return float("nan")
    return float((ref["climate"] - expected_cost(y, act, cost_ratio, cost)) / denom)


def net_benefit(y, p, thresholds=THRESHOLD_GRID):
    """Decision curve of Vickers and Elkin (2006), in events per decision.

    False alarms are discounted by the threshold odds t/(1-t), the same
    exchange rate the cost ratio applies inside `expected_cost`, so at t = r
    the two criteria order policies identically. It sits beside the dollar
    figures because it rests on no monetary assumption whatever, which keeps
    the result legible even for someone unconvinced by the US$8,600 anchor.
    """
    y = np.asarray(y).astype(bool)
    n = len(y)
    w = thresholds / (1.0 - thresholds)
    tp = np.array([(y & (p >= t)).sum() for t in thresholds], dtype=float)
    fp = np.array([(~y & (p >= t)).sum() for t in thresholds], dtype=float)
    return (tp - fp * w) / n


def fit_threshold(y_cal, p_cal, cost_ratio, grid=THRESHOLD_GRID):
    """Cost-minimising threshold on the calibration period.

    Under a perfectly calibrated forecast this would return `cost_ratio`
    exactly. The distance between the two is a direct read-out of how far the
    probability scale departs from the operator's decision scale, which is the
    quantity RQ3 asks about across the solar cycle.
    """
    costs = [expected_cost(y_cal, p_cal >= t, cost_ratio) for t in grid]
    return float(grid[int(np.argmin(costs))])


# --------------------------------------------------------------------------
# decision cadence
# --------------------------------------------------------------------------
def cadence_mask(index, hours):
    """Rows on which a decision is actually taken, at the given cadence.

    Each forecast covers the following 24 hours, so hourly decisions protect
    overlapping windows and inflate the decision count. Sub-sampling on the
    hour of day gives non-overlapping windows at 24 h and a defensible
    operational rhythm at 6 h.
    """
    if hours <= 1:
        return np.ones(len(index), dtype=bool)
    return np.asarray(index.hour) % hours == 0


# --------------------------------------------------------------------------
# interval estimation
# --------------------------------------------------------------------------
def block_bootstrap_saving(y, act_model, act_ref, index, cost_ratio,
                           block="W", n_boot=1000, seed=SEED):
    """Interval for the per-decision saving of one policy over another.

    Resamples whole calendar weeks, as the RQ1 hypothesis tests do, so
    dependence within a storm is preserved and only the storms themselves are
    treated as exchangeable. A row-wise bootstrap here would resample near
    copies of the same decision and report an interval several times too
    narrow.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    keys = pd.Series(index).dt.to_period(block).astype(str).to_numpy()
    uniq = np.unique(keys)
    groups = {k: np.where(keys == k)[0] for k in uniq}

    observed = (expected_cost(y, act_ref, cost_ratio)
                - expected_cost(y, act_model, cost_ratio))
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([groups[k] for k in draw])
        diffs[b] = (expected_cost(y[idx], act_ref[idx], cost_ratio)
                    - expected_cost(y[idx], act_model[idx], cost_ratio))
    return {"saving_per_decision_usd": round(float(observed), 2),
            "ci_low": round(float(np.percentile(diffs, 2.5)), 2),
            "ci_high": round(float(np.percentile(diffs, 97.5)), 2),
            "p_value_one_sided": float((np.sum(diffs <= 0) + 1) / (n_boot + 1)),
            "n_blocks": int(len(uniq)), "n_resamples": int(n_boot)}


# --------------------------------------------------------------------------
# policy comparison
# --------------------------------------------------------------------------
def policy_table(fc, cost_ratio, cadence_h=REPORTED_CADENCE_H):
    """Every policy costed on the test period at one cost ratio.

    Costs are per exposed flight. At the default cadence every hour of the test
    period contributes, so the figures are the expectation over an unknown
    departure hour rather than a count of independent decisions.
    """
    te, ca = fc["test"], fc["calib"]
    m = cadence_mask(te["index"], cadence_h)
    y = te["y"][m]
    p_model, p_pers = te["model"][m], te["persistence"][m]

    t_model = fit_threshold(ca["y"], ca["model"], cost_ratio)
    t_pers = fit_threshold(ca["y"], ca["persistence"], cost_ratio)

    # What an operator with no forecast would actually do: compare the base
    # rate they can observe, which is the training climatology, against the
    # cost ratio. They cannot use the test period's base rate, so this policy
    # is allowed to be wrong, and at r = .10 it is: the training period runs at
    # 10.96% and the test period at 9.21%, either side of the ratio.
    climate_acts = fc["train_base_rate"] > cost_ratio

    policies = {
        "Always mitigate": (np.ones(len(y), bool), 0.0),
        "Never mitigate": (np.zeros(len(y), bool), float("nan")),
        "Climatology, chosen ex ante": (np.full(len(y), climate_acts), float("nan")),
        "Persistence": (p_pers >= t_pers, t_pers),
        "Gradient boosting": (p_model >= t_model, t_model),
        "Gradient boosting (theoretical p* = r)": (p_model >= cost_ratio, cost_ratio),
        "Perfect foresight": (y.astype(bool), float("nan")),
    }

    ref = reference_costs(y, cost_ratio)
    rows = []
    for name, (act, thr) in policies.items():
        act = np.asarray(act, dtype=bool)
        yb = y.astype(bool)
        tp, fp = int((act & yb).sum()), int((act & ~yb).sum())
        fn = int((~act & yb).sum())
        rows.append({
            "policy": name,
            "cost_ratio": cost_ratio,
            "threshold": None if np.isnan(thr) else round(thr, 3),
            "alarm_rate": round(float(act.mean()), 4),
            "hit_rate": round(tp / max(tp + fn, 1), 4),
            "false_alarm_ratio": round(fp / max(tp + fp, 1), 4),
            "cost_per_decision_usd": round(expected_cost(y, act, cost_ratio), 2),
            "value_score": round(value_score(y, act, cost_ratio), 4),
        })
    tab = pd.DataFrame(rows)
    tab["saving_vs_best_constant_usd"] = (ref["climate"]
                                          - tab["cost_per_decision_usd"]).round(2)
    return tab, policies, y


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def fig_decision_curve(y, p_model, p_pers, path=f"{IMG}/fig13_decision_curve.png"):
    """Net benefit against the decision threshold, with both constant policies."""
    s = float(np.mean(y))
    t = THRESHOLD_GRID[THRESHOLD_GRID <= 0.6]
    nb_model = net_benefit(y, p_model, t)
    nb_pers = net_benefit(y, p_pers, t)
    nb_all = s - (1 - s) * t / (1 - t)

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.axhline(0, color=REFERENCE, lw=0.9, ls=":", zorder=1)
    ax.plot(t, nb_all, color=REFERENCE, lw=1.2, dashes=(4, 2),
            label="Always mitigate", zorder=2)
    ax.plot(t, nb_pers, color=ORANGE, lw=1.5, dashes=(5, 2),
            label="Persistence", zorder=3)
    ax.plot(t, nb_model, color=BLUE, lw=1.8, label="Gradient boosting", zorder=4)
    ax.axvline(BASE_COST_RATIO, color=INK_SECONDARY, lw=0.8, dashes=(1.5, 1.5),
               zorder=1)
    ax.set_xlabel("Decision threshold = cost ratio $r = C/L$")
    ax.set_ylabel("Net benefit (events per flight)")
    ax.set_xlim(0, 0.6)
    ax.set_ylim(min(-0.02, float(nb_model.min()) * 1.05), s * 1.08)
    ax.text(BASE_COST_RATIO + 0.012, 0.60, f"base case $r$ = {BASE_COST_RATIO:.2f}",
            transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK_SECONDARY,
            ha="left", va="center")
    ax.legend(loc="upper right")
    save(fig, path)


def fig_value_curve(fc, path=f"{IMG}/fig14_value_score.png"):
    """Value score against the cost ratio, on a fine sweep of r."""
    te, ca = fc["test"], fc["calib"]
    m = cadence_mask(te["index"], REPORTED_CADENCE_H)
    y, p_model, p_pers = te["y"][m], te["model"][m], te["persistence"][m]

    ratios = np.round(np.linspace(0.02, 0.60, 30), 4)
    v_model, v_pers = [], []
    for r in ratios:
        v_model.append(value_score(y, p_model >= fit_threshold(ca["y"], ca["model"], r), r))
        v_pers.append(value_score(y, p_pers >= fit_threshold(ca["y"], ca["persistence"], r), r))

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.axhline(0, color=REFERENCE, lw=0.9, ls=":")
    ax.plot(ratios, v_pers, color=ORANGE, lw=1.5, dashes=(5, 2), marker="s",
            markersize=3, label="Persistence")
    ax.plot(ratios, v_model, color=BLUE, lw=1.8, marker="o", markersize=3,
            label="Gradient boosting")
    s = float(np.mean(y))
    ax.axvline(s, color=INK_SECONDARY, lw=0.8, dashes=(1.5, 1.5))
    ax.annotate(f"base rate {s:.3f}", xy=(s, 0.95), xytext=(s + 0.012, 0.93),
                fontsize=7.5, color=INK_SECONDARY)
    ax.set_xlabel("Cost ratio $r = C/L$")
    ax.set_ylabel("Value score (1 = perfect, 0 = climatology)")
    ax.set_ylim(-0.05, 1.0)
    ax.legend(loc="upper right")
    save(fig, path)
    return pd.DataFrame({"cost_ratio": ratios, "value_gradient_boosting": np.round(v_model, 4),
                         "value_persistence": np.round(v_pers, 4)})


# --------------------------------------------------------------------------
def main():
    viz.use_report_style()
    os.makedirs(IMG, exist_ok=True); os.makedirs(RES, exist_ok=True)

    print("[1/5] refitting the RQ1 model to obtain calibration-period probabilities ...")
    fc = forecasts()
    print(f"      calibration prevalence {fc['calib']['y'].mean():.4f}  "
          f"test prevalence {fc['test']['y'].mean():.4f}")

    print("[2/5] policy comparison, cost per exposed flight")
    tables = []
    for r in COST_RATIOS:
        tab, _, _ = policy_table(fc, r)
        tables.append(tab)
    allr = pd.concat(tables, ignore_index=True)
    allr.to_csv(f"{RES}/rq4_policy_by_cost_ratio.csv", index=False)
    base = allr[allr["cost_ratio"] == BASE_COST_RATIO]
    print(base.to_string(index=False))

    print("[3/5] robustness to the choice of decision hour")
    rows = []
    for h in CADENCES_H:
        tab, _, y_h = policy_table(fc, BASE_COST_RATIO, cadence_h=h)
        for _, rec in tab.iterrows():
            rows.append({"cadence_h": h, "n_rows": len(y_h),
                         "prevalence": round(float(np.mean(y_h)), 4),
                         "policy": rec["policy"],
                         "cost_per_flight_usd": rec["cost_per_decision_usd"],
                         "value_score": rec["value_score"]})
    cad = pd.DataFrame(rows)
    cad.to_csv(f"{RES}/rq4_cadence_sensitivity.csv", index=False)
    print(cad.pivot(index="policy", columns="cadence_h",
                    values="cost_per_flight_usd").to_string())
    print("      prevalence of the retained hours: "
          + ", ".join(f"{h} h -> {cad[cad.cadence_h == h].prevalence.iloc[0]:.4f}"
                      for h in CADENCES_H))

    print("[4/5] figures 13-14")
    te = fc["test"]
    m = cadence_mask(te["index"], REPORTED_CADENCE_H)
    fig_decision_curve(te["y"][m], te["model"][m], te["persistence"][m])
    vcurve = fig_value_curve(fc)
    vcurve.to_csv(f"{RES}/rq4_value_curve.csv", index=False)

    print("[5/5] block-bootstrap intervals on the saving, base case")
    tab, policies, y_h = policy_table(fc, BASE_COST_RATIO)
    idx = te["index"][m]
    tests = {}
    for ref_name in ["Climatology, chosen ex ante", "Never mitigate",
                     "Always mitigate", "Persistence"]:
        ref_act = policies[ref_name][0]
        tests[f"Gradient boosting vs {ref_name} (weekly block bootstrap)"] = \
            block_bootstrap_saving(y_h, policies["Gradient boosting"][0],
                                   np.asarray(ref_act, bool), idx, BASE_COST_RATIO)

    best = tab.set_index("policy")
    saving = float(best.loc["Gradient boosting", "saving_vs_best_constant_usd"])
    base_rate = float(np.mean(y_h))

    def value_at(r):
        row = vcurve.iloc[(vcurve["cost_ratio"] - r).abs().argmin()]
        return {"cost_ratio": float(row["cost_ratio"]),
                "value_score": float(row["value_gradient_boosting"])}

    summary = {
        "unit_of_analysis": "one exposed flight, departure hour unknown",
        "cost_of_mitigation_usd": COST_MITIGATION_USD,
        "base_cost_ratio": BASE_COST_RATIO,
        "implied_loss_usd": round(COST_MITIGATION_USD / BASE_COST_RATIO, 2),
        "n_hours_averaged": int(len(y_h)),
        "test_base_rate": round(base_rate, 4),
        "threshold_fitted_on_calibration": float(best.loc["Gradient boosting", "threshold"]),
        "theoretical_threshold": BASE_COST_RATIO,
        "cost_per_flight_usd": float(best.loc["Gradient boosting", "cost_per_decision_usd"]),
        "best_constant_policy_cost_per_flight_usd": float(
            best["cost_per_decision_usd"].loc[["Always mitigate", "Never mitigate"]].min()),
        "climatology_chosen_ex_ante_cost_per_flight_usd": float(
            best.loc["Climatology, chosen ex ante", "cost_per_decision_usd"]),
        "perfect_foresight_cost_per_flight_usd": float(
            best.loc["Perfect foresight", "cost_per_decision_usd"]),
        "saving_per_flight_vs_best_constant_usd": saving,
        "value_score": float(best.loc["Gradient boosting", "value_score"]),
        # The value score is structurally maximal where r meets the base rate,
        # and the base case sits there by coincidence. These two points off the
        # peak are reported so the headline is never quoted on its own.
        "value_score_off_peak": [value_at(0.05), value_at(0.20), value_at(0.40)],
        "illustrative_flights_per_day": ILLUSTRATIVE_FLIGHTS_PER_DAY,
        "illustrative_annual_saving_usd": round(
            saving * ILLUSTRATIVE_FLIGHTS_PER_DAY * 365.25, 2),
        "tests": tests,
    }
    with open(f"{RES}/rq4_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
