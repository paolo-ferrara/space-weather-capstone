"""
RQ4 - the advisory layer, and the decision comparison that tests it.

`decision.py` established what a calibrated probability is worth once a cost
model is attached. This module asks the question RQ4 actually poses: does
converting that probability into a cost-aware, regime-conditioned advisory
produce better decisions than handing the operator the raw number and a fixed
threshold?

What the advisory does, and why it is not the threshold rule in disguise
-----------------------------------------------------------------------
A fixed threshold is only optimal if the probability scale means the same thing
at every moment. `reliability.py` showed it does not: the calibration slope is
.944 at solar minimum and .68 to .74 in the other three phases, and the
expected calibration error triples between the quietest and the most disturbed
regime. A rule that ignores this is systematically wrong in the phases where
storms are most frequent.

The advisory therefore re-expresses the forecast against the base rate actually
prevailing, using the prior-shift correction of Elkan (2001): a model trained
at base rate b_old and deployed where the base rate is b_new has its odds
multiplied by [b_new/(1-b_new)] / [b_old/(1-b_old)]. b_new is estimated from
the record itself, over a trailing window, so the advisory adapts without being
told which phase it is in.

This is a genuine mechanism and not a relabelled threshold: the two policies
issue different decisions on the same forecast whenever the local base rate
departs from the training climatology, and identical decisions when it does
not.

Causality of the trailing base rate
-----------------------------------
The label at hour t covers (t, t+24], so a trailing mean of labels that
included recent hours would be reading the future. Labels are therefore lagged
24 hours before the window is taken: the label at t-24 covers (t-24, t] and is
fully determined by observations available at t. The same discipline as
`features.py`, applied to the target rather than to a driver.

Why the scenarios are spaced 73 hours apart
-------------------------------------------
The mentor's third point was that effective sample size is treated
inconsistently: the power analysis counts 694 independent storms while the
hypothesis tests count 52,584 hours. Consecutive hourly decisions are near
copies, so a test over them measures far less evidence than its n suggests.
The scenario sample is drawn on a fixed 73-hour spacing, which is longer than
the 24-hour label window and longer than the 2-10 hour driver memory the
superposed-epoch analysis found, so successive scenarios are approximately
independent. Seventy-three rather than seventy-two because 73 mod 24 = 1: the
sample walks through every hour of the day instead of always asking at
midnight, which would select a 10.09% base rate against the record's 9.21%.

The outcome measure contains a trap, and the report must not fall into it
------------------------------------------------------------------------
RQ4 is posed as a proportion of cost-optimal decisions. Ex post the
cost-optimal action is simply the one matching the outcome, because mitigation
costs less than an unmitigated storm, so that proportion is accuracy. But the
cost-minimising policy deliberately over-alarms - at r = .10 it alarms on 22.8%
of hours against a 9.2% base rate - and therefore deliberately sacrifices
accuracy. A policy can raise the proportion of ex-post-optimal decisions and
still cost the operator more.

Both outcomes are therefore reported: the proportion the research question
names, and the expected cost the operator actually pays. Where they disagree,
the cost is the one that matters, and the disagreement is itself a finding.

Both are measured on the same scenarios, so the decisions are paired.
McNemar's test is the correct one and is reported first; the unpaired
two-proportion z-test that the sample-size plan anticipated is reported
alongside it, because the plan promised it, and it is the conservative of the
two.

Run:  python src/advisory.py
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
import decision  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

IMG, RES = "images", "results"
SEED = 42

SCENARIO_SPACING_H = 73
BASE_RATE_WINDOW_D = 365
LABEL_LAG_H = 24

COST_RATIO = decision.BASE_COST_RATIO
COST = decision.COST_MITIGATION_USD


# --------------------------------------------------------------------------
def trailing_base_rate(y, window_days=BASE_RATE_WINDOW_D, lag_h=LABEL_LAG_H):
    """Observed storm frequency over a trailing window, strictly causal.

    The label is lagged by its own window length before the rolling mean, so
    every value entering the average is one an operator standing at hour t
    could already have verified. `min_periods` is half the window, so the
    estimate is never formed from a handful of observations.
    """
    w = window_days * 24
    return (pd.Series(y, index=y.index).shift(lag_h)
            .rolling(w, min_periods=w // 2).mean())


def prior_shift(p, b_old, b_new, eps=1e-9):
    """Elkan's (2001) correction for a change of base rate between fit and use.

    Odds are multiplied by the ratio of deployment odds to training odds. Where
    the local base rate is unavailable, at the start of the record, the
    forecast is returned unchanged rather than corrected with a guess.
    """
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    b_new = np.asarray(b_new, dtype=float)
    odds = p / (1 - p)
    ratio = (b_new / (1 - b_new)) / (b_old / (1 - b_old))
    shifted = odds * ratio
    out = shifted / (1 + shifted)
    return np.where(np.isfinite(b_new), out, p)


# --------------------------------------------------------------------------
def adjusted_calibration_forecasts(fc, br_all):
    """The advisory's own probabilities on the calibration period.

    Both rules must have their threshold chosen by the same procedure, or the
    comparison measures the procedure rather than the regime adjustment. An
    earlier version fitted the baseline's threshold on 2016-2019 and gave the
    advisory the theoretical optimum, which made the advisory alarm less for a
    reason that had nothing to do with regime: it flattered the accuracy and
    punished the cost, and the two outcomes then disagreed for an artefactual
    reason on top of the real one.
    """
    idx = fc["calib"]["index"]
    br = br_all.reindex(idx).to_numpy()
    return prior_shift(fc["calib"]["model"], fc["train_base_rate"], br)


def build_scenarios(fc, br_all, spacing_h=SCENARIO_SPACING_H):
    """A systematic, approximately independent sample of real decision hours.

    Nothing is generated: every scenario is an hour that occurred, carrying the
    forecast issued for it, the conditions observed at it and the outcome that
    followed. The course forbids synthetic data, and a fabricated scenario
    would also destroy the only thing that makes the comparison meaningful,
    which is that the cost-optimal action is known after the fact.
    """
    te = fc["test"]
    idx = te["index"]
    br = br_all.reindex(idx)

    take = np.zeros(len(idx), dtype=bool)
    take[::spacing_h] = True

    p_raw = te["model"]
    p_adj = prior_shift(p_raw, fc["train_base_rate"], br.to_numpy())

    meta = te["meta"]
    sc = pd.DataFrame({
        "time": idx,
        "phase": meta["cycle_phase"].to_numpy(),
        "Kp": meta["Kp"].to_numpy(),
        "Dst": meta["Dst"].to_numpy(),
        "min_dst_next24h": meta["min_dst_24h"].to_numpy(),
        "trailing_base_rate": br.to_numpy(),
        "p_raw": p_raw,
        "p_advisory": p_adj,
        "storm_occurred": te["y"].astype(int),
    })[take].reset_index(drop=True)
    return sc.dropna(subset=["trailing_base_rate"]).reset_index(drop=True)


# --------------------------------------------------------------------------
def mcnemar(correct_a, correct_b):
    """Paired comparison of two decision rules on the same scenarios.

    b counts scenarios the advisory gets right and the baseline gets wrong; c
    the reverse. Scenarios both rules agree on carry no information about which
    is better and are correctly excluded. The exact binomial form is used
    because the discordant count here is small enough that the chi-square
    approximation is not safe.
    """
    from scipy.stats import binomtest

    a = np.asarray(correct_a, dtype=bool)   # advisory
    b = np.asarray(correct_b, dtype=bool)   # baseline
    n01 = int((a & ~b).sum())               # advisory right, baseline wrong
    n10 = int((~a & b).sum())               # baseline right, advisory wrong
    n_disc = n01 + n10
    if n_disc == 0:
        return {"n_advisory_only": 0, "n_baseline_only": 0,
                "n_discordant": 0, "p_value_one_sided": 1.0}
    test = binomtest(n01, n_disc, 0.5, alternative="greater")
    return {"n_advisory_only": n01, "n_baseline_only": n10,
            "n_discordant": n_disc,
            "p_value_one_sided": float(test.pvalue)}


def two_proportion(correct_a, correct_b):
    """The unpaired test the sample-size plan promised, reported as promised."""
    from scipy.stats import norm
    a, b = np.asarray(correct_a, float), np.asarray(correct_b, float)
    p1, p2, n = a.mean(), b.mean(), len(a)
    pbar = (p1 + p2) / 2
    se = np.sqrt(2 * pbar * (1 - pbar) / n)
    z = (p1 - p2) / se if se > 0 else 0.0
    return {"p_advisory": round(float(p1), 4), "p_baseline": round(float(p2), 4),
            "n_per_condition": int(n), "z": round(float(z), 3),
            "p_value_one_sided": float(norm.sf(z))}


# --------------------------------------------------------------------------
def render_advisory(row, threshold):
    """The structured content the agentic layer would put in front of an operator.

    The report presents this as the design of the advisory and an example use
    case, not as a measured result. Whether a language model expressing this
    content in prose changes an operator's behaviour is a human-subjects
    question, which the course places out of scope; what is testable without
    subjects is whether the underlying recommendation is better, and that is
    what the hypothesis test above measures.
    """
    act = row["p_advisory"] >= threshold
    ratio = row["trailing_base_rate"] / row["p_raw"] if row["p_raw"] > 0 else np.nan
    return {
        "time": str(row["time"]),
        "recommendation": "MITIGATE" if act else "PROCEED",
        "probability_raw": round(float(row["p_raw"]), 4),
        "probability_regime_adjusted": round(float(row["p_advisory"]), 4),
        "decision_threshold": round(float(threshold), 4),
        "regime": {
            "solar_cycle_phase": row["phase"],
            "trailing_365d_storm_frequency": round(float(row["trailing_base_rate"]), 4),
            "training_climatology": 0.1096,
        },
        "current_conditions": {
            "Kp": float(row["Kp"]), "Dst_nT": float(row["Dst"]),
        },
        "rationale": (
            f"The model issues {row['p_raw']:.3f}. The trailing 365-day storm "
            f"frequency is {row['trailing_base_rate']:.3f} against the {0.1096:.3f} "
            f"the model was fitted at, so the probability is re-expressed against "
            f"the prevailing climatology as {row['p_advisory']:.3f}. Mitigation is "
            f"warranted when that exceeds {threshold:.3f}, the cost ratio implied "
            f"by a ${COST:,.0f} re-route against the assumed loss."
        ),
        "outcome_for_the_record": {
            "storm_occurred": bool(row["storm_occurred"]),
            "min_Dst_next_24h_nT": float(row["min_dst_next24h"]),
        },
    }


# --------------------------------------------------------------------------
def fig_regime_adjustment(sc, path=f"{IMG}/fig16_regime_adjustment.png"):
    """How far the advisory moves the forecast, over the test period."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 4.2), sharex=True,
                                   gridspec_kw={"hspace": 0.18,
                                                "height_ratios": [1, 1.3]})
    ax1.plot(sc["time"], sc["trailing_base_rate"], color=BLUE, lw=1.6)
    ax1.axhline(0.1096, color=REFERENCE, lw=1.0, dashes=(4, 2))
    ax1.text(sc["time"].iloc[3], 0.1096, " training climatology .110",
             fontsize=7.5, color=INK_SECONDARY, va="bottom")
    ax1.set_ylabel("Trailing 365-day\nstorm frequency")

    ratio = sc["p_advisory"] / sc["p_raw"].replace(0, np.nan)
    ax2.axhline(1.0, color=REFERENCE, lw=1.0, ls=":")
    ax2.plot(sc["time"], ratio, color=ORANGE, lw=1.2)
    ax2.set_ylabel("Advisory / raw\nprobability")
    ax2.set_xlabel("Decision hour, test period")
    save(fig, path)


# --------------------------------------------------------------------------
def main():
    viz.use_report_style()
    os.makedirs(IMG, exist_ok=True); os.makedirs(RES, exist_ok=True)

    print("[1/5] forecasts and the causal trailing base rate ...")
    fc = decision.forecasts()
    X, y_all, meta_all = models.assemble()
    br_all = trailing_base_rate(y_all)
    sc = build_scenarios(fc, br_all)
    print(f"      {len(sc):,} scenarios, spaced {SCENARIO_SPACING_H} h, "
          f"{sc['time'].iloc[0].date()} to {sc['time'].iloc[-1].date()}")
    print(f"      storm rate in the sample {sc['storm_occurred'].mean():.4f} "
          f"against {fc['test']['y'].mean():.4f} in the full test period")
    print("      hours of day represented: "
          f"{sc['time'].dt.hour.nunique()} of 24")
    print(sc.groupby("phase", observed=True)
          .agg(n=("phase", "size"), storms=("storm_occurred", "sum"),
               mean_trailing_base_rate=("trailing_base_rate", "mean")).round(4).to_string())

    print("[2/5] the two decision rules, both thresholds fitted on 2016-2019")
    p_adj_ca = adjusted_calibration_forecasts(fc, br_all)
    t_fixed = decision.fit_threshold(fc["calib"]["y"], fc["calib"]["model"], COST_RATIO)
    t_adv = decision.fit_threshold(fc["calib"]["y"], p_adj_ca, COST_RATIO)
    d_base = (sc["p_raw"] >= t_fixed).to_numpy()
    d_adv = (sc["p_advisory"] >= t_adv).to_numpy()
    y_sc = sc["storm_occurred"].to_numpy().astype(bool)
    print(f"      baseline: raw probability >= {t_fixed:.3f}")
    print(f"      advisory: regime-adjusted probability >= {t_adv:.3f} "
          f"(theoretical optimum {COST_RATIO:.3f})")
    print(f"      alarm rate  baseline {d_base.mean():.4f}  advisory {d_adv.mean():.4f}")
    print(f"      hit rate    baseline {(d_base & y_sc).sum() / y_sc.sum():.4f}  "
          f"advisory {(d_adv & y_sc).sum() / y_sc.sum():.4f}")
    print(f"      decisions that differ: {int((d_base != d_adv).sum())} of {len(sc)}")

    print("[3/5] outcome 1 - proportion of ex-post cost-optimal decisions")
    c_base, c_adv = (d_base == y_sc), (d_adv == y_sc)
    mc = mcnemar(c_adv, c_base)
    tp = two_proportion(c_adv, c_base)
    print(f"      advisory {c_adv.mean():.4f}   baseline {c_base.mean():.4f}")
    print(f"      McNemar exact: advisory-only {mc['n_advisory_only']}, "
          f"baseline-only {mc['n_baseline_only']}, p = {mc['p_value_one_sided']:.4g}")
    print(f"      two-proportion z = {tp['z']}, p = {tp['p_value_one_sided']:.4g}")

    print("[4/5] outcome 2 - expected cost per exposed flight")
    cost_base = decision.expected_cost(y_sc, d_base, COST_RATIO)
    cost_adv = decision.expected_cost(y_sc, d_adv, COST_RATIO)
    boot = decision.block_bootstrap_saving(y_sc, d_adv, d_base,
                                           pd.DatetimeIndex(sc["time"]), COST_RATIO)
    print(f"      baseline ${cost_base:,.2f}   advisory ${cost_adv:,.2f}")
    print(f"      saving ${boot['saving_per_decision_usd']:,.2f} "
          f"95% CI [${boot['ci_low']:,.2f}, ${boot['ci_high']:,.2f}], "
          f"p = {boot['p_value_one_sided']:.4g}")

    print("[4b/5] where the advisory helps and where it does not, by phase")
    sc = sc.assign(d_base=d_base, d_adv=d_adv)
    prows = []
    for ph, g in sc.groupby("phase", observed=True):
        yg = g["storm_occurred"].to_numpy().astype(bool)
        cb = decision.expected_cost(yg, g["d_base"].to_numpy(), COST_RATIO)
        ca = decision.expected_cost(yg, g["d_adv"].to_numpy(), COST_RATIO)
        prows.append({
            "phase": ph, "n": len(g), "storms": int(yg.sum()),
            "mean_probability_shift": round(float((g["p_advisory"] / g["p_raw"]).mean()), 3),
            "alarm_rate_baseline": round(float(g["d_base"].mean()), 3),
            "alarm_rate_advisory": round(float(g["d_adv"].mean()), 3),
            "cost_baseline_usd": round(cb, 2), "cost_advisory_usd": round(ca, 2),
            "saving_usd": round(cb - ca, 2),
            "prop_optimal_baseline": round(float((g["d_base"].to_numpy() == yg).mean()), 3),
            "prop_optimal_advisory": round(float((g["d_adv"].to_numpy() == yg).mean()), 3),
        })
    by_phase = pd.DataFrame(prows)
    by_phase.to_csv(f"{RES}/rq4_advisory_by_phase.csv", index=False)
    print(by_phase.to_string(index=False))

    print("[5/5] worked advisories, figure 16")
    fig_regime_adjustment(sc)
    quiet = sc.loc[sc["p_raw"].idxmin()]
    severe = sc.loc[sc["p_raw"].idxmax()]
    borderline = sc.iloc[(sc["p_raw"] - t_adv).abs().argsort().iloc[0]]
    examples = {k: render_advisory(v, t_adv) for k, v in
                [("quiet", quiet), ("borderline", borderline), ("severe", severe)]}

    sc.to_csv(f"{RES}/rq4_scenarios.csv", index=False)
    out = {
        "n_scenarios": int(len(sc)),
        "spacing_hours": SCENARIO_SPACING_H,
        "sample_storm_rate": float(y_sc.mean()),
        "full_test_storm_rate": float(fc["test"]["y"].mean()),
        "baseline_threshold": t_fixed,
        "advisory_threshold": t_adv,
        "theoretical_threshold": COST_RATIO,
        "alarm_rate": {"advisory": float(d_adv.mean()), "baseline": float(d_base.mean())},
        "hit_rate": {"advisory": float((d_adv & y_sc).sum() / y_sc.sum()),
                     "baseline": float((d_base & y_sc).sum() / y_sc.sum())},
        "n_decisions_differing": int((d_base != d_adv).sum()),
        "proportion_cost_optimal": {
            "advisory": float(c_adv.mean()), "baseline": float(c_base.mean()),
            "mcnemar_exact": mc, "two_proportion_z": tp,
        },
        "expected_cost_per_flight_usd": {
            "advisory": cost_adv, "baseline": cost_base,
            "block_bootstrap": boot,
        },
        "by_phase": by_phase.to_dict(orient="records"),
        "worked_advisories": examples,
    }
    with open(f"{RES}/rq4_advisory_summary.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "worked_advisories"},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
