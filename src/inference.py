"""
Effective sample size, applied to the tests and not only to the power analysis.

The mentor's third point on the interim was that the treatment of effective
sample size was inconsistent. It was. The power analysis counted 694
independent storm events, and the block bootstrap resampled whole calendar
weeks, but two results were still computed as though every hour were an
independent draw: the RQ1 accuracy comparison over 52,584 hours, and the RQ2
regression standard errors over 170,576. Both overstate precision, and neither
error is visible in the number it produces. This module removes both.

RQ2: heteroskedasticity- and autocorrelation-consistent standard errors
-----------------------------------------------------------------------
The point estimates do not change and were never in question; what changes is
their precision. Ordinary least squares assumes independent errors, and the
residuals here are strongly serially correlated because the target is a
24-hour windowed minimum, so consecutive observations share up to 24 hours of
the same window and storms persist for days beyond that.

Newey-West standard errors correct this by weighting autocovariances out to a
chosen lag. The automatic rule of thumb, L = 4(T/100)^(2/9), gives 20 hours
here, which is shorter than the label window itself and therefore cannot be
right. Three domain-motivated bandwidths are reported instead: 24 hours, the
width of the label window; 72 hours, the duration of a typical storm; and 168
hours, one week, which is the block length already used by the RQ1 bootstrap.
The weekly figure is quoted in the report, so that both tests treat dependence
on the same time scale.

One caveat is stated rather than hidden: rows with missing drivers are dropped
before fitting, so the series is not perfectly contiguous and the lag structure
is an approximation. The gaps are a small fraction of the record and the
correction is in the right direction regardless.

RQ1: the accuracy test on independent decisions
------------------------------------------------
The two-proportion z-test the sample-size plan promised was computed over
52,584 hourly forecasts. Those are not 52,584 independent decisions: each
forecast covers the next 24 hours, so neighbours are near copies, and the
standard error is understated by roughly the square root of the redundancy
factor. The test is recomputed on the same 73-hour spacing used to build the
RQ4 scenarios, which exceeds both the label window and the driver memory.

The block-bootstrap ROC-AUC comparison needs no such correction, because it
already resamples whole calendar weeks. That it was right all along is worth
stating, since it is the test the headline result rests on.

Run:  python src/inference.py
"""
import os
import sys
import json
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

RES = "results"
SPACING_H = 73
BANDWIDTHS = {"24 h (label window)": 24,
              "72 h (storm duration)": 72,
              "168 h (weekly, matches the RQ1 bootstrap)": 168}

DRIVERS = ["Bs", "B_total", "speed", "density", "flow_press", "newell",
           "epsilon", "AE", "Kp", "Dst", "sunspot_R", "alfven_mach",
           "Bs_mean24", "speed_mean24", "AE_mean24", "Kp_rot27_mean24"]


def rq2_hac(tr):
    """Refit the severity regression, changing only the variance estimator."""
    import statsmodels.api as sm

    X_tr, _, meta_tr = tr[0], tr[1], tr[2]
    cols = [c for c in DRIVERS if c in X_tr.columns]
    d = pd.concat([X_tr[cols], meta_tr["min_dst_24h"]], axis=1).dropna()
    y = d.pop("min_dst_24h")
    Xs = sm.add_constant((d - d.mean()) / d.std())

    ols = sm.OLS(y, Xs).fit()
    out = {"n": int(len(y)),
           "contiguity": round(float(len(y) / ((d.index[-1] - d.index[0]).total_seconds() / 3600 + 1)), 4)}

    rows = [{"variable": v, "beta_std": round(float(ols.params[v]), 3),
             "se_ols": round(float(ols.bse[v]), 3),
             "t_ols": round(float(ols.tvalues[v]), 2),
             "p_ols": float(ols.pvalues[v])} for v in ols.params.index]
    tab = pd.DataFrame(rows)

    for label, L in BANDWIDTHS.items():
        fit = sm.OLS(y, Xs).fit(cov_type="HAC", cov_kwds={"maxlags": L})
        key = f"L{L}"
        tab[f"se_{key}"] = [round(float(fit.bse[v]), 3) for v in tab["variable"]]
        tab[f"t_{key}"] = [round(float(fit.tvalues[v]), 2) for v in tab["variable"]]
        tab[f"p_{key}"] = [float(fit.pvalues[v]) for v in tab["variable"]]
        sig = int(sum(1 for v in tab["variable"]
                      if v != "const" and fit.pvalues[v] < .05))
        infl = float(np.mean([fit.bse[v] / ols.bse[v] for v in tab["variable"]]))
        out[label] = {"maxlags_h": L, "significant_at_05_of_16": sig,
                      "mean_se_inflation_vs_ols": round(infl, 2)}
    out["significant_at_05_of_16_ols"] = int(
        sum(1 for v in tab["variable"] if v != "const" and ols.pvalues[v] < .05))
    tab.to_csv(f"{RES}/rq2_hac_coefficients.csv", index=False)
    return tab, out


def rq1_accuracy_independent():
    """The accuracy comparison on decisions that are actually independent."""
    from scipy.stats import norm

    d = np.load(f"{RES}/rq1_predictions.npz")
    y, pm, pr = d["y"], d["Gradient_boosting"], d["Persistence"]

    def two_prop(y, pm, pr):
        thr_m = np.quantile(pm, 1 - y.mean())
        thr_r = np.quantile(pr, 1 - y.mean())
        a1 = float(np.mean((pm >= thr_m).astype(int) == y))
        a2 = float(np.mean((pr >= thr_r).astype(int) == y))
        n = len(y)
        pbar = (a1 + a2) / 2
        se = np.sqrt(2 * pbar * (1 - pbar) / n)
        z = (a1 - a2) / se
        return {"n": int(n), "accuracy_model": round(a1, 4),
                "accuracy_persistence": round(a2, 4),
                "z": round(float(z), 2), "p_value_one_sided": float(norm.sf(z))}

    def required_n(p1, p2, alpha=.05, power=.80):
        """Sample size per condition for the difference actually observed.

        The plan sized the test on an assumed 5-point accuracy gap. If the
        realised gap is smaller, the minimum it computed was for a different
        experiment, and quoting it against the observed effect would be
        circular. This recomputes it from what happened.
        """
        za, zb = norm.ppf(1 - alpha), norm.ppf(power)
        pb = (p1 + p2) / 2
        num = (za * np.sqrt(2 * pb * (1 - pb))
               + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
        return int(np.ceil(num / (p1 - p2) ** 2))

    m = np.zeros(len(y), dtype=bool)
    m[::SPACING_H] = True
    full, indep = two_prop(y, pm, pr), two_prop(y[m], pm[m], pr[m])
    indep["required_n_for_this_effect"] = required_n(
        indep["accuracy_model"], indep["accuracy_persistence"])
    indep["required_n_for_the_planned_effect"] = required_n(.90, .85)
    return {"all hourly forecasts (as previously reported)": full,
            f"independent decisions, {SPACING_H} h apart": indep}


def main():
    os.makedirs(RES, exist_ok=True)
    print("[1/2] RQ2 - autocorrelation-consistent standard errors")
    X, y, meta = models.assemble()
    tr, _, _ = models.split(X, y, meta)
    tab, summ = rq2_hac((tr[0], tr[1], tr[2]))
    show = ["variable", "beta_std", "se_ols", "se_L24", "se_L72", "se_L168",
            "t_ols", "t_L168", "p_L168"]
    print(tab[show].to_string(index=False))
    print(json.dumps(summ, indent=2))

    print("\n[2/2] RQ1 - accuracy test on independent decisions")
    acc = rq1_accuracy_independent()
    print(json.dumps(acc, indent=2))

    with open(f"{RES}/rq3_effective_sample_size.json", "w") as f:
        json.dump({"rq2_hac": summ, "rq1_accuracy": acc}, f, indent=2)


if __name__ == "__main__":
    main()
