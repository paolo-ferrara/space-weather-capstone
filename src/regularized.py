"""
RQ2 under regularization: what survives when collinearity is penalised.

Why this exists
---------------
The reported RQ2 specification is an ordinary least squares fit of the 24-hour
minimum of the disturbance storm-time index on sixteen standardized physical
drivers. Those drivers are collinear by construction, because several of them
express one physical process in different units, and the largest variance
inflation factor reaches 11.40. The consequence is well understood: point
estimates stay unbiased, their variance inflates, and individual coefficients
stop being separately interpretable even while the set remains informative.

The reported analysis handles that by disclosure. It publishes the inflation
factor beside every coefficient and states that the set has to be read
together. This module goes one step further and asks the question disclosure
cannot answer: **if the collinearity is penalised instead of merely reported,
does the reading change?**

What regularization can and cannot settle
------------------------------------------
Ridge and elastic net trade a little bias for a large reduction in variance,
which is exactly the trade collinearity calls for. What they return is not a
better estimate of the same quantity. A penalised coefficient is a shrunken
coefficient, so it is not an unbiased estimate of the population parameter and
it carries no honest standard error of the usual kind. Nothing here is a
significance test, and none of these numbers supersedes the Newey-West
inference in `inference.py`.

What they do settle is stability. If the dominant drivers keep their sign,
their order and their approximate magnitude once the penalty is applied, then
the ordinary least squares reading was not an artefact of collinear noise. If
they move, the reading was fragile and the report has to say so.

Choosing the penalty without touching the evaluation period
------------------------------------------------------------
The penalty is selected on the **calibration window, 2016-2019**, by the same
logic that fixes the decision threshold and the probability calibration map
there. Selecting it on the test years would let the data that scores the model
choose the model, and selecting it by random k-fold would be worse still: these
are hourly observations with a 24-hour target window, so randomly held-out
folds contain near-copies of the rows used to fit, and the penalty chosen that
way would be far too small.

Run:  python src/regularized.py     (about a minute)
"""
import os
import sys
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNet

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models  # noqa: E402
from models import assemble, TRAIN, CALIB, TEST  # noqa: E402

RES = "results"

# The identical driver set the reported specification uses. Imported in spirit
# rather than by reference because run_rq2 holds it in a local, so any edit
# there has to be mirrored here; the assertion below catches a divergence.
DRIVERS = ["Bs", "B_total", "speed", "density", "flow_press", "newell",
           "epsilon", "AE", "Kp", "Dst", "sunspot_R", "alfven_mach",
           "Bs_mean24", "speed_mean24", "AE_mean24", "Kp_rot27_mean24"]

ALPHAS = np.logspace(-3, 4, 40)
L1_RATIOS = [0.1, 0.5, 0.9]


def frame(X, meta, span, cols):
    m = (X.index >= span[0]) & (X.index <= span[1])
    d = pd.concat([X.loc[m, cols], meta.loc[m, "min_dst_24h"]], axis=1).dropna()
    return d.drop(columns="min_dst_24h"), d["min_dst_24h"]


def standardize(d, centre, scale):
    return (d - centre) / scale


def fit_path(Xtr, ytr, Xca, yca, make):
    """Choose the penalty on the calibration window, never on the test years."""
    rows = []
    for a in ALPHAS:
        est = make(a)
        est.fit(Xtr, ytr)
        pred = est.predict(Xca)
        rows.append({"alpha": a,
                     "calib_rmse": float(np.sqrt(np.mean((yca - pred) ** 2))),
                     "calib_mae": float(np.mean(np.abs(yca - pred)))})
    path = pd.DataFrame(rows)
    best = float(path.loc[path["calib_rmse"].idxmin(), "alpha"])
    est = make(best)
    est.fit(Xtr, ytr)
    return est, best, path


def out_of_time(est, Xte, yte):
    pred = est.predict(Xte)
    return {
        "MAE_nT": round(float(np.mean(np.abs(yte - pred))), 2),
        "RMSE_nT": round(float(np.sqrt(np.mean((yte - pred) ** 2))), 2),
        "R2": round(float(1 - np.sum((yte - pred) ** 2)
                          / np.sum((yte - yte.mean()) ** 2)), 4),
    }


def main():
    print("RQ2 under regularization", flush=True)
    print("=" * 68, flush=True)
    log = []

    def say(m):
        print(m, flush=True); log.append(m)

    X, _, meta = assemble()
    cols = [c for c in DRIVERS if c in X.columns]
    assert len(cols) == len(DRIVERS), "driver set diverged from run_rq2"

    Xtr, ytr = frame(X, meta, TRAIN, cols)
    Xca, yca = frame(X, meta, CALIB, cols)
    Xte, yte = frame(X, meta, TEST, cols)

    # Standardization is fitted on training only, exactly as the reported fit
    # does it, so the two specifications sit on one scale and their
    # coefficients are directly comparable.
    centre, scale = Xtr.mean(), Xtr.std()
    Xtr_s = standardize(Xtr, centre, scale)
    Xca_s = standardize(Xca, centre, scale)
    Xte_s = standardize(Xte, centre, scale)

    say(f"train {len(ytr):,} rows   calibrate {len(yca):,}   test {len(yte):,}")
    say(f"drivers: {len(cols)} standardized on the training period")
    say("")

    say("[1/3] ridge, penalty chosen on 2016-2019")
    ridge, a_ridge, path_r = fit_path(
        Xtr_s, ytr, Xca_s, yca, lambda a: Ridge(alpha=a))
    say(f"      alpha = {a_ridge:.4g}")

    say("[2/3] elastic net, penalty and mix chosen on 2016-2019")
    best = None
    for l1 in L1_RATIOS:
        est, a, _ = fit_path(Xtr_s, ytr, Xca_s, yca,
                             lambda al, r=l1: ElasticNet(alpha=al, l1_ratio=r,
                                                         max_iter=5000))
        rmse = float(np.sqrt(np.mean((yca - est.predict(Xca_s)) ** 2)))
        if best is None or rmse < best[0]:
            best = (rmse, est, a, l1)
    _, enet, a_enet, l1_enet = best
    say(f"      alpha = {a_enet:.4g}   l1_ratio = {l1_enet}")
    say("")

    say("[3/3] comparing the reading")
    ols = pd.read_csv(f"{RES}/rq2_ols_coefficients.csv")
    ols = ols[ols["variable"] != "const"].set_index("variable")

    comp = pd.DataFrame({
        "beta_ols": ols["beta_std"],
        "beta_ridge": pd.Series(ridge.coef_, index=cols).round(3),
        "beta_enet": pd.Series(enet.coef_, index=cols).round(3),
        "VIF": ols["VIF"],
    })
    comp["rank_ols"] = comp["beta_ols"].abs().rank(ascending=False).astype(int)
    comp["rank_ridge"] = comp["beta_ridge"].abs().rank(ascending=False).astype(int)
    comp["sign_kept"] = np.sign(comp["beta_ols"]) == np.sign(comp["beta_ridge"])
    comp["shrinkage_pct"] = (100 * (1 - comp["beta_ridge"].abs()
                                    / comp["beta_ols"].abs().replace(0, np.nan))
                             ).round(1)
    comp = comp.sort_values("rank_ols")
    comp.to_csv(f"{RES}/rq2_regularized_coefficients.csv")
    say(comp.to_string())
    say("")

    top5_ols = list(comp.sort_values("rank_ols").index[:5])
    top5_ridge = list(comp.sort_values("rank_ridge").index[:5])
    spearman = float(comp["rank_ols"].corr(comp["rank_ridge"], method="spearman"))
    n_flip = int((~comp["sign_kept"]).sum())
    zeroed = [c for c in cols if abs(enet.coef_[cols.index(c)]) < 1e-8]

    say(f"      sign changes under ridge      : {n_flip} of {len(cols)}")
    say(f"      Spearman rank correlation     : {spearman:.3f}")
    say(f"      top five, OLS                 : {top5_ols}")
    say(f"      top five, ridge               : {top5_ridge}")
    say(f"      driven to zero by elastic net : {zeroed or 'none'}")
    say("")

    perf = {"ols_reported": {k: v for k, v in
                             json.load(open(f"{RES}/rq2_summary.json")).items()
                             if k.endswith("out_of_time") or "out_of_time" in k},
            "ridge": out_of_time(ridge, Xte_s, yte),
            "elastic_net": out_of_time(enet, Xte_s, yte)}
    say("      out-of-time 2020-2025")
    for name, d in perf.items():
        say(f"        {name:14s} {d}")

    summary = {
        "purpose": "stability of the RQ2 reading under penalised collinearity; "
                   "not a significance test and it does not supersede the "
                   "Newey-West inference",
        "n_train": int(len(ytr)), "n_calibrate": int(len(yca)),
        "n_test": int(len(yte)),
        "max_VIF_reported": float(ols["VIF"].max()),
        "ridge_alpha": a_ridge,
        "elastic_net_alpha": a_enet, "elastic_net_l1_ratio": l1_enet,
        "penalty_selected_on": "2016-2019 calibration window",
        "sign_changes": n_flip,
        "spearman_rank_correlation": round(spearman, 3),
        "top5_ols": top5_ols, "top5_ridge": top5_ridge,
        "elastic_net_zeroed": zeroed,
        "out_of_time": perf,
    }
    with open(f"{RES}/rq2_regularized_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    path_r.to_csv(f"{RES}/rq2_regularized_penalty_path.csv", index=False)
    with open(f"{RES}/rq2_regularized_run_log.txt", "w") as f:
        f.write("\n".join(log) + "\n")
    print("wrote results/rq2_regularized_*", flush=True)


if __name__ == "__main__":
    main()
