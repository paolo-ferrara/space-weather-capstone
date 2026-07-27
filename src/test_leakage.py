"""
Causality (anti-leakage) test for the feature pipeline.

The test rests on a single invariant: a feature computed at hour t must depend
only on observations at or before t. If that holds, truncating the input record
at some later time T cannot change any feature value at t < T. The test
therefore builds the design matrix twice, once on the record truncated at T and
once on the full record, and asserts that the two agree on every feature at
every hour up to T.

This catches the failure modes that a visual code review misses: centred
rolling windows, backward fills that cross the decision hour, interpolation
inside a gap, and any statistic (scaling, encoding, imputation constant) fitted
on the full sample.

Run:  python src/test_leakage.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import build_features  # noqa: E402
from clean import impute_short_gaps, IMPUTED_VARS  # noqa: E402

CLEAN = "data/processed/omni2_clean_1996_2025.parquet"


def test_feature_causality(df, cut="2015-06-30 23:00:00", tol=1e-9):
    """Features at t <= cut must not change when data after cut are removed."""
    truncated = df.loc[:cut]
    X_trunc = build_features(truncated)
    X_full = build_features(df).loc[X_trunc.index]

    assert list(X_trunc.columns) == list(X_full.columns), "column sets diverged"

    offenders = []
    for c in X_trunc.columns:
        a, b = X_trunc[c].to_numpy(), X_full[c].to_numpy()
        both_nan = np.isnan(a) & np.isnan(b)
        diff = np.abs(np.where(both_nan, 0.0, a - b))
        n_bad = int(np.nansum(diff > tol) + np.sum(np.isnan(a) != np.isnan(b)))
        if n_bad:
            offenders.append((c, n_bad, float(np.nanmax(diff))))
    return offenders, X_trunc.shape


def test_label_disjointness(df):
    """The label window must open strictly after the decision hour.

    Y_kp5 at t is max(Kp) over (t, t+24 h] >= 5. Reconstructing it directly and
    comparing to the stored column verifies the window offset: an off-by-one
    that included hour t would make the label partly observable at issue time.
    """
    kp = df["Kp"].to_numpy()
    n = len(kp)
    recomputed = np.full(n, np.nan)
    for i in range(n - 24):
        recomputed[i] = float(np.nanmax(kp[i + 1:i + 25]) >= 5)
    stored = df["Y_kp5"].to_numpy()
    mask = ~np.isnan(stored) & ~np.isnan(recomputed)
    mismatches = int(np.sum(stored[mask] != recomputed[mask]))

    # A label that included the decision hour would agree with this variant:
    contaminated = np.full(n, np.nan)
    for i in range(n - 24):
        contaminated[i] = float(np.nanmax(kp[i:i + 24]) >= 5)
    m2 = ~np.isnan(stored) & ~np.isnan(contaminated)
    contaminated_agreement = float(np.mean(stored[m2] == contaminated[m2]))
    return mismatches, contaminated_agreement


def test_causal_fill(df_raw):
    """The gap fill must never use an observation later than the filled hour."""
    filled = impute_short_gaps(df_raw, causal=True)
    bad = []
    for var in IMPUTED_VARS:
        flag = filled[f"{var}_imputed"].to_numpy().astype(bool)
        if not flag.any():
            continue
        vals = filled[var].to_numpy()
        prev = np.roll(vals, 1)
        # every filled hour must equal the value carried from the hour before
        mism = int(np.sum(flag[1:] & ~np.isclose(vals[1:], prev[1:], equal_nan=True)))
        if mism:
            bad.append((var, mism))
    return bad


def main():
    df = pd.read_parquet(CLEAN)
    print(f"loaded {CLEAN}: {df.shape[0]:,} x {df.shape[1]}\n")

    print("test 1 - feature causality under truncation")
    offenders, shape = test_feature_causality(df)
    print(f"        compared {shape[1]} features over {shape[0]:,} hours")
    if offenders:
        print(f"        FAIL: {len(offenders)} feature(s) changed")
        for c, n, d in offenders[:20]:
            print(f"          {c}: {n} differing hours, max |delta| = {d:.6g}")
    else:
        print("        PASS: no feature value depends on future observations")

    print("\ntest 2 - label window disjoint from the decision hour")
    mism, contaminated_agreement = test_label_disjointness(df)
    print(f"        mismatches vs (t, t+24] definition: {mism}")
    print(f"        agreement with a contaminated [t, t+24) label: "
          f"{contaminated_agreement:.4f}")
    print("        PASS" if mism == 0 else "        FAIL")

    print("\ntest 3 - gap fill is causal")
    bad = test_causal_fill(df)
    print("        PASS: every imputed hour carries the preceding observation"
          if not bad else f"        FAIL: {bad}")

    ok = not offenders and mism == 0 and not bad
    print("\nRESULT:", "all causality tests passed" if ok else "LEAKAGE DETECTED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
