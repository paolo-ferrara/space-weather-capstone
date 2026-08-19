"""
Cleaning and quality assessment of the OMNI2 hourly record (1996-2025).

Produces the cleaned analysis dataset together with the quantitative log of
every decision taken while cleaning it.

Design notes
------------
Fill values are already mapped to NaN by ``omni2_parser.load_omni2``. What this
module adds is (a) an audit of the time index, (b) a physical-plausibility
screen that separates instrument error from genuine extremes, (c) a gap-length
analysis that drives a conservative, gap-aware imputation, and (d) the
missingness indicators that let the models see where data were reconstructed.

Extreme values are not winsorised. In this domain the tail is the target,
because the largest disturbances in the record are precisely what a storm
forecast is built to anticipate, and an outlier rule that trims them deletes
the signal along with the noise. The screen below therefore rejects only
readings that lie outside physically attainable bounds.

Usage:  python clean.py            # omni2_raw/ -> data/processed/
"""
import os
import sys
import glob

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omni2_parser import load_omni2, add_labels  # noqa: E402

# Physically attainable bounds. Values outside these are instrument or
# transcription error, not geophysics; values inside are retained however
# extreme. Bounds follow the OMNI2 parameter documentation and the observed
# range of the space-age record.
PHYSICAL_BOUNDS = {
    "B_total":     (0.0, 100.0),        # nT
    "By_GSM":      (-100.0, 100.0),     # nT
    "Bz_GSM":      (-100.0, 100.0),     # nT
    "proton_temp": (1e3, 1e8),          # K
    "density":     (0.0, 200.0),        # n/cm^3
    "speed":       (200.0, 3000.0),     # km/s
    "flow_press":  (0.0, 100.0),        # nPa
    "E_field":     (-100.0, 100.0),     # mV/m
    "plasma_beta": (0.0, 1000.0),
    "alfven_mach": (0.0, 100.0),
    "sunspot_R":   (0.0, 400.0),
    "f107":        (60.0, 500.0),       # sfu
    "AE":          (0.0, 4000.0),       # nT
    "Kp":          (0.0, 9.0),
    "Dst":         (-700.0, 100.0),     # nT
}

# Solar-wind plasma and field parameters are autocorrelated on a scale of
# hours, so a gap of up to MAX_INTERP_GAP hours can be bridged by linear
# interpolation without inventing structure. Longer gaps are left missing.
MAX_INTERP_GAP = 3

IMPUTED_VARS = ["B_total", "By_GSM", "Bz_GSM", "proton_temp", "density",
                "speed", "flow_press", "E_field", "plasma_beta", "alfven_mach",
                "f107"]


def audit_time_index(df):
    """Duplicate timestamps, calendar gaps, and monotonicity of the index."""
    expected = pd.date_range(df.index.min(), df.index.max(), freq="h")
    return {
        "n_rows": len(df),
        "n_expected_hours": len(expected),
        "duplicate_timestamps": int(df.index.duplicated().sum()),
        "missing_timestamps": int(len(expected.difference(df.index))),
        "monotonic_increasing": bool(df.index.is_monotonic_increasing),
        "duplicate_records": int(df.duplicated().sum()),
    }


def screen_physical(df, bounds=PHYSICAL_BOUNDS):
    """Set out-of-bounds values to NaN; return the cleaned frame and a report."""
    df = df.copy()
    rows = []
    for var, (lo, hi) in bounds.items():
        if var not in df.columns:
            continue
        bad = df[var].notna() & ((df[var] < lo) | (df[var] > hi))
        n = int(bad.sum())
        rows.append({"variable": var, "lower_bound": lo, "upper_bound": hi,
                     "n_rejected": n,
                     "pct_rejected": round(100 * n / len(df), 4),
                     "observed_min": df[var].min(), "observed_max": df[var].max()})
        if n:
            df.loc[bad, var] = np.nan
    return df, pd.DataFrame(rows)


def gap_profile(series):
    """Length distribution of the consecutive-NaN runs in a series."""
    isna = series.isna().values
    if not isna.any():
        return pd.Series(dtype="int64")
    # run-length encode the missing mask
    change = np.diff(np.concatenate(([0], isna.view(np.int8), [0])))
    starts = np.where(change == 1)[0]
    ends = np.where(change == -1)[0]
    return pd.Series(ends - starts).value_counts().sort_index()


def missingness_report(df, variables):
    """Per-variable missing counts split by short (interpolable) vs long gaps."""
    rows = []
    for var in variables:
        s = df[var]
        gaps = gap_profile(s)
        n_missing = int(s.isna().sum())
        if len(gaps):
            g = gaps[gaps.index <= MAX_INTERP_GAP]
            short = int(np.dot(np.asarray(g.index), np.asarray(g.values)))
        else:
            short = 0
        rows.append({
            "variable": var,
            "n_missing": n_missing,
            "pct_missing": round(100 * n_missing / len(df), 3),
            "n_gaps": int(gaps.sum()) if len(gaps) else 0,
            "longest_gap_h": int(gaps.index.max()) if len(gaps) else 0,
            "hours_in_short_gaps": short,
            "hours_in_long_gaps": n_missing - short,
            "pct_recoverable": round(100 * short / n_missing, 1) if n_missing else 0.0,
        })
    return pd.DataFrame(rows)


def impute_short_gaps(df, variables=IMPUTED_VARS, limit=MAX_INTERP_GAP,
                      causal=True):
    """Fill gaps of at most `limit` hours, with a per-variable indicator.

    The default is a *causal* last-observation-carried-forward fill. Linear
    interpolation would reconstruct an hour inside a gap from the measurement
    that closes it, that is, from an observation not yet available at the
    decision hour; using it would let information from t+1..t+3 enter a forecast
    issued at t. Because every hour in this record is a decision point, the
    convenience of interpolation is not worth the leakage, and the affected
    fraction is small enough (see the missingness report) that the choice
    changes coverage, not conclusions.

    The indicator is retained so that a model can condition on the fact of
    imputation rather than treating a carried-forward value as measured.
    Setting ``causal=False`` restores time-linear interpolation and is provided
    only for sensitivity analysis.
    """
    df = df.copy()
    for var in variables:
        was_missing = df[var].isna()
        if causal:
            df[var] = df[var].ffill(limit=limit)
        else:
            df[var] = df[var].interpolate(method="time", limit=limit,
                                          limit_area="inside")
        df[f"{var}_imputed"] = (was_missing & df[var].notna()).astype("int8")
    return df


def build(raw_glob="omni2_raw/omni2_*.dat", out_dir="data/processed",
          horizon=24, thresholds=(5, 7)):
    files = sorted(glob.glob(raw_glob))
    if not files:
        raise FileNotFoundError(f"no OMNI2 files matched {raw_glob!r}; "
                                "run src/fetch_omni2.py first")
    print(f"[1/6] loading {len(files)} yearly files ...")
    df = load_omni2(files)

    print("[2/6] auditing the time index ...")
    index_audit = audit_time_index(df)
    for k, v in index_audit.items():
        print(f"      {k}: {v}")

    print("[3/6] physical-plausibility screen ...")
    df, phys = screen_physical(df)
    print(phys.to_string(index=False))

    print("[4/6] missingness and gap profile ...")
    miss_before = missingness_report(df, IMPUTED_VARS)
    print(miss_before.to_string(index=False))

    print(f"[5/6] causal fill of gaps <= {MAX_INTERP_GAP} h ...")
    df = impute_short_gaps(df)
    miss_after = missingness_report(df, IMPUTED_VARS)

    print("[6/6] building 24-hour forecast labels ...")
    df = add_labels(df, horizon=horizon, thresholds=thresholds)

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "omni2_clean_1996_2025.parquet")
    df.to_parquet(out, compression="zstd")
    print(f"\nwrote {out}  ({os.path.getsize(out)/1e6:.1f} MB, {df.shape[0]:,} x {df.shape[1]})")

    log_dir = os.path.join(out_dir, "cleaning_log")
    os.makedirs(log_dir, exist_ok=True)
    pd.Series(index_audit).to_csv(os.path.join(log_dir, "index_audit.csv"))
    phys.to_csv(os.path.join(log_dir, "physical_screen.csv"), index=False)
    miss_before.to_csv(os.path.join(log_dir, "missingness_before.csv"), index=False)
    miss_after.to_csv(os.path.join(log_dir, "missingness_after.csv"), index=False)
    print(f"wrote cleaning log to {log_dir}/")
    return df


if __name__ == "__main__":
    build()
