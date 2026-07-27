"""
Feature engineering for the 24-hour geomagnetic-storm forecast.

Leakage discipline
------------------
Every feature is a function of information available at or before the decision
hour t. Rolling windows are trailing and closed on the left of the label window;
differences look backwards; no centred window, no forward fill across the
decision boundary, and no statistic computed on the full sample. The label,
built in ``omni2_parser.add_labels``, covers (t, t+24 h] and is therefore
strictly disjoint from the feature support.

The 27-day recurrence block deserves comment. Because OMNI2 time-shifts L1
measurements to their magnetosphere-arrival time, the solar wind that will
drive geomagnetic activity 24 hours from now has not been observed at time t.
Skill at this horizon must therefore come from three sources: persistence of
the current disturbance state, the ~27-day recurrence of high-speed streams
emanating from long-lived coronal holes, and the slowly varying solar-cycle
context. The feature blocks below encode each of these explicitly.
"""
import numpy as np
import pandas as pd

# Drivers that receive the full lag / rolling treatment. The rectified
# southward field and the coupling functions are included alongside the raw
# measurements because the physics acts on them, not on Bz: an hour of strong
# southward IMF and an hour of equally strong northward IMF are opposite in
# effect but identical in |Bz|, and only the rectified form separates them.
CORE_DRIVERS = ["Bz_GSM", "Bs", "B_total", "speed", "density", "flow_press",
                "E_field", "v_Bs", "newell", "AE", "Kp", "Dst"]

LAGS = [1, 3, 6, 12, 24]
ROLL_WINDOWS = [3, 6, 12, 24, 72]
DIFFS = [1, 3, 6]
SOLAR_ROTATION_H = 27 * 24  # Carrington recurrence period


def coupling_functions(df):
    """Physics-motivated solar-wind/magnetosphere coupling terms."""
    out = pd.DataFrame(index=df.index)
    by, bz, v = df["By_GSM"], df["Bz_GSM"], df["speed"]

    # Transverse IMF magnitude and IMF clock angle in the GSM y-z plane.
    b_t = np.sqrt(by ** 2 + bz ** 2)
    theta_c = np.arctan2(by, bz)
    out["B_transverse"] = b_t
    out["clock_angle_sin"] = np.sin(theta_c)
    out["clock_angle_cos"] = np.cos(theta_c)

    # Newell et al. (2007) universal coupling function, dPhi_MP/dt.
    out["newell"] = (v ** (4 / 3)) * (b_t ** (2 / 3)) * (np.abs(np.sin(theta_c / 2)) ** (8 / 3))

    # Southward IMF only: reconnection is driven by the negative Bz component,
    # so the rectified variable carries the physics that raw Bz dilutes.
    bs = (-bz).clip(lower=0)
    out["Bs"] = bs
    out["v_Bs"] = v * bs / 1000.0                  # motional electric field (mV/m)
    out["epsilon"] = (v * (df["B_total"] ** 2) *
                      (np.sin(theta_c / 2) ** 4)) / 1000.0   # Akasofu epsilon proxy
    return out


def lag_features(df, columns=CORE_DRIVERS, lags=LAGS):
    out = {}
    for c in columns:
        for L in lags:
            out[f"{c}_lag{L}"] = df[c].shift(L)
    return pd.DataFrame(out, index=df.index)


def rolling_features(df, columns=CORE_DRIVERS, windows=ROLL_WINDOWS):
    """Trailing-window statistics, closed at the decision hour t."""
    out = {}
    for c in columns:
        s = df[c]
        for w in windows:
            r = s.rolling(window=w, min_periods=max(2, w // 2))
            out[f"{c}_mean{w}"] = r.mean()
            out[f"{c}_max{w}"] = r.max()
            out[f"{c}_min{w}"] = r.min()
            out[f"{c}_std{w}"] = r.std()
    return pd.DataFrame(out, index=df.index)


def difference_features(df, columns=CORE_DRIVERS, periods=DIFFS):
    out = {}
    for c in columns:
        for p in periods:
            out[f"{c}_d{p}"] = df[c].diff(p)
    return pd.DataFrame(out, index=df.index)


def recurrence_features(df):
    """Conditions one solar rotation ago: the coronal-hole recurrence signal."""
    out = {}
    for c in ["Kp", "AE", "Dst", "speed"]:
        out[f"{c}_rot27"] = df[c].shift(SOLAR_ROTATION_H)
        # Mean over the same 24-hour window one rotation earlier: a direct
        # analogue of the quantity being forecast.
        out[f"{c}_rot27_mean24"] = (df[c].shift(SOLAR_ROTATION_H - 24)
                                    .rolling(24, min_periods=12).mean())
    return pd.DataFrame(out, index=df.index)


def calendar_features(df):
    """Cyclical encodings; no ordinal artefacts at the wrap-around."""
    out = pd.DataFrame(index=df.index)
    h = df.index.hour.values
    d = df.index.dayofyear.values
    out["hour_sin"] = np.sin(2 * np.pi * h / 24)
    out["hour_cos"] = np.cos(2 * np.pi * h / 24)
    out["doy_sin"] = np.sin(2 * np.pi * d / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * d / 365.25)
    return out


def solar_context(df):
    """Slowly varying solar-cycle amplitude and trend."""
    out = pd.DataFrame(index=df.index)
    for c in ["sunspot_R", "f107"]:
        # Trailing (not centred) smoothing keeps the feature causal.
        out[f"{c}_mean27d"] = df[c].rolling(SOLAR_ROTATION_H, min_periods=24 * 27 // 2).mean()
        out[f"{c}_mean365d"] = df[c].rolling(365 * 24, min_periods=24 * 30).mean()
    out["ssn_trend"] = out["sunspot_R_mean27d"] - out["sunspot_R_mean365d"]
    return out


def build_features(df, drop_warmup=True):
    """Assemble the full design matrix. Returns (X, meta) with a causal index."""
    base_cols = ["B_total", "By_GSM", "Bz_GSM", "proton_temp", "density", "speed",
                 "flow_press", "E_field", "plasma_beta", "alfven_mach",
                 "sunspot_R", "f107", "AE", "Kp", "Dst"]
    imputed_cols = [c for c in df.columns if c.endswith("_imputed")]

    coup = coupling_functions(df)
    enriched = pd.concat([df[base_cols], coup], axis=1)

    blocks = [
        enriched,
        df[imputed_cols],
        lag_features(enriched),
        rolling_features(enriched),
        difference_features(enriched),
        recurrence_features(enriched),
        calendar_features(df),
        solar_context(df),
    ]
    X = pd.concat(blocks, axis=1)
    X = X.loc[:, ~X.columns.duplicated()]

    if drop_warmup:
        # The longest backward dependency is the 365-day solar-context mean;
        # the 27-day recurrence block is the binding constraint for the rest.
        warmup = df.index.min() + pd.Timedelta(hours=SOLAR_ROTATION_H)
        X = X.loc[X.index >= warmup]
    return X


FEATURE_BLOCKS = {
    "raw drivers": "instantaneous solar-wind, IMF, solar and geomagnetic state at hour t",
    "coupling functions": "Newell dPhi/dt, Akasofu epsilon, rectified southward IMF, clock angle",
    "lags": f"values at t-{{{','.join(map(str, LAGS))}}} h for {len(CORE_DRIVERS)} core drivers",
    "trailing statistics": f"mean/max/min/sd over the previous {{{','.join(map(str, ROLL_WINDOWS))}}} h",
    "rates of change": f"backward differences over {{{','.join(map(str, DIFFS))}}} h",
    "recurrence": "state one Carrington rotation (27 d) earlier, incl. the matched 24 h window",
    "calendar": "cyclical hour-of-day and day-of-year encodings",
    "solar context": "trailing 27-day and 365-day sunspot / F10.7 means and their difference",
    "missingness indicators": "per-variable flag marking interpolated hours",
}


if __name__ == "__main__":
    d = pd.read_parquet("data/processed/omni2_clean_1996_2025.parquet")
    X = build_features(d)
    print(f"design matrix: {X.shape[0]:,} rows x {X.shape[1]} features")
    print(f"period: {X.index.min()} -> {X.index.max()}")
