"""
OMNI2 hourly parser for the Space-Weather capstone.

Loads NASA/GSFC OMNI2 fixed-width .dat files into a labelled pandas DataFrame:
selected solar-wind / IMF predictors + geomagnetic targets (Kp, Dst), with
fill values mapped to NaN, a UTC DatetimeIndex, and the supervised 24-hour
forecast labels used by the study.

Field definitions: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

# name -> (0-based column index, fill value). Kp is stored as Kp*10.
FIELDS = {
    "year":        (0,  None),
    "doy":         (1,  None),
    "hour":        (2,  None),
    "B_total":     (8,  999.9),     # |B| (nT)
    "By_GSM":      (15, 999.9),
    "Bz_GSM":      (16, 999.9),
    "proton_temp": (22, 9999999.),  # K
    "density":     (23, 999.9),     # n/cm^3
    "speed":       (24, 9999.),     # km/s
    "flow_press":  (28, 99.99),     # nPa
    "E_field":     (35, 999.99),    # mV/m
    "plasma_beta": (36, 999.99),
    "alfven_mach": (37, 999.9),
    "Kp_x10":      (38, 99),        # Kp*10
    "sunspot_R":   (39, 999),
    "Dst":         (40, 99999),     # nT
    "AE":          (41, 9999),      # nT
    "f107":        (50, 999.9),     # solar radio flux (sfu)
}

PREDICTORS = ["B_total", "By_GSM", "Bz_GSM", "proton_temp", "density", "speed",
              "flow_press", "E_field", "plasma_beta", "alfven_mach",
              "sunspot_R", "f107", "AE", "Kp", "Dst"]


def load_omni2(paths):
    """Load one or more omni2_YYYY.dat files into a tidy DataFrame."""
    if isinstance(paths, str):
        paths = [paths]
    frames = []
    for p in paths:
        raw = pd.read_csv(p, sep=r"\s+", header=None, engine="python")
        cols = {name: raw.iloc[:, idx] for name, (idx, _) in FIELDS.items()}
        df = pd.DataFrame(cols)
        for name, (_, fill) in FIELDS.items():
            if fill is not None:
                df.loc[df[name] >= fill, name] = np.nan
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    # real Kp value, and UTC timestamp from year/day-of-year/hour
    df["Kp"] = df["Kp_x10"] / 10.0
    df["time"] = (pd.to_datetime(df["year"].astype(int).astype(str) + df["doy"].astype(int).astype(str).str.zfill(3),
                                 format="%Y%j")
                  + pd.to_timedelta(df["hour"].astype(int), unit="h"))
    df = df.set_index("time").drop(columns=["Kp_x10"])
    return df


def add_labels(df, horizon=24, thresholds=(5, 7)):
    """Add the supervised 24-hour forecast labels used by the study:
       Y_kp{t} = 1 if max Kp over the next `horizon` hours >= t; min_dst_{h}h = min Dst over the window."""
    n = len(df)
    kp = df["Kp"].values
    dst = df["Dst"].values
    # windows over the NEXT `horizon` rows (t+1 .. t+horizon)
    for thr in thresholds:
        y = np.full(n, np.nan)
        if n > horizon:
            win = sliding_window_view(kp[1:], horizon)          # rows i+1..i+horizon
            y[: len(win)] = (np.nanmax(win, axis=1) >= thr).astype(float)
        df[f"Y_kp{thr}"] = y
    mind = np.full(n, np.nan)
    if n > horizon:
        winD = sliding_window_view(dst[1:], horizon)
        mind[: len(winD)] = np.nanmin(winD, axis=1)
    df[f"min_dst_{horizon}h"] = mind
    return df


if __name__ == "__main__":
    import sys
    d = add_labels(load_omni2(sys.argv[1:] or ["../data/omni2_2003_sample.dat"]))
    print(d.shape)
    print(d.head())
