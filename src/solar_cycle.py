"""
Solar-cycle phase labelling for the 1996-2025 study period.

RQ3 asks whether forecast skill and calibration are stable across solar-cycle
phase, which requires an operational definition of "phase" that is reproducible
rather than read off a figure by eye. The procedure below is data-driven: it
smooths the daily sunspot number carried in OMNI2 to the conventional 13-month
scale, splits the record at the published cycle boundaries, and then classifies
each hour from the smoothed amplitude and its sign of change within its own
cycle.

Classifying by within-cycle quantiles rather than by absolute sunspot number
matters because cycles 23, 24 and 25 differ substantially in amplitude: an
absolute threshold would label most of the weak cycle 24 as "minimum" and so
confound cycle strength with cycle phase.
"""
import numpy as np
import pandas as pd

# Cycle minima (NOAA/SILSO). The study period opens in the cycle-23 rise and
# closes inside cycle 25.
CYCLE_BOUNDS = [
    ("23", "1996-08-01", "2008-12-01"),
    ("24", "2008-12-01", "2019-12-01"),
    ("25", "2019-12-01", "2026-01-01"),
]

PHASES = ["minimum", "rising", "maximum", "declining"]


def smoothed_ssn(df, window_hours=13 * 30 * 24):
    """13-month centred moving average of the sunspot number, hourly index."""
    return (df["sunspot_R"]
            .rolling(window=window_hours, center=True, min_periods=window_hours // 4)
            .mean())


def label_phases(df, lo_q=0.25, hi_q=0.75):
    """Return a categorical Series of solar-cycle phase, one value per hour.

    Within each cycle: amplitude below `lo_q` is minimum, above `hi_q` is
    maximum, and the intermediate band is split into rising or declining by the
    sign of the smoothed derivative.
    """
    ssn = smoothed_ssn(df)
    slope = ssn.diff(periods=30 * 24)          # change over ~1 month
    phase = pd.Series(index=df.index, dtype="object")

    for name, start, end in CYCLE_BOUNDS:
        m = (df.index >= start) & (df.index < end)
        if not m.any():
            continue
        a = ssn[m]
        lo, hi = a.quantile(lo_q), a.quantile(hi_q)
        p = np.where(a <= lo, "minimum",
                     np.where(a >= hi, "maximum",
                              np.where(slope[m] > 0, "rising", "declining")))
        phase[m] = p

    # The first months of the record precede the centred window; carry the
    # first resolved label backwards rather than dropping the observations.
    phase = phase.bfill().ffill()
    return pd.Categorical(phase, categories=PHASES, ordered=False)


def add_cycle_features(df):
    """Attach solar-cycle number and phase to the frame."""
    df = df.copy()
    cyc = pd.Series(index=df.index, dtype="object")
    for name, start, end in CYCLE_BOUNDS:
        cyc[(df.index >= start) & (df.index < end)] = name
    df["solar_cycle"] = cyc.bfill()
    df["cycle_phase"] = label_phases(df)
    return df


def storm_events(df, col="Kp", threshold=5.0, min_separation_h=24):
    """Identify distinct geomagnetic storm events for effective-sample accounting.

    Consecutive hours above `threshold` belong to the same event; two episodes
    separated by fewer than `min_separation_h` quiet hours are merged, because
    the ring current has not recovered and the second episode is not an
    independent draw.
    """
    above = (df[col] >= threshold).values
    idx = df.index
    events, start, last = [], None, None
    for i, flag in enumerate(above):
        if flag:
            if start is None:
                start = i
            last = i
        elif start is not None and (i - last) >= min_separation_h:
            events.append((idx[start], idx[last]))
            start, last = None, None
    if start is not None:
        events.append((idx[start], idx[last]))
    out = pd.DataFrame(events, columns=["onset", "end"])
    out["duration_h"] = ((out["end"] - out["onset"]).dt.total_seconds() / 3600 + 1).astype(int)
    return out
