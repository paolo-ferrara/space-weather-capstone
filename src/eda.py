"""
Exploratory analysis and report figures for the 24-hour storm-forecast study.

Every figure here is built to carry one interpretable claim about the data that
bears on a research question; none is decorative. Figure numbers follow the
Interim Report. Titles are deliberately omitted from the graphics because APA
places the figure number and title in the document text above the figure.

Run:  python src/eda.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viz  # noqa: E402
from viz import (BLUE, ORANGE, AQUA, REFERENCE, INK_SECONDARY, INK_MUTED,
                 SEQ_BLUE, DIVERGING, save)  # noqa: E402
from solar_cycle import add_cycle_features, storm_events, PHASES  # noqa: E402
from features import coupling_functions  # noqa: E402

CLEAN = "data/processed/omni2_clean_1996_2025.parquet"
IMG = "images"
RES = "results"

DRIVERS = ["Bz_GSM", "Bs", "B_total", "speed", "density", "flow_press",
           "E_field", "v_Bs", "newell", "epsilon", "AE", "Kp", "Dst",
           "sunspot_R", "f107", "plasma_beta", "alfven_mach"]


def load():
    df = pd.read_parquet(CLEAN)
    df = add_cycle_features(df)
    return pd.concat([df, coupling_functions(df)], axis=1)


# --------------------------------------------------------------------------
# Figure 2 - data completeness by variable and year
# --------------------------------------------------------------------------
def fig_completeness(df):
    cols = ["B_total", "By_GSM", "Bz_GSM", "speed", "density", "proton_temp",
            "flow_press", "E_field", "plasma_beta", "alfven_mach", "f107",
            "sunspot_R", "AE", "Kp", "Dst"]
    m = (df[cols].isna().groupby(df.index.year).mean() * 100).T

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    im = ax.imshow(m.values, aspect="auto", cmap=SEQ_BLUE, vmin=0, vmax=12)
    ax.set_xticks(range(0, len(m.columns), 3))
    ax.set_xticklabels(m.columns[::3], rotation=0)
    ax.set_yticks(range(len(m.index)))
    ax.set_yticklabels(m.index)
    ax.set_xlabel("Year")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.03)
    cb.set_label("Missing (%)", size=8)
    cb.outline.set_visible(False)
    # direct labels on the worst cells: the relief for a sub-3:1 ramp step
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if m.values[i, j] >= 6:
                ax.text(j, i, f"{m.values[i, j]:.0f}", ha="center", va="center",
                        size=6, color="#ffffff")
    save(fig, f"{IMG}/fig02_completeness.png")
    m.round(2).to_csv(f"{RES}/completeness_by_year.csv")
    return m


# --------------------------------------------------------------------------
# Figure 3 - solar-cycle context and annual storm activity (small multiples,
# never a second y-axis)
# --------------------------------------------------------------------------
def fig_solar_context(df):
    monthly = df["sunspot_R"].resample("MS").mean()
    smoothed = monthly.rolling(13, center=True, min_periods=7).mean()
    annual = df.groupby(df.index.year)["Y_kp5"].mean() * 100
    annual.index = pd.to_datetime(annual.index.astype(str) + "-07-01")

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True,
                             gridspec_kw={"hspace": 0.18})
    ax = axes[0]
    ax.plot(monthly.index, monthly.values, color=INK_MUTED, lw=0.8)
    ax.plot(smoothed.index, smoothed.values, color=BLUE, lw=2.0)
    ax.set_ylabel("Sunspot number")
    ax.text(smoothed.idxmax(), smoothed.max() + 8, "13-month smoothed",
            color=BLUE, size=8, ha="center")
    for name, lo, hi in [("23", "1996-08-01", "2008-12-01"),
                         ("24", "2008-12-01", "2019-12-01"),
                         ("25", "2019-12-01", "2026-01-01")]:
        ax.axvline(pd.Timestamp(lo), color=REFERENCE, lw=0.7, ls=":")
        mid = pd.Timestamp(lo) + (pd.Timestamp(hi) - pd.Timestamp(lo)) / 2
        ax.text(mid, ax.get_ylim()[1] * 0.93, f"Cycle {name}",
                ha="center", size=8, color=INK_SECONDARY)

    ax = axes[1]
    ax.bar(annual.index, annual.values, width=280, color=ORANGE, alpha=0.9)
    ax.set_ylabel("Hours with a storm\nin the next 24 h (%)")
    ax.set_xlabel("Year")
    for lo in ["1996-08-01", "2008-12-01", "2019-12-01"]:
        ax.axvline(pd.Timestamp(lo), color=REFERENCE, lw=0.7, ls=":")
    hi_year = annual.idxmax()
    ax.annotate(f"{annual.max():.0f}%  (2003, Halloween storms)",
                xy=(hi_year, annual.max()), xytext=(0, 6),
                textcoords="offset points", ha="center", size=8, color=ORANGE)
    save(fig, f"{IMG}/fig03_solar_context.png")


# --------------------------------------------------------------------------
# Figure 4 - storm prevalence and event counts by solar-cycle phase (RQ3)
# --------------------------------------------------------------------------
def fig_phase_prevalence(df, events):
    g = df.groupby("cycle_phase", observed=True).agg(
        hours=("Kp", "size"), prev5=("Y_kp5", "mean"), prev7=("Y_kp7", "mean"),
        mean_ssn=("sunspot_R", "mean"))
    g[["prev5", "prev7"]] *= 100
    g = g.reindex(PHASES)
    ev_phase = pd.Series(df["cycle_phase"].reindex(events["onset"]).values).value_counts()
    g["events"] = [int(ev_phase.get(p, 0)) for p in g.index]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"wspace": 0.32})
    x = np.arange(len(g))
    ax = axes[0]
    ax.bar(x - 0.19, g["prev5"], width=0.36, color=BLUE, label="Kp $\\geq$ 5 (onset)")
    ax.bar(x + 0.19, g["prev7"], width=0.36, color=ORANGE, label="Kp $\\geq$ 7 (severe)")
    for xi, (a, b) in enumerate(zip(g["prev5"], g["prev7"])):
        ax.text(xi - 0.19, a + 0.3, f"{a:.1f}", ha="center", size=7.5, color=INK_SECONDARY)
        ax.text(xi + 0.19, b + 0.3, f"{b:.1f}", ha="center", size=7.5, color=INK_SECONDARY)
    ax.set_xticks(x); ax.set_xticklabels([p.capitalize() for p in g.index], size=8)
    ax.set_ylabel("Prevalence (%)")
    ax.legend(loc="upper left")

    ax = axes[1]
    ax.bar(x, g["events"], width=0.55, color=AQUA)
    for xi, v in enumerate(g["events"]):
        ax.text(xi, v + 4, str(v), ha="center", size=7.5, color=INK_SECONDARY)
    ax.axhline(45, color=REFERENCE, ls="--", lw=1.0)
    ax.text(len(g) - 0.5, 52, "45 = ANOVA minimum per group", ha="right",
            size=7.5, color=INK_SECONDARY)
    ax.set_xticks(x); ax.set_xticklabels([p.capitalize() for p in g.index], size=8)
    ax.set_ylabel("Independent storm events")
    save(fig, f"{IMG}/fig04_phase_prevalence.png")
    g.round(2).to_csv(f"{RES}/phase_summary.csv")
    return g


# --------------------------------------------------------------------------
# Figure 5 - the two supervised targets
# --------------------------------------------------------------------------
def fig_targets(df):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.28})
    ax = axes[0]
    kp = df["Kp"].dropna()
    counts = kp.value_counts().sort_index()
    ax.bar(counts.index, counts.values, width=0.28, color=BLUE)
    ax.axvline(5, color=ORANGE, lw=1.2, ls="--")
    ax.axvline(7, color=REFERENCE, lw=1.2, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("Kp (3-hourly index, hourly record)")
    ax.set_ylabel("Hours (log scale)")
    ax.text(5.1, counts.max() * 0.5, "Kp = 5\nonset", size=7.5, color=ORANGE)
    ax.text(7.1, counts.max() * 0.05, "Kp = 7\nsevere", size=7.5, color=INK_SECONDARY)

    ax = axes[1]
    d = df["min_dst_24h"].dropna()
    ax.hist(d, bins=120, color=BLUE)
    ax.set_yscale("log")
    ax.set_xlabel("Minimum Dst over the next 24 h (nT)")
    ax.set_ylabel("Hours (log scale)")
    ax.axvline(-100, color=ORANGE, lw=1.2, ls="--")
    ax.text(-118, 8e3, "$-$100 nT\nintense storm", size=7.5, color=ORANGE, ha="right")
    ax.annotate("Nov 2003: $-$422 nT", xy=(d.min(), 1.6), xytext=(-330, 60),
                size=7.5, color=INK_SECONDARY,
                arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=0.7))
    save(fig, f"{IMG}/fig05_targets.png")


# --------------------------------------------------------------------------
# Figure 6 - conditional event rate by driver decile
# --------------------------------------------------------------------------
def fig_driver_response(df):
    panels = [("newell", "Newell coupling $d\\Phi/dt$"),
              ("v_Bs", "Rectified merging field $v\\,B_s$ (mV/m)"),
              ("speed", "Solar-wind speed (km/s)"),
              ("Dst", "Dst at the decision hour (nT)")]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.5), gridspec_kw={"wspace": 0.34})
    base = df["Y_kp5"].mean() * 100
    rows = []
    for ax, (var, label) in zip(axes, panels):
        q = pd.qcut(df[var], 10, labels=False, duplicates="drop")
        r = df.groupby(q, observed=True)["Y_kp5"].mean() * 100
        centres = df.groupby(q, observed=True)[var].median()
        ax.plot(range(len(r)), r.values, color=BLUE, marker="o", ms=3.5, lw=1.5)
        ax.axhline(base, color=REFERENCE, ls="--", lw=1.0)
        ax.set_title(label, size=8, pad=6)
        ax.set_xlabel("Decile", size=8)
        ax.set_xticks([0, len(r) // 2, len(r) - 1])
        ax.set_xticklabels(["1", str(len(r) // 2 + 1), str(len(r))])
        rows.append(pd.DataFrame({"variable": var, "decile": range(1, len(r) + 1),
                                  "median_value": centres.values,
                                  "event_rate_pct": r.values}))
    axes[0].set_ylabel("P(storm in next 24 h) %")
    axes[0].text(0.2, base + 1.5, f"base rate {base:.1f}%", size=7.5,
                 color=INK_SECONDARY)
    save(fig, f"{IMG}/fig06_driver_response.png")
    pd.concat(rows).to_csv(f"{RES}/driver_decile_response.csv", index=False)


# --------------------------------------------------------------------------
# Figure 7 - driver correlation structure (diverging scale about zero)
# --------------------------------------------------------------------------
def fig_correlation(df):
    c = df[DRIVERS].corr()
    fig, ax = plt.subplots(figsize=(5.9, 5.2))
    im = ax.imshow(c.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(DRIVERS))); ax.set_xticklabels(DRIVERS, rotation=90, size=7.5)
    ax.set_yticks(range(len(DRIVERS))); ax.set_yticklabels(DRIVERS, size=7.5)
    ax.grid(False)
    for i in range(len(DRIVERS)):
        for j in range(len(DRIVERS)):
            v = c.values[i, j]
            if abs(v) >= 0.7 and i != j:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", size=6,
                        color="#ffffff" if abs(v) > 0.85 else "#0b0b0b")
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045)
    cb.set_label("Pearson r", size=8); cb.outline.set_visible(False)
    save(fig, f"{IMG}/fig07_correlation.png")
    c.round(3).to_csv(f"{RES}/driver_correlation.csv")
    return c


# --------------------------------------------------------------------------
# Figure 8 - superposed epoch analysis around storm onset (RQ2 lead time)
# --------------------------------------------------------------------------
def fig_superposed_epoch(df, events, pre=48, post=24):
    variables = [("Bs", "Southward IMF $B_s$ (nT)"),
                 ("speed", "Solar-wind speed (km/s)"),
                 ("newell", "Newell coupling $d\\Phi/dt$"),
                 ("flow_press", "Dynamic pressure (nPa)")]
    idx = df.index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    onsets = pos.reindex(events["onset"]).dropna().astype(int).values
    onsets = onsets[(onsets >= pre) & (onsets < len(idx) - post)]
    lags = np.arange(-pre, post + 1)

    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.6), gridspec_kw={"wspace": 0.36})
    rows = []
    for ax, (var, label) in zip(axes, variables):
        v = df[var].to_numpy()
        stack = np.vstack([v[o - pre:o + post + 1] for o in onsets])
        med = np.nanmedian(stack, axis=0)
        q1 = np.nanpercentile(stack, 25, axis=0)
        q3 = np.nanpercentile(stack, 75, axis=0)
        # Reference level is the variable's routine upper quartile over the
        # whole record. A multiplicative rule would be meaningless for a
        # rectified variable such as Bs, whose quiet median is essentially
        # zero; an absolute quantile is scale-free and reads the same way for
        # every panel: the hour at which the typical storm-bound driver rises
        # above what it does in the top quarter of ordinary hours.
        quiet = np.nanpercentile(v, 75)
        ax.fill_between(lags, q1, q3, color=BLUE, alpha=0.18, linewidth=0)
        ax.plot(lags, med, color=BLUE, lw=1.6)
        ax.axvline(0, color=ORANGE, lw=1.1, ls="--")
        ax.axhline(quiet, color=REFERENCE, lw=0.9, ls=":")
        # first lag from which the median stays above that level up to onset
        pre_med = med[:pre]
        above = pre_med > quiet
        dep = None
        for k in range(len(above)):
            if above[k] and above[k:].all():
                dep = k
                break
        if dep is not None:
            ax.annotate(f"{lags[dep]:+d} h", xy=(lags[dep], med[dep]),
                        xytext=(-4, 14), textcoords="offset points", size=7.5,
                        color=AQUA, ha="right",
                        arrowprops=dict(arrowstyle="-", color=AQUA, lw=0.7))
            rows.append({"variable": var, "first_departure_h": int(lags[dep]),
                         "reference_q75": round(float(quiet), 3),
                         "peak_median": round(float(np.nanmax(med)), 3)})
        ax.set_title(label, size=8, pad=6)
        ax.set_xlabel("Hours from onset", size=8)
        ax.set_xticks([-48, -24, 0, 24])
    axes[0].set_ylabel("Median (IQR shaded)")
    save(fig, f"{IMG}/fig08_superposed_epoch.png")
    out = pd.DataFrame(rows)
    out.to_csv(f"{RES}/superposed_epoch.csv", index=False)
    return out


def main():
    viz.use_report_style()
    os.makedirs(IMG, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    print("loading ...")
    df = load()
    events = storm_events(df, threshold=5.0)
    print(f"{len(df):,} hours, {len(events)} independent Kp>=5 events\n")

    print("Figure 2 - completeness");        fig_completeness(df)
    print("Figure 3 - solar-cycle context"); fig_solar_context(df)
    print("Figure 4 - phase prevalence");    g = fig_phase_prevalence(df, events)
    print("Figure 5 - target distributions"); fig_targets(df)
    print("Figure 6 - driver response");     fig_driver_response(df)
    print("Figure 7 - correlation");         c = fig_correlation(df)
    print("Figure 8 - superposed epoch");    se = fig_superposed_epoch(df, events)

    print("\nphase summary:\n", g.to_string())
    print("\nsuperposed-epoch departures:\n", se.to_string(index=False))
    hi = (c.abs().where(~np.eye(len(c), dtype=bool)).stack()
          .sort_values(ascending=False).head(8))
    print("\nstrongest driver correlations:\n", hi.round(3).to_string())


if __name__ == "__main__":
    main()
