"""
Mapping Humanitarian Harm - v1.0
Organized violence (UCDP GED v26.1) and forced displacement (UNHCR) for Nigeria, Sudan, Ethiopia, 2015-2025.

Run from the project root:   python analysis.py
Needs: the UCDP download (zip or csv, filename containing "ged") in data/raw/ or the project root.
UNHCR data is downloaded from the UNHCR Refugee Statistics API on first run and cached in data/raw/.
"""
from pathlib import Path
import json
import time
import zipfile
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# ============================================================
# 0. SETTINGS
# ============================================================
COUNTRIES = {"Nigeria": "NGA", "Sudan": "SDN", "Ethiopia": "ETH"}   # UCDP name -> ISO3
# The UNHCR API filter may use UNHCR's own codes, which differ from ISO3 for some countries; we try each in turn
UNHCR_CODES = {"Nigeria": ["NGA", "NIG"], "Sudan": ["SDN", "SUD"], "Ethiopia": ["ETH"]}
DARK = False   # set True and re-run for dark-background LinkedIn versions (files get a _dark suffix)
START, END = 2015, 2025
UCDP_SRC = "UCDP GED v26.1 (Uppsala Conflict Data Program)"
UNHCR_SRC = "UNHCR Refugee Data Finder"
COLORS = ({"Nigeria": "#3ddc97", "Sudan": "#ff8a3d", "Ethiopia": "#6ea8fe"} if DARK else
          {"Nigeria": "#1b7f5c", "Sudan": "#b5532a", "Ethiopia": "#3b5bdb"})
FG = "white" if DARK else "black"
SUFFIX = "_dark" if DARK else ""

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
RAW_DIR, PROCESSED, FIGURES, REPORT = (ROOT / "data" / "raw", ROOT / "data" / "processed",
                                       ROOT / "figures", ROOT / "report")
for folder in (RAW_DIR, PROCESSED, FIGURES, REPORT):
    folder.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
if DARK:
    plt.rcParams.update({"figure.facecolor": "#0f1b2d", "axes.facecolor": "#0f1b2d", "savefig.facecolor": "#0f1b2d",
                         "text.color": "white", "axes.labelcolor": "white", "xtick.color": "white", "ytick.color": "white",
                         "axes.edgecolor": "white", "legend.facecolor": "#0f1b2d", "legend.edgecolor": "none"})
thousands = FuncFormatter(lambda x, _: f"{x:,.0f}")


def finish(fig, name, note):
    """Add a source note, tidy the layout, save, close."""
    fig.text(0.01, 0.01, note, fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(FIGURES / name.replace(".png", f"{SUFFIX}.png"), dpi=200)
    plt.close(fig)


# ============================================================
# 1. LOAD UCDP
# ============================================================
candidates = [p for folder in (RAW_DIR, ROOT) for p in folder.iterdir()
              if p.is_file() and "ged" in p.name.lower() and p.suffix.lower() in (".zip", ".csv", "")
              and p.name != "analysis.py"]
if not candidates:
    raise FileNotFoundError(f"No UCDP GED file found in {RAW_DIR} or {ROOT}")
RAW = candidates[0]
print("Using UCDP file:", RAW)
compression = "zip" if zipfile.is_zipfile(RAW) else None
ged = pd.read_csv(RAW, low_memory=False, compression=compression)

needed = ["id", "year", "country", "type_of_violence", "best", "low", "high", "deaths_civilians",
          "event_clarity", "where_prec", "date_prec", "latitude", "longitude", "adm_1"]
missing = [c for c in needed if c not in ged.columns]
assert not missing, f"Missing columns: {missing}"
not_found = [c for c in COUNTRIES if c not in set(ged["country"])]
assert not not_found, f"Country names not found in UCDP: {not_found}"
print("Full UCDP dataset:", ged.shape)

df = ged[ged["country"].isin(COUNTRIES) & ged["year"].between(START, END)].copy()
print("Filtered:", df.shape)
print(df.groupby("country").size())

# ============================================================
# 2. UCDP DATA QUALITY (flag, never delete)
# ============================================================
df["clean"] = (df["date_prec"] == 1) & (df["event_clarity"] == 1)   # exact date AND high clarity
quality = {
    "duplicate_ids": int(df["id"].duplicated().sum()),
    "low_gt_best": int((df["low"] > df["best"]).sum()),
    "best_gt_high": int((df["best"] > df["high"]).sum()),
    "clarity2_share": float((df["event_clarity"] == 2).mean()),
    "coarse_location_share": float((df["where_prec"] >= 4).mean()),
    "inexact_date_share": float((df["date_prec"] > 1).mean()),
    "clean_share": float(df["clean"].mean()),
}
print("\n--- UCDP data quality ---")
for k, v in quality.items():
    print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")

# ============================================================
# 3. UCDP YEARLY TABLES
# ============================================================
full_index = pd.MultiIndex.from_product([list(COUNTRIES), range(START, END + 1)], names=["country", "year"])
main = df.groupby(["country", "year"]).agg(
    events=("id", "count"), deaths_best=("best", "sum"), deaths_low=("low", "sum"),
    deaths_high=("high", "sum"), civilian_deaths_best=("deaths_civilians", "sum"))
clean = df[df["clean"]].groupby(["country", "year"]).agg(
    events_clean=("id", "count"), deaths_best_clean=("best", "sum"))
yearly = main.join(clean, how="outer").reindex(full_index).fillna(0).astype(int).reset_index()
print("\n--- UCDP yearly summary ---")
print(yearly.to_string(index=False))
yearly.to_csv(PROCESSED / "ucdp_yearly.csv", index=False)

by_type = df.groupby(["country", "year", "type_of_violence"])["best"].sum().reset_index()
by_type["violence_type"] = by_type["type_of_violence"].map(
    {1: "State-based", 2: "Non-state", 3: "One-sided (vs civilians)"})

# Biggest events in each country's peak-death year: is one year driven by a few events?
top_cols = [c for c in ["id", "country", "year", "date_start", "date_end", "date_prec", "event_clarity",
                        "where_prec", "adm_1", "dyad_name", "low", "best", "high"] if c in df.columns]
top_frames, concentration = [], {}
for c in COUNTRIES:
    d = yearly[yearly["country"] == c]
    peak_year = int(d.loc[d["deaths_best"].idxmax(), "year"])
    sub = df[(df["country"] == c) & (df["year"] == peak_year)]
    top = sub.sort_values("best", ascending=False).head(10)
    tot = sub["best"].sum()
    lowq = sub.loc[(sub["date_prec"] > 1) | (sub["event_clarity"] == 2), "best"].sum()
    concentration[c] = (peak_year, float(top["best"].sum() / tot) if tot else float("nan"),
                        float(lowq / tot) if tot else float("nan"))
    top_frames.append(top[top_cols])
    print(f"\n{c} peak year {peak_year}: top 10 events = {concentration[c][1]:.1%} of that year's best-estimate deaths")
    print(top[top_cols].to_string(index=False))
pd.concat(top_frames).to_csv(PROCESSED / "top_events_peak_years.csv", index=False)

# ============================================================
# 4. UNHCR DISPLACEMENT (API -> cache -> optional manual CSV)
# ============================================================
API = "https://api.unhcr.org/population/v1/population/"
POP_COLS = ["refugees", "asylum_seekers", "idps", "oip"]
MANUAL_RENAME = {"Year": "year", "Country of origin (ISO)": "coo_iso", "Country of asylum (ISO)": "coa_iso",
                 "Refugees under UNHCR's mandate": "refugees", "Asylum-seekers": "asylum_seekers",
                 "IDPs of concern to UNHCR": "idps", "Other people in need of international protection": "oip"}


def pull_unhcr(code):
    """Download every page for one origin-country code. Returns a list of row dicts (may be empty)."""
    rows, page = [], 1
    while True:
        params = {"limit": 100, "page": page, "yearFrom": START, "yearTo": END, "coo": code, "coa_all": "true"}
        req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params),
                                     headers={"User-Agent": "humanitarian-harm-student-project"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.load(resp)
        rows += data.get("items", [])
        if page >= int(data.get("maxPages", 1)):
            return rows
        page += 1
        time.sleep(0.3)


def fetch_unhcr(country):
    """All UNHCR rows with this country of origin, every country of asylum, START-END. Cached as CSV (never empty)."""
    cache = RAW_DIR / f"unhcr_{COUNTRIES[country]}_{START}_{END}.csv"
    if cache.exists() and cache.stat().st_size > 5:
        try:
            cached = pd.read_csv(cache)
            if len(cached):
                return cached
        except pd.errors.EmptyDataError:
            pass
    for code in UNHCR_CODES[country]:
        rows = pull_unhcr(code)
        if rows:
            print(f"  {country}: {len(rows)} rows using UNHCR code '{code}'")
            out = pd.DataFrame(rows)
            out.to_csv(cache, index=False)
            return out
        print(f"  {country}: code '{code}' returned no rows")
    raise RuntimeError(f"UNHCR API returned no data for {country}")


def load_manual(path):
    """Fallback: a CSV downloaded by hand from the UNHCR Refugee Data Finder (header row starts with 'Year')."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    skip = next(i for i, ln in enumerate(lines) if ln.startswith("Year"))
    return pd.read_csv(path, skiprows=skip, encoding="utf-8-sig").rename(columns=MANUAL_RENAME)


unhcr, unhcr_error = None, None
try:
    manual = RAW_DIR / "unhcr_manual.csv"
    if manual.exists():
        print("\nUsing manual UNHCR file:", manual)
        raw_u = load_manual(manual)
    else:
        print("\nFetching UNHCR data (cached after first run)...")
        raw_u = pd.concat([fetch_unhcr(c) for c in COUNTRIES], ignore_index=True)
    print("UNHCR columns:", raw_u.columns.tolist())
    assert {"year", "coo_iso"} <= set(raw_u.columns), "UNHCR data lacks year / coo_iso columns"
    for col in POP_COLS:                                   # counts may arrive as strings; '-' = not reported
        raw_u[col] = pd.to_numeric(raw_u[col], errors="coerce").fillna(0) if col in raw_u.columns else 0
    raw_u["year"] = pd.to_numeric(raw_u["year"], errors="coerce")
    raw_u = raw_u[raw_u["coo_iso"].isin(COUNTRIES.values()) & raw_u["year"].between(START, END)]
    iso_to_name = {v: k for k, v in COUNTRIES.items()}
    raw_u["country"] = raw_u["coo_iso"].map(iso_to_name)
    absent = [c for c in COUNTRIES if c not in set(raw_u["country"])]
    if absent:
        print("WARNING: no UNHCR rows for", absent, "- coo_iso values seen:", raw_u["coo_iso"].unique()[:10])
    unhcr = (raw_u.groupby(["country", "year"])[POP_COLS].sum().reset_index())
    unhcr["year"] = unhcr["year"].astype(int)
    unhcr["displaced_total"] = unhcr[POP_COLS].sum(axis=1)
    unhcr.to_csv(PROCESSED / "unhcr_displaced_by_origin.csv", index=False)
    print("\n--- UNHCR displaced persons by country of origin (end-of-year stocks) ---")
    print(unhcr.to_string(index=False))
except Exception as exc:                                    # keep going: UCDP outputs are still valid
    unhcr_error = f"{type(exc).__name__}: {exc}"
    print("\n!!! UNHCR step failed:", unhcr_error)
    print("UCDP outputs will still be produced. See README for the manual-download fallback.")

merged, corr = None, {}
if unhcr is not None:
    merged = yearly.merge(unhcr, on=["country", "year"], how="left").sort_values(["country", "year"])
    merged["displaced_change"] = merged.groupby("country")["displaced_total"].diff()
    merged.to_csv(PROCESSED / "merged_violence_displacement.csv", index=False)
    for c in COUNTRIES:
        m = merged[merged["country"] == c].dropna(subset=["displaced_change"])
        corr[c] = (float(m["deaths_best"].corr(m["displaced_change"])) if len(m) >= 5 else float("nan"), len(m))
    print("\nCorrelation (deaths vs year-on-year CHANGE in displaced stock), descriptive only:", corr)

# ============================================================
# 5. FIGURES
# ============================================================
# Fig 1: events per year
fig, ax = plt.subplots(figsize=(8, 4.5))
for c in COUNTRIES:
    d = yearly[yearly["country"] == c]
    ax.plot(d["year"], d["events"], marker="o", label=c, color=COLORS[c])
ax.set_title("UCDP-recorded organized-violence events per year")
ax.set_xlabel("Year"); ax.set_ylabel("Number of events"); ax.set_xticks(range(START, END + 1))
ax.legend(frameon=False)
fig.suptitle("")
finish(fig, "fig1_events_per_year.png", f"Source: {UCDP_SRC}. Events with at least 1 direct death only.")

# Fig 2: deaths with low-high range and a stricter 'exact date + high clarity' series
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, c in zip(axes, COUNTRIES):
    d = yearly[yearly["country"] == c]
    ax.fill_between(d["year"], d["deaths_low"], d["deaths_high"], alpha=0.25, color=COLORS[c], label="Low-high range")
    ax.plot(d["year"], d["deaths_best"], marker="o", color=COLORS[c], label="Best estimate")
    ax.plot(d["year"], d["deaths_best_clean"], linestyle="--", color=FG, label="Exact-date, high-clarity events only")
    ax.set_title(c); ax.set_xlabel("Year"); ax.set_xticks(range(START, END + 1, 2))
    ax.yaxis.set_major_formatter(thousands); ax.legend(frameon=False, fontsize=7)
axes[0].set_ylabel("Estimated direct deaths")
fig.suptitle("UCDP estimated deaths in recorded events (recorded events, not all mortality)")
finish(fig, "fig2_deaths_by_year.png", f"Source: {UCDP_SRC}. Sum of event-level low/best/high estimates.")

# Fig 3: deaths by type of violence
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, c in zip(axes, COUNTRIES):
    d = (by_type[by_type["country"] == c].pivot(index="year", columns="violence_type", values="best")
         .reindex(range(START, END + 1)).fillna(0))
    d.plot(kind="bar", stacked=True, ax=ax, width=0.8)
    ax.set_title(c); ax.set_xlabel("Year"); ax.legend(frameon=False, fontsize=7)
    ax.yaxis.set_major_formatter(thousands)
axes[0].set_ylabel("Best-estimate deaths")
fig.suptitle("UCDP deaths by type of violence (type 3 = armed actor against unarmed civilians)")
finish(fig, "fig3_deaths_by_type.png", f"Source: {UCDP_SRC}.")

# Fig 2b: stricter subset only, linear scale (readable even when one year dominates Fig 2)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, c in zip(axes, COUNTRIES):
    d = yearly[yearly["country"] == c]
    ax.bar(d["year"], d["deaths_best_clean"], color=COLORS[c])
    ax.set_title(c); ax.set_xlabel("Year"); ax.set_xticks(range(START, END + 1, 2)); ax.yaxis.set_major_formatter(thousands)
axes[0].set_ylabel("Best-estimate deaths")
fig.suptitle("Deaths in exact-date, high-clarity events only (a strict robustness subset)")
finish(fig, "fig2b_deaths_clean_only.png", f"Source: {UCDP_SRC}. Excludes events with imprecise dates or aggregated reporting, and is not an alternative total.")

# Fig 6: geographic heat map (hexagonal density of event locations)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, c in zip(axes, COUNTRIES):
    s_ = df[(df["country"] == c) & (df["where_prec"] <= 2)]
    hb = ax.hexbin(s_["longitude"], s_["latitude"], gridsize=40, bins="log", cmap="inferno", mincnt=1)
    ax.set_aspect("equal"); ax.set_title(f"{c} (n = {len(s_):,} located events)")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    fig.colorbar(hb, ax=ax, label="Events per cell (log scale)", shrink=0.8)
fig.suptitle(f"Where UCDP recorded events, {START}-{END}")
finish(fig, "fig6_event_density_map.png", f"Source: {UCDP_SRC}. Only events located to a point or within 25 km (where_prec 1-2). No basemap.")

# Fig 7: heat map of events by state/region and year (one figure per country)
for c in COUNTRIES:
    s_ = df[df["country"] == c].dropna(subset=["adm_1"]).copy()
    s_["adm_1"] = s_["adm_1"].str.strip()
    tab = (s_.groupby(["adm_1", "year"]).size().unstack(fill_value=0)
           .reindex(columns=range(START, END + 1), fill_value=0))
    tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).head(12).index]
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(tab.values, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(tab.columns))); ax.set_xticklabels(tab.columns)
    ax.set_yticks(range(len(tab.index))); ax.set_yticklabels(tab.index)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.values[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=7, color="white" if v > tab.values.max() * 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Events")
    ax.set_title(f"{c}: UCDP-recorded events by state/region and year (12 most affected)")
    for sp in ax.spines.values():
        sp.set_visible(False)
    finish(fig, f"fig7_heatmap_{c.lower()}.png", f"Source: {UCDP_SRC}. Events with at least 1 direct death; events with no state recorded are omitted.")

if unhcr is not None:
    # Fig 4: displaced stock by component
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    labels = {"refugees": "Refugees", "asylum_seekers": "Asylum-seekers",
              "idps": "IDPs of concern to UNHCR", "oip": "Other in need of intl. protection"}
    for ax, c in zip(axes, COUNTRIES):
        d = unhcr[unhcr["country"] == c].set_index("year").reindex(range(START, END + 1))[POP_COLS].fillna(0)
        d.rename(columns=labels).plot(kind="bar", stacked=True, ax=ax, width=0.8)
        ax.set_title(f"Originating from {c}"); ax.set_xlabel("Year (end of year)")
        ax.yaxis.set_major_formatter(thousands); ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("People (year-end stock)")
    fig.suptitle("Forcibly displaced people by country of origin, UNHCR figures")
    finish(fig, "fig4_displacement_stock.png",
           f"Source: {UNHCR_SRC}. Stocks, not new displacement. IDPs shown are only those UNHCR counts.")

    # Fig 5: deaths (top) vs displaced stock (bottom), same x-axis
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for j, c in enumerate(COUNTRIES):
        m = merged[merged["country"] == c]
        axes[0, j].bar(m["year"], m["deaths_best"], color=COLORS[c])
        axes[0, j].set_title(c); axes[0, j].yaxis.set_major_formatter(thousands)
        axes[1, j].plot(m["year"], m["displaced_total"], marker="o", color=FG)
        axes[1, j].yaxis.set_major_formatter(thousands); axes[1, j].set_xticks(range(START, END + 1, 2))
        axes[1, j].set_xlabel("Year")
    axes[0, 0].set_ylabel("UCDP best-estimate deaths (during year)")
    axes[1, 0].set_ylabel("Displaced from country (year-end stock)")
    fig.suptitle("Recorded violence (flow) and displacement (stock) side by side")
    finish(fig, "fig5_violence_vs_displacement.png",
           f"Sources: {UCDP_SRC}; {UNHCR_SRC}. Different measures; association shown is not evidence of causation.")

    # Fig 8: events vs change in displaced stock (small samples: descriptive only)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, c in zip(axes, COUNTRIES):
        m = merged[merged["country"] == c].dropna(subset=["displaced_change"])
        ax.scatter(m["events"], m["displaced_change"], color=COLORS[c])
        for _, r in m.iterrows():
            ax.annotate(str(int(r["year"])), (r["events"], r["displaced_change"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, linewidth=0.5, color=FG)
        ax.set_title(f"{c} (n = {len(m)} years)"); ax.set_xlabel("UCDP events in year")
        ax.yaxis.set_major_formatter(thousands)
    axes[0].set_ylabel("Year-on-year change in displaced stock")
    fig.suptitle("Recorded events vs change in displaced population (descriptive only)")
    finish(fig, "fig8_events_vs_displacement_change.png",
           f"Sources: {UCDP_SRC}; {UNHCR_SRC}. Few data points, different measures; no causal inference.")

# ============================================================
# 6. AUTO-GENERATED RESULTS (every number below is computed from the data)
# ============================================================
def fmt(x):
    return f"{int(x):,}"


L = ["# Results summary (auto-generated by analysis.py)", "",
     f"Sources: {UCDP_SRC}" + (f"; {UNHCR_SRC}." if unhcr is not None else "."),
     f"Countries: {', '.join(COUNTRIES)}. Years: {START}-{END}.",
     "UCDP events require at least 1 direct death; deaths are a recorded events, not all mortality.", ""]
for c in COUNTRIES:
    d = yearly[yearly["country"] == c].set_index("year")
    sub = df[df["country"] == c]
    tb = sub["best"].sum()
    civ = sub["deaths_civilians"].sum() / tb if tb else float("nan")
    one = sub.loc[sub["type_of_violence"] == 3, "best"].sum() / tb if tb else float("nan")
    cl = d["deaths_best_clean"].sum() / d["deaths_best"].sum() if d["deaths_best"].sum() else float("nan")
    py, share, lowq = concentration[c]
    L += [f"## {c}", "",
          f"- UCDP recorded events: {fmt(d['events'].sum())}; best-estimate deaths: {fmt(tb)} "
          f"(summed low {fmt(d['deaths_low'].sum())}, high {fmt(d['deaths_high'].sum())}).",
          f"- Peak year by events: {int(d['events'].idxmax())} ({fmt(d['events'].max())}). "
          f"Peak year by deaths: {int(d['deaths_best'].idxmax())} ({fmt(d['deaths_best'].max())}).",
          f"- {START}: {fmt(d.loc[START, 'deaths_best'])} deaths in {fmt(d.loc[START, 'events'])} events. "
          f"{END}: {fmt(d.loc[END, 'deaths_best'])} deaths in {fmt(d.loc[END, 'events'])} events.",
          f"- Share of best-estimate deaths coded civilian (UCDP definition): {civ:.1%}; from one-sided violence: {one:.1%}.",
          f"- Share of deaths in exact-date, high-clarity events (robustness subset): {cl:.1%}.",
          f"- In the peak-death year ({py}), the 10 largest events account for {share:.1%} of that year's best-estimate deaths.",
          f"- Of that peak year's best-estimate deaths, {lowq:.1%} come from events with an imprecise date or aggregated reporting (clarity 2)."]
    if unhcr is not None:
        u = unhcr[unhcr["country"] == c].set_index("year")
        if len(u):
            y0, y1 = int(u.index.min()), int(u.index.max())
            L += [f"- UNHCR displaced originating from {c} (refugees + asylum-seekers + IDPs of concern + OIP, year-end): "
                  f"{fmt(u.loc[y0, 'displaced_total'])} in {y0}; {fmt(u.loc[y1, 'displaced_total'])} in {y1}.",
                  f"- {y1} components: refugees {fmt(u.loc[y1, 'refugees'])}, asylum-seekers {fmt(u.loc[y1, 'asylum_seekers'])}, "
                  f"IDPs {fmt(u.loc[y1, 'idps'])}, OIP {fmt(u.loc[y1, 'oip'])}.",
                  f"- Correlation of yearly deaths with the year-on-year change in displaced stock: "
                  f"r = {corr[c][0]:.2f} (n = {corr[c][1]} years). Descriptive only: tiny sample, different measures, no causal claim."]
    L.append("")
L += ["## Data quality (UCDP, all three countries pooled)", "",
      f"- Duplicate event ids: {quality['duplicate_ids']}. Rows with low > best: {quality['low_gt_best']}; best > high: {quality['best_gt_high']} "
      "(kept; the codebook says lower-clarity events can have inconsistent estimate ranges).",
      f"- Events with clarity 2 (aggregated reporting): {quality['clarity2_share']:.1%}; region-level or coarser location: "
      f"{quality['coarse_location_share']:.1%}; date not exact: {quality['inexact_date_share']:.1%}.", "",
      "## Limits on interpretation", "",
      "- Changes are changes in UCDP-*recorded* events and deaths; reporting access can shift counts independently of violence.",
      "- UCDP counts direct deaths only and excludes violence without a recorded death. It says nothing about disease, hunger or unreported deaths.",
      "- UNHCR figures are year-end stocks (people displaced at that date), UCDP figures are flows during the year. Displacement also has non-violence causes (e.g. floods, drought).",
      "- UNHCR's IDP figures cover only the populations UNHCR counts; they are not a full national IDP total.",
      "- Neither dataset records victims' religion. Nothing here supports or rejects claims about religious targeting.",
      "- UCDP coding is not a legal classification: terms like genocide or war crimes are not assigned by these data."]
if unhcr_error:
    L += ["", f"**UNHCR step failed on this run:** {unhcr_error}"]
(REPORT / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")

# LinkedIn draft built only from computed facts - EDIT after looking at the charts
P = ["<!-- DRAFT: every number is computed from the data. Look at the figures, edit the wording, then post. -->", "",
     "Independent data project: mapping humanitarian harm in Nigeria, Sudan and Ethiopia (2015-2025).", "",
     f"I combined UCDP's Georeferenced Event Dataset (v26.1) with UNHCR displacement statistics to see how recorded organized violence and forced displacement have moved over time.", ""]
for c in COUNTRIES:
    d = yearly[yearly["country"] == c].set_index("year")
    line = (f"- {c}: UCDP recorded {fmt(d.loc[END, 'events'])} events in {END} (vs {fmt(d.loc[START, 'events'])} in {START}); "
            f"{fmt(d.loc[END, 'deaths_best_clean'])} deaths in exact-date, clearly reported events (vs {fmt(d.loc[START, 'deaths_best_clean'])}).")
    if unhcr is not None:
        u = unhcr[unhcr["country"] == c].set_index("year")
        if len(u):
            y1 = int(u.index.max())
            line += f" UNHCR reports {fmt(u.loc[y1, 'displaced_total'])} people displaced from {c} at end of {y1}."
    P.append(line)
P += ["", "Caveats I'm keeping front and centre: some years' death totals include aggregated, imprecisely dated estimates and are far more uncertain, so I headline event counts and a stricter subset and show ranges in the repo; UCDP counts only recorded events with at least one direct death (not an estimate of all mortality); "
      "UNHCR figures are year-end stocks, not new displacement; the two aren't directly comparable and I make no causal claims. "
      "The data contains nothing on victims' religion, so I make no claims about religious targeting.", "",
      "Next: sub-national (state/region) analysis and a closer look at data quality.", "",
      "Code and methods: [GitHub link]  #DataScience #Humanitarian #OpenData #Python"]
(REPORT / "linkedin_post_draft.md").write_text("\n".join(P), encoding="utf-8")

R = ["# Mapping Humanitarian Harm: Recorded Organized Violence and Forced Displacement in Nigeria, Sudan and Ethiopia, 2015-2025", "",
     "*Independent research, version 1.0. DRAFT: sections marked [YOUR TURN] need your own interpretation.*", "",
     "## 1. Objective", "",
     "To describe how UCDP-recorded organized-violence events and estimated fatalities have changed, how they sit alongside UNHCR displacement statistics, "
     "and what this implies for how humanitarian actors should use such data.", "",
     "## 2. Data and methods", "",
     "- **UCDP GED v26.1** (Sundberg & Melander 2013; Hogbladh 2026): events with at least one direct death, with low/best/high fatality estimates.",
     "- **UNHCR Refugee Data Finder / Statistics API**: year-end counts of refugees, asylum-seekers, IDPs of concern to UNHCR and other people in need of international protection, by country of origin.",
     f"- Period {START}-{END}. Methods are descriptive: yearly sums, a robustness subset (exact date and high clarity), year-on-year changes and one descriptive correlation per country.", "",
     "## 3. Findings (numbers computed from the data)", ""]
R += [ln.replace("## ", "### ", 1) if ln.startswith("## ") else ln for ln in L[5:]]
R += ["", "[YOUR TURN] In 3-4 sentences: what are the two or three clearest patterns in the figures, and which patterns are not robust to the stricter subset?", "",
      "## 4. Figures", "",
      "See `figures/`: events (fig1), deaths with uncertainty (fig2, fig2b), type of violence (fig3), displacement (fig4, fig5), location density (fig6), state-by-year heat maps (fig7), events vs displacement change (fig8). "
      "[YOUR TURN] Under each figure: what is measured, what pattern, what it can and cannot support.", "",
      "## 5. Implications for data use (edit these to match what you found)", "",
      "- Event counts and fatality *ranges* should be reported alongside single death totals, because some years are dominated by a few aggregated, imprecisely dated estimates.",
      "- Violence data (a flow during the year) and displacement data (a year-end stock) answer different questions and should be monitored together, not substituted for each other.",
      "- Both datasets are published with a lag and depend on reporting access, so they complement, rather than replace, real-time needs assessments in the field.", "",
      "## 6. References", "",
      "- Sundberg, R. & Melander, E. (2013). Introducing the UCDP Georeferenced Event Dataset. *Journal of Peace Research*, 50(4), 523-532.",
      "- Hogbladh, S. (2026). UCDP GED Codebook version 26.1. Department of Peace and Conflict Research, Uppsala University.",
      "- UNHCR Refugee Data Finder / Refugee Statistics API: https://api.unhcr.org/docs/refugee-statistics.html"]
(REPORT / "report_draft.md").write_text("\n".join(R), encoding="utf-8")

print("\nDone. Open report/RESULTS.md, report/report_draft.md, report/linkedin_post_draft.md and the figures/ folder.")