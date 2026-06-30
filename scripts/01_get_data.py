# 01_get_data.py
# Pull macro covariates from World Bank (WDI + WGI), IMF WEO, and FRED.
# Merge with offline-built sovereign ratings into one country-year panel.
# Saves CSVs to data/. Run this first.

import os
from io import StringIO
import requests
import pandas as pd
import wbgapi as wb

import config


# If the master panel is already cached, skip the API calls entirely.
# Delete data/master_panel.csv to force a fresh pull.
if os.path.exists("data/master_panel.csv"):
    print("data/master_panel.csv already exists -- skipping API pulls.")
    print("Delete it if you want to re-download from FRED/World Bank.")
    raise SystemExit(0)


# Tiny helper -- one FRED series via the public CSV endpoint. Used inside the
# FRED loops below, so it stays as a helper rather than copy-pasting 9 times.
def fred_series(series_id, name):
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    params = {
        "id":   series_id,
        "cosd": f"{config.START_YEAR}-01-01",
        "coed": f"{config.END_YEAR}-12-31",
    }
    r = requests.get(url, params=params, timeout=30)
    df = pd.read_csv(StringIO(r.text))
    df.columns = ["date", name]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[name] = pd.to_numeric(df[name], errors="coerce")
    return df.dropna(subset=["date"]).set_index("date")


# 1. World Bank WDI -- standard sovereign-spread covariates from
# Gonzalez-Rozada & Levy-Yeyati (2008) and IMF WP/13/164.
print("Pulling WDI...")
wdi = wb.data.DataFrame(
    list(config.WDI_INDICATORS.keys()),
    economy=config.ALL_COUNTRIES,
    time=range(config.START_YEAR, config.END_YEAR + 1),
    labels=False,
    numericTimeKeys=True,
    columns="time",
)
# wbgapi gives us a multi-index (country, indicator) with years as columns.
# Reshape to long, then pivot back to one column per indicator.
wdi = wdi.stack().reset_index()
wdi.columns = ["country_iso3", "indicator", "year", "value"]
wdi["indicator"] = wdi["indicator"].map(config.WDI_INDICATORS)
wdi = wdi.pivot_table(
    index=["country_iso3", "year"], columns="indicator", values="value"
).reset_index()
wdi.columns.name = None
print(f"  {len(wdi)} country-year obs")


# 2. Worldwide Governance Indicators (free ICRG substitute).
# WGI lives in WB database 3, not the default WDI database (2), so we have
# to point wbgapi at it explicitly. Starts 1996.
print("Pulling WGI...")
wgi = wb.data.DataFrame(
    list(config.WGI_INDICATORS.keys()),
    economy=config.ALL_COUNTRIES,
    time=range(1996, config.END_YEAR + 1),
    labels=False,
    numericTimeKeys=True,
    columns="time",
    db=3,
)
wgi = wgi.stack().reset_index()
wgi.columns = ["country_iso3", "indicator", "year", "value"]
wgi["indicator"] = wgi["indicator"].map(config.WGI_INDICATORS)
wgi = wgi.pivot_table(
    index=["country_iso3", "year"], columns="indicator", values="value"
).reset_index()
wgi.columns.name = None
print(f"  {len(wgi)} country-year obs")


# 3. IMF WEO -- general-government gross debt (GGXWDG_NGDP) and net
# lending/borrowing (GGXCNL_NGDP). The IMF Datamapper REST endpoint is
# unauthenticated and returns nested {indicator: {iso3: {year: value}}}.
# Better Advanced-economy coverage than WDI's central-government debt series.
# Datamapper URLs have a length limit, so request 15 countries at a time.
imf_pieces = []
for series_id, name in config.IMF_WEO_INDICATORS.items():
    print(f"Pulling IMF WEO ({name})...")
    rows = []
    for i in range(0, len(config.ALL_COUNTRIES), 15):
        batch = config.ALL_COUNTRIES[i:i + 15]
        url = f"https://www.imf.org/external/datamapper/api/v1/{series_id}/" + "/".join(batch)
        r = requests.get(url, timeout=60)
        payload = r.json()["values"].get(series_id, {})
        for iso3, yearly in payload.items():
            for year, value in yearly.items():
                rows.append({"country_iso3": iso3, "year": int(year), name: value})
    piece = pd.DataFrame(rows)
    # IMF returns *all* countries even when you batch by ISO3, so trim.
    piece = piece[
        piece["country_iso3"].isin(config.ALL_COUNTRIES)
        & (piece["year"] >= config.START_YEAR)
        & (piece["year"] <= config.END_YEAR)
    ].drop_duplicates(["country_iso3", "year"])
    print(f"  {len(piece)} country-year obs")
    imf_pieces.append(piece)

imf_panel = imf_pieces[0]
for piece in imf_pieces[1:]:
    imf_panel = imf_panel.merge(piece, on=["country_iso3", "year"], how="outer")


# 4. FRED global push factors. Daily series -> resample to annual means.
print("Pulling FRED (global factors)...")
pieces = []
for series_id, name in config.FRED_GLOBAL.items():
    try:
        pieces.append(fred_series(series_id, name))
    except Exception as e:
        print(f"  skip {series_id}: {e}")
daily = pd.concat(pieces, axis=1)
fred_global = daily.resample("YE").mean()
fred_global.index = fred_global.index.year
fred_global.index.name = "year"
fred_global = fred_global.reset_index()
print(f"  {len(fred_global)} years, {fred_global.shape[1] - 1} series")


# 5. FRED EM spread series (BAML EM corporate + HY OAS).
print("Pulling FRED (EM spreads)...")
pieces = []
for series_id, name in config.FRED_EM_SPREADS.items():
    try:
        pieces.append(fred_series(series_id, name))
    except Exception as e:
        print(f"  skip {series_id}: {e}")
daily = pd.concat(pieces, axis=1)
fred_em = daily.resample("YE").mean()
fred_em.index = fred_em.index.year
fred_em.index.name = "year"
fred_em = fred_em.reset_index()
print(f"  {len(fred_em)} years, {fred_em.shape[1] - 1} series")


# 6. Sovereign credit ratings -- already processed offline by
# scripts/process_ratings.py (Cantor-Packer 1996 numeric scale).
if os.path.exists(config.RATING_FILE):
    ratings = pd.read_csv(config.RATING_FILE)
    print(f"Loaded sovereign ratings: {len(ratings)} rows, "
          f"{ratings['sovereign_rating'].notna().sum()} non-null")
else:
    print(f"WARN: {config.RATING_FILE} not found -- ratings will be NaN")
    ratings = pd.DataFrame(columns=["country_iso3", "year", "sovereign_rating"])


# 7. Save raw pulls so I don't have to re-hit the APIs every time.
wdi.to_csv("data/wdi_panel.csv", index=False)
wgi.to_csv("data/wgi_panel.csv", index=False)
imf_panel.to_csv("data/imf_panel.csv", index=False)
fred_global.to_csv("data/fred_global.csv", index=False)
fred_em.to_csv("data/fred_em_spreads.csv", index=False)


# 8. Merge everything onto the WDI backbone. WGI / IMF / ratings are
# country-year; FRED is year-only (broadcast across countries).
panel = wdi.merge(wgi, on=["country_iso3", "year"], how="left")
panel = panel.merge(imf_panel, on=["country_iso3", "year"], how="left")
panel = panel.merge(ratings, on=["country_iso3", "year"], how="left")
panel = panel.merge(fred_global, on="year", how="left")
panel = panel.merge(fred_em, on="year", how="left")


# 9. Short-term external debt / reserves: WDI only reports this for EMDE.
# For Advanced economies, ST external rollover risk is structurally
# negligible (reserve-currency status, deep domestic markets), so impute 0.
# This is what Comelli (2013) does as well. The newer eurozone joiners
# (EST/LVA/LTU/SVN -- WEO Advanced) share ECB liquidity so they get 0 too.
advanced_mask = panel["country_iso3"].isin(config.ADVANCED)
panel.loc[advanced_mask, "st_ext_debt_reserves"] = panel.loc[
    advanced_mask, "st_ext_debt_reserves"
].fillna(0)

# EMDE cases with no ST external debt data because they're hard-pegged or
# currency-union members: GCC (BHR/OMN dollar-pegged), CFA-franc (SEN/CIV).
# These don't carry meaningful own-currency FX rollover risk in the
# WDI-defined sense, so impute 0 to keep the interaction term consistent.
pegged_zero_mask = panel["country_iso3"].isin(["BHR", "OMN", "SEN", "CIV"])
panel.loc[pegged_zero_mask, "st_ext_debt_reserves"] = panel.loc[
    pegged_zero_mask, "st_ext_debt_reserves"
].fillna(0)


# 10. Sort + save.
panel = panel.sort_values(["country_iso3", "year"]).reset_index(drop=True)
panel.to_csv("data/master_panel.csv", index=False)
print(f"\nMaster panel: {panel.shape[0]} rows x {panel.shape[1]} cols")
print(f"Saved to data/master_panel.csv")
