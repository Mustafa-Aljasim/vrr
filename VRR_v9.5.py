import re
import zipfile
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(layout="wide")
st.title("Well Allocation App - v9.5")


def clean_col_name(col: str) -> str:
    col = str(col).strip().lower()
    col = col.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    col = re.sub(r"[^a-z0-9]+", "_", col)
    col = re.sub(r"_+", "_", col).strip("_")
    return col


def sanitize_export_df(df: pd.DataFrame, date_to_string: bool = True) -> pd.DataFrame:
    out = df.copy()
    out = out.replace([np.inf, -np.inf], np.nan)
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            if date_to_string:
                out[c] = out[c].dt.strftime("%Y-%m-%d")
    return out


def build_excel_bytes(dataframes: dict[str, pd.DataFrame], date_to_string: bool = True) -> BytesIO:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for sheet, df in dataframes.items():
            sanitize_export_df(df, date_to_string=date_to_string).to_excel(
                writer, sheet_name=str(sheet)[:31], index=False
            )
    buf.seek(0)
    return buf


def build_csv_zip_bytes(dataframes: dict[str, pd.DataFrame], date_to_string: bool = True) -> BytesIO:
    zbuf = BytesIO()
    with zipfile.ZipFile(zbuf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, df in dataframes.items():
            csv_bytes = (
                sanitize_export_df(df, date_to_string=date_to_string)
                .to_csv(index=False, encoding="utf-8-sig")
                .encode("utf-8-sig")
            )
            zf.writestr(f"{clean_col_name(name)}.csv", csv_bytes)
    zbuf.seek(0)
    return zbuf


def standardize_columns(df: pd.DataFrame, mapping: dict[str, str], dataset_name: str) -> pd.DataFrame:
    out = df.copy()
    out.columns = [clean_col_name(c) for c in out.columns]
    rename_map = {}
    for src, dst in mapping.items():
        if src in out.columns:
            rename_map[src] = dst
    out = out.rename(columns=rename_map)
    return out


def require_columns(df: pd.DataFrame, required: list[str], name: str):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def normalize_well_type(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().str.lower()
    out = pd.Series(pd.NA, index=series.index, dtype="string")
    out.loc[s.isin(["producer", "prod", "p"])] = "Producer"
    out.loc[s.isin(["injector", "inj", "i"])] = "Injector"
    return out


def build_full_daily_grid_by_well(rates: pd.DataFrame) -> pd.DataFrame:
    df = rates.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].isna().any():
        raise ValueError("Rates file has invalid Date values.")

    check = df.groupby("Well_Name")["Well_Type"].nunique().reset_index(name="n_type")
    if (check["n_type"] > 1).any():
        bad = check[check["n_type"] > 1].head(20)
        raise ValueError(
            "Some wells have multiple Well_Type values in rates file. "
            "Each well must be either Producer or Injector.\n"
            + bad.to_string(index=False)
        )

    well_type_map = df[["Well_Name", "Well_Type"]].drop_duplicates()

    dmin = df["Date"].min()
    dmax = df["Date"].max()
    all_dates = pd.date_range(dmin, dmax, freq="D")
    all_wells = df["Well_Name"].dropna().unique()

    full = (
        pd.DataFrame({"Well_Name": all_wells})
        .assign(_k=1)
        .merge(pd.DataFrame({"Date": all_dates, "_k": 1}), on="_k", how="inner")
        .drop(columns=["_k"])
    )

    out = full.merge(df, on=["Well_Name", "Date"], how="left")
    out = out.merge(well_type_map, on="Well_Name", how="left", suffixes=("", "_from_map"))
    out["Well_Type"] = out["Well_Type"].fillna(out["Well_Type_from_map"])
    out = out.drop(columns=["Well_Type_from_map"])

    numeric_cols = [
        "Total_Oil",
        "Total_Water",
        "Total_Production",
        "Total_Injection",
        "WC",
    ]
    for c in numeric_cols:
        if c not in out.columns:
            out[c] = 0.0
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)

    prod_mask = out["Well_Type"] == "Producer"
    inj_mask = out["Well_Type"] == "Injector"

    out.loc[prod_mask, "Total_Injection"] = 0.0
    out.loc[inj_mask, ["Total_Oil", "Total_Water", "Total_Production", "WC"]] = 0.0

    out.loc[prod_mask, "Total_Production"] = np.where(
        out.loc[prod_mask, "Total_Production"] > 0,
        out.loc[prod_mask, "Total_Production"],
        out.loc[prod_mask, "Total_Oil"] + out.loc[prod_mask, "Total_Water"],
    )
    out.loc[prod_mask, "WC"] = np.where(
        out.loc[prod_mask, "Total_Production"] > 0,
        out.loc[prod_mask, "Total_Water"] / out.loc[prod_mask, "Total_Production"],
        0.0,
    )

    out = out.sort_values(["Well_Name", "Date"]).reset_index(drop=True)
    return out


def build_producer_pattern_weights(pattern: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    paf = pattern.copy()
    prod_rates = rates[rates["Well_Type"] == "Producer"][["Well_Name", "Date"]].drop_duplicates()

    base = paf[["Producer", "Pattern", "Effective_Date", "Allocation_Factor"]].dropna(subset=["Producer", "Pattern", "Effective_Date"])
    check = (
        base.groupby(["Producer", "Pattern", "Effective_Date"])["Allocation_Factor"]
        .nunique()
        .reset_index(name="n")
    )
    if (check["n"] > 1).any():
        bad = check[check["n"] > 1].head(20)
        raise ValueError(
            "Pattern file has inconsistent Allocation_Factor for same (Producer, Pattern, Effective_Date).\n"
            + bad.to_string(index=False)
        )

    base = base.drop_duplicates(["Producer", "Pattern", "Effective_Date"])
    prod_dates = prod_rates.rename(columns={"Well_Name": "Producer"})

    missing_prod = sorted(set(prod_dates["Producer"].dropna().unique()) - set(base["Producer"].dropna().unique()))
    if missing_prod:
        msg = ", ".join(missing_prod[:20])
        raise ValueError(
            "Some producers are missing from the Pattern file entirely. "
            "Add Producer rows in the pattern file.\n"
            + msg
        )

    m = prod_dates.merge(base, on="Producer", how="left")

    # Effective-date logic:
    # - Prefer latest Effective_Date <= Date
    # - If none exists for that Date, fallback to earliest mapping for that Producer/Pattern
    m["eff_eligible"] = m["Effective_Date"].where(m["Effective_Date"] <= m["Date"])
    m["chosen_eff"] = m.groupby(["Producer", "Date", "Pattern"])["eff_eligible"].transform("max")
    first_eff = m.groupby(["Producer", "Pattern"])["Effective_Date"].transform("min")
    m["chosen_eff"] = m["chosen_eff"].fillna(first_eff)
    m = m[m["Effective_Date"] == m["chosen_eff"]].copy()
    m = m.sort_values("Effective_Date").groupby(["Producer", "Date", "Pattern"], as_index=False).tail(1)

    if m.empty:
        raise ValueError("No valid Producer->Pattern rows could be resolved.")

    sums = m.groupby(["Producer", "Date"], as_index=False)["Allocation_Factor"].sum().rename(
        columns={"Allocation_Factor": "sum_af"}
    )
    m = m.merge(sums, on=["Producer", "Date"], how="left")
    bad = m["sum_af"].isna() | (m["sum_af"] <= 0)
    if bad.any():
        ex = m.loc[bad, ["Producer", "Date"]].drop_duplicates().head(20)
        raise ValueError(
            "Some producer dates have zero or missing allocation factor sum.\n"
            + ex.to_string(index=False)
        )
    m["Well_Allocation_Factor"] = m["Allocation_Factor"] / m["sum_af"]
    return m[["Producer", "Date", "Pattern", "Well_Allocation_Factor"]]


def build_injector_pattern_map(pattern: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    paf = pattern.copy()
    inj_rates = rates[rates["Well_Type"] == "Injector"][["Well_Name", "Date"]].drop_duplicates()
    base = paf[["Injector", "Pattern", "Effective_Date"]].dropna(subset=["Injector", "Pattern", "Effective_Date"]).drop_duplicates()

    inj_dates = inj_rates.rename(columns={"Well_Name": "Injector"})
    missing_inj = sorted(set(inj_dates["Injector"].dropna().unique()) - set(base["Injector"].dropna().unique()))
    if missing_inj:
        msg = ", ".join(missing_inj[:20])
        raise ValueError(
            "Some injectors are missing from the Pattern file entirely. "
            "Add Injector rows in the pattern file.\n"
            + msg
        )

    m = inj_dates.merge(base, on="Injector", how="left")

    # Effective-date logic:
    # - Prefer latest Effective_Date <= Date
    # - If none exists for that Date, fallback to earliest mapping for that Injector
    m["eff_eligible"] = m["Effective_Date"].where(m["Effective_Date"] <= m["Date"])
    m["chosen_eff"] = m.groupby(["Injector", "Date"])["eff_eligible"].transform("max")
    first_eff = m.groupby(["Injector"])["Effective_Date"].transform("min")
    m["chosen_eff"] = m["chosen_eff"].fillna(first_eff)
    latest = m[m["Effective_Date"] == m["chosen_eff"]].copy()

    amb = latest.groupby(["Injector", "Date"])["Pattern"].nunique().reset_index(name="npat")
    if (amb["npat"] > 1).any():
        bad = amb[amb["npat"] > 1].head(20)
        raise ValueError(
            "Some injector dates map to more than one Pattern at the same latest effective date.\n"
            + bad.to_string(index=False)
        )

    out = latest.sort_values("Effective_Date").groupby(["Injector", "Date"], as_index=False).tail(1)
    return out[["Injector", "Date", "Pattern"]]


def resolve_effective_layers(layers: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    layer = layers.copy()
    layer["Effective_Date"] = pd.to_datetime(layer["Effective_Date"], errors="coerce")
    if layer["Effective_Date"].isna().any():
        raise ValueError("Layers file has invalid Effective_Date values.")

    base_dates = rates[["Well_Name", "Date", "Well_Type"]].drop_duplicates()
    merged = base_dates.merge(layer, on="Well_Name", how="left")
    merged = merged[merged["Effective_Date"] <= merged["Date"]].copy()
    if merged.empty:
        raise ValueError("No active layers after Effective_Date filtering.")

    merged = merged.sort_values("Effective_Date").groupby(["Well_Name", "Layer", "Date"], as_index=False).tail(1)
    merged["Layer_Status"] = merged["Layer_Status"].astype(str).str.upper().str.strip()
    merged = merged[merged["Layer_Status"] == "ON"].copy()
    if merged.empty:
        raise ValueError("No ON layers found after Effective_Date resolution.")
    return merged


def ensure_layer_raw_factor(layers_eff: pd.DataFrame) -> pd.DataFrame:
    df = layers_eff.copy()
    if "KH" in df.columns:
        df["KH"] = pd.to_numeric(df["KH"], errors="coerce")
    else:
        if "K" not in df.columns or "H" not in df.columns:
            df["KH"] = np.nan
        else:
            df["KH"] = pd.to_numeric(df["K"], errors="coerce") * pd.to_numeric(df["H"], errors="coerce")

    if "Allocation_Method" not in df.columns:
        df["Allocation_Method"] = ""
    if "PLT_Factor" not in df.columns:
        df["PLT_Factor"] = np.nan
    if "ILT_Factor" not in df.columns:
        df["ILT_Factor"] = np.nan

    method = df["Allocation_Method"].astype(str).str.upper().str.strip()
    producer_mask = df["Well_Type"] == "Producer"
    injector_mask = df["Well_Type"] == "Injector"

    df["Raw_Factor"] = np.nan

    df.loc[producer_mask, "Raw_Factor"] = np.where(
        method[producer_mask].eq("PLT"),
        pd.to_numeric(df.loc[producer_mask, "PLT_Factor"], errors="coerce"),
        pd.to_numeric(df.loc[producer_mask, "KH"], errors="coerce"),
    )
    df.loc[injector_mask, "Raw_Factor"] = np.where(
        pd.to_numeric(df.loc[injector_mask, "ILT_Factor"], errors="coerce").notna(),
        pd.to_numeric(df.loc[injector_mask, "ILT_Factor"], errors="coerce"),
        pd.to_numeric(df.loc[injector_mask, "KH"], errors="coerce"),
    )

    raw_sum = df.groupby(["Well_Name", "Date"])["Raw_Factor"].transform("sum")
    df["Layer_Allocation_Factor"] = np.where(raw_sum > 0, df["Raw_Factor"] / raw_sum, np.nan)
    if df["Layer_Allocation_Factor"].isna().any():
        bad = df[df["Layer_Allocation_Factor"].isna()][["Well_Name", "Date"]].drop_duplicates().head(20)
        raise ValueError(
            "Some well dates have invalid layer factors (sum <= 0 or missing factors).\n"
            + bad.to_string(index=False)
        )
    return df


st.sidebar.header("Inputs")
date_to_string_excel = st.sidebar.checkbox("Convert date to text in Excel export", value=True)
date_to_string_csv = st.sidebar.checkbox("Convert date to text in CSV export", value=True)
st.sidebar.markdown("---")

rates_file = st.sidebar.file_uploader(
    "1) Rates file (production + injection with Well Type)", type=["xlsx", "csv"]
)
pattern_file = st.sidebar.file_uploader(
    "2) Pattern map file", type=["xlsx", "csv"]
)
layers_file = st.sidebar.file_uploader(
    "3) Layer factors file", type=["xlsx", "csv"]
)

if not all([rates_file, pattern_file, layers_file]):
    st.info("Upload all 3 files to run allocation.")
    st.stop()


def read_uploaded(uploaded):
    if uploaded.name.lower().endswith(".csv"):
        return pd.read_csv(uploaded)
    return pd.read_excel(uploaded)


try:
    raw_rates = read_uploaded(rates_file)
    raw_pattern = read_uploaded(pattern_file)
    raw_layers = read_uploaded(layers_file)
except Exception as exc:
    st.error(f"Failed to read input file(s): {exc}")
    st.stop()


rates_map = {
    "date": "Date",
    "well_name": "Well_Name",
    "wellname": "Well_Name",
    "well_type": "Well_Type",
    "welltype": "Well_Type",
    "total_oil": "Total_Oil",
    "total_water": "Total_Water",
    "total_production": "Total_Production",
    "total_injection": "Total_Injection",
    "wc": "WC",
}
pattern_map = {
    "effective_date": "Effective_Date",
    "pattern": "Pattern",
    "injector": "Injector",
    "producer": "Producer",
    "allocation_factor": "Allocation_Factor",
}
layers_map = {
    "well_name": "Well_Name",
    "wellname": "Well_Name",
    "producer": "Well_Name",
    "injector": "Well_Name",
    "layer": "Layer",
    "effective_date": "Effective_Date",
    "allocation_method": "Allocation_Method",
    "plt_factor": "PLT_Factor",
    "ilt_factor": "ILT_Factor",
    "k": "K",
    "h": "H",
    "kh": "KH",
    "layer_status": "Layer_Status",
}

rates = standardize_columns(raw_rates, rates_map, "Rates")
pattern = standardize_columns(raw_pattern, pattern_map, "Pattern")
layers = standardize_columns(raw_layers, layers_map, "Layers")

try:
    require_columns(
        rates,
        ["Date", "Well_Name", "Well_Type", "Total_Oil", "Total_Water", "Total_Injection"],
        "Rates file",
    )
    require_columns(
        pattern,
        ["Effective_Date", "Pattern", "Injector", "Producer", "Allocation_Factor"],
        "Pattern file",
    )
    require_columns(
        layers,
        ["Well_Name", "Layer", "Effective_Date", "Layer_Status"],
        "Layer file",
    )
except Exception as exc:
    st.error(str(exc))
    st.stop()

rates["Date"] = pd.to_datetime(rates["Date"], errors="coerce")
rates["Well_Type"] = normalize_well_type(rates["Well_Type"])
if pd.isna(rates["Well_Type"]).any():
    bad = rates[rates["Well_Type"].isna()][["Well_Name"]].drop_duplicates().head(20)
    st.error(
        "Some rows in rates file have invalid Well_Type values. Allowed: Producer or Injector.\n"
        + bad.to_string(index=False)
    )
    st.stop()

for col in ["Total_Oil", "Total_Water", "Total_Production", "Total_Injection", "WC"]:
    if col not in rates.columns:
        rates[col] = 0.0
    rates[col] = pd.to_numeric(rates[col], errors="coerce").fillna(0.0)

pattern["Effective_Date"] = pd.to_datetime(pattern["Effective_Date"], errors="coerce")
pattern["Allocation_Factor"] = pd.to_numeric(pattern["Allocation_Factor"], errors="coerce")
layers["Effective_Date"] = pd.to_datetime(layers["Effective_Date"], errors="coerce")

if pattern["Effective_Date"].isna().any():
    st.error("Pattern file has invalid Effective_Date values.")
    st.stop()
if layers["Effective_Date"].isna().any():
    st.error("Layer file has invalid Effective_Date values.")
    st.stop()

try:
    rates_full = build_full_daily_grid_by_well(rates)
    producer_pattern = build_producer_pattern_weights(pattern, rates_full)
    injector_pattern = build_injector_pattern_map(pattern, rates_full)
    layers_eff = resolve_effective_layers(layers, rates_full)
    layers_eff = ensure_layer_raw_factor(layers_eff)
except Exception as exc:
    st.error(str(exc))
    st.stop()


well_cum = rates_full.copy()
well_cum = well_cum.sort_values(["Well_Name", "Date"])
well_cum["Cum_Oil"] = well_cum.groupby("Well_Name")["Total_Oil"].cumsum()
well_cum["Cum_Water"] = well_cum.groupby("Well_Name")["Total_Water"].cumsum()
well_cum["Cum_Production"] = well_cum.groupby("Well_Name")["Total_Production"].cumsum()
well_cum["Cum_Injection"] = well_cum.groupby("Well_Name")["Total_Injection"].cumsum()


prod_base = rates_full[rates_full["Well_Type"] == "Producer"].copy()
prod_table = prod_base.merge(
    producer_pattern.rename(columns={"Producer": "Well_Name"}), on=["Well_Name", "Date"], how="left"
)
if prod_table["Well_Allocation_Factor"].isna().any():
    bad = prod_table[prod_table["Well_Allocation_Factor"].isna()][["Well_Name", "Date"]].drop_duplicates().head(20)
    st.error(
        "Missing Producer pattern allocation for some dates.\n"
        + bad.to_string(index=False)
    )
    st.stop()

prod_table["Allocated_Total_Production"] = prod_table["Total_Production"] * prod_table["Well_Allocation_Factor"]
prod_table["Allocated_Total_Oil"] = prod_table["Total_Oil"] * prod_table["Well_Allocation_Factor"]
prod_table["Allocated_Total_Water"] = prod_table["Total_Water"] * prod_table["Well_Allocation_Factor"]

well_alloc_diff = (
    prod_table["Allocated_Total_Oil"] + prod_table["Allocated_Total_Water"] - prod_table["Allocated_Total_Production"]
).abs()
bad_well_alloc = prod_table.loc[
    well_alloc_diff > 1e-6,
    [
        "Well_Name",
        "Date",
        "Pattern",
        "Allocated_Total_Oil",
        "Allocated_Total_Water",
        "Allocated_Total_Production",
    ],
].copy()
if not bad_well_alloc.empty:
    bad_well_alloc["Abs_Diff"] = (
        bad_well_alloc["Allocated_Total_Oil"]
        + bad_well_alloc["Allocated_Total_Water"]
        - bad_well_alloc["Allocated_Total_Production"]
    ).abs()
    st.error(
        "QC failed: Allocated oil + allocated water does not equal allocated total production for some producer rows.\n"
        + bad_well_alloc.head(20).to_string(index=False)
    )
    st.stop()

inj_base = rates_full[rates_full["Well_Type"] == "Injector"].copy()
inj_table = inj_base.merge(
    injector_pattern.rename(columns={"Injector": "Well_Name"}), on=["Well_Name", "Date"], how="left"
)
if inj_table["Pattern"].isna().any():
    bad = inj_table[inj_table["Pattern"].isna()][["Well_Name", "Date"]].drop_duplicates().head(20)
    st.error(
        "Missing Injector pattern mapping for some dates.\n"
        + bad.to_string(index=False)
    )
    st.stop()

inj_table["Well_Allocation_Factor"] = 1.0
inj_table["Allocated_Total_Production"] = 0.0
inj_table["Allocated_Total_Oil"] = 0.0
inj_table["Allocated_Total_Water"] = 0.0

table1 = pd.concat([prod_table, inj_table], ignore_index=True)
table1 = table1.merge(
    well_cum[["Well_Name", "Date", "Cum_Oil", "Cum_Water", "Cum_Production", "Cum_Injection"]],
    on=["Well_Name", "Date"],
    how="left",
)
table1 = table1.rename(
    columns={
        "Well_Name": "Well-name",
        "Well_Type": "Well-type",
        "Total_Oil": "Total OIL",
        "Total_Water": "Total Water",
        "Total_Production": "Total Production",
        "Total_Injection": "Total Injection",
        "Cum_Oil": "Cummulative OIL",
        "Cum_Water": "Cummulative Water",
        "Cum_Production": "Cummulative Total Production",
        "Cum_Injection": "Cummulative Total Injection",
        "Allocated_Total_Production": "Allocated Total Production",
        "Allocated_Total_Oil": "Allocated Total OIL",
        "Allocated_Total_Water": "Allocated Total Water",
        "Well_Allocation_Factor": "Well Allocation Factor",
    }
)

table1 = table1[
    [
        "Date",
        "Well-name",
        "Well-type",
        "Total OIL",
        "Total Water",
        "Total Production",
        "WC",
        "Total Injection",
        "Pattern",
        "Cummulative OIL",
        "Cummulative Water",
        "Cummulative Total Production",
        "Cummulative Total Injection",
        "Allocated Total Production",
        "Allocated Total OIL",
        "Allocated Total Water",
        "Well Allocation Factor",
    ]
].sort_values(["Well-type", "Well-name", "Pattern", "Date"])


layers_short = layers_eff[["Well_Name", "Date", "Well_Type", "Layer", "Layer_Allocation_Factor"]].drop_duplicates()

prod_layer = prod_table.merge(layers_short[layers_short["Well_Type"] == "Producer"], on=["Well_Name", "Date"], how="left")
prod_layer = prod_layer[prod_layer["Layer"].notna()].copy()
prod_layer["total production per layer"] = prod_layer["Allocated_Total_Production"] * prod_layer["Layer_Allocation_Factor"]
prod_layer["oil production per layer"] = prod_layer["Allocated_Total_Oil"] * prod_layer["Layer_Allocation_Factor"]
prod_layer["water production per layer"] = prod_layer["Allocated_Total_Water"] * prod_layer["Layer_Allocation_Factor"]

layer_alloc_diff = (
    prod_layer["oil production per layer"]
    + prod_layer["water production per layer"]
    - prod_layer["total production per layer"]
).abs()
bad_layer_alloc = prod_layer.loc[
    layer_alloc_diff > 1e-6,
    [
        "Well_Name",
        "Date",
        "Layer",
        "Pattern",
        "oil production per layer",
        "water production per layer",
        "total production per layer",
    ],
].copy()
if not bad_layer_alloc.empty:
    bad_layer_alloc["Abs_Diff"] = (
        bad_layer_alloc["oil production per layer"]
        + bad_layer_alloc["water production per layer"]
        - bad_layer_alloc["total production per layer"]
    ).abs()
    st.error(
        "QC failed: layer oil + layer water does not equal layer total production for some producer rows.\n"
        + bad_layer_alloc.head(20).to_string(index=False)
    )
    st.stop()

prod_layer["total injection per layer"] = 0.0

inj_layer = inj_table.merge(layers_short[layers_short["Well_Type"] == "Injector"], on=["Well_Name", "Date"], how="left")
inj_layer = inj_layer[inj_layer["Layer"].notna()].copy()
inj_layer["total production per layer"] = 0.0
inj_layer["oil production per layer"] = 0.0
inj_layer["water production per layer"] = 0.0
inj_layer["total injection per layer"] = inj_layer["Total_Injection"] * inj_layer["Layer_Allocation_Factor"]

table2 = pd.concat([prod_layer, inj_layer], ignore_index=True)
table2 = table2.rename(
    columns={
        "Well_Name": "Well-name",
        "Layer": "layer",
        "Layer_Allocation_Factor": "Layer Allocation Factor",
    }
)
table2 = table2[
    [
        "Date",
        "Well-name",
        "layer",
        "total production per layer",
        "oil production per layer",
        "water production per layer",
        "total injection per layer",
        "Layer Allocation Factor",
        "Pattern",
    ]
].sort_values(["Well-name", "layer", "Pattern", "Date"])


tab1, tab2, tab3, tab4 = st.tabs(["Input QC", "Output", "Plot", "Export"])

with tab1:
    st.subheader("Rates after date completion")
    st.dataframe(rates_full)
    st.subheader("Producer pattern factors (effective-dated, normalized)")
    st.dataframe(producer_pattern.sort_values(["Producer", "Date", "Pattern"]))
    st.subheader("Injector to pattern map (effective-dated)")
    st.dataframe(injector_pattern.sort_values(["Injector", "Date"]))
    st.subheader("Active layers by date")
    st.dataframe(
        layers_eff[
            ["Well_Name", "Well_Type", "Layer", "Date", "Effective_Date", "Layer_Status", "Layer_Allocation_Factor"]
        ].sort_values(["Well_Name", "Layer", "Date"])
    )

with tab2:
    st.subheader("Table 1 - Well daily output")
    st.dataframe(table1)
    st.subheader("Table 2 - Well layer output")
    st.dataframe(table2)

with tab3:
    plot_source = st.selectbox("Table", ["Table 1", "Table 2"], index=0)
    if plot_source == "Table 1":
        df = table1.copy()
        well = st.selectbox("Well-name", sorted(df["Well-name"].dropna().unique()))
        patt_vals = sorted(df[df["Well-name"] == well]["Pattern"].dropna().unique())
        patt = st.selectbox("Pattern", patt_vals if patt_vals else [None])
        dff = df[(df["Well-name"] == well) & (df["Pattern"] == patt)].sort_values("Date")
        ycols = [
            c
            for c in dff.columns
            if c not in ["Date", "Well-name", "Well-type", "Pattern"] and pd.api.types.is_numeric_dtype(dff[c])
        ]
        if ycols:
            y = st.selectbox("Y-axis", ycols, index=0)
            fig, ax = plt.subplots()
            ax.plot(dff["Date"], dff[y])
            ax.set_xlabel("Date")
            ax.set_ylabel(y)
            ax.set_title(f"{y} - {well} - Pattern {patt}")
            st.pyplot(fig)
        else:
            st.info("No numeric columns available for this filter.")
    else:
        df = table2.copy()
        well = st.selectbox("Well-name (layer table)", sorted(df["Well-name"].dropna().unique()))
        dff = df[df["Well-name"] == well].copy()
        layer = st.selectbox("layer", sorted(dff["layer"].dropna().unique()))
        dff = dff[dff["layer"] == layer].sort_values("Date")
        ycols = [
            c
            for c in dff.columns
            if c not in ["Date", "Well-name", "layer", "Pattern"] and pd.api.types.is_numeric_dtype(dff[c])
        ]
        if ycols:
            y = st.selectbox("Y-axis (layer table)", ycols, index=0)
            fig, ax = plt.subplots()
            ax.plot(dff["Date"], dff[y])
            ax.set_xlabel("Date")
            ax.set_ylabel(y)
            ax.set_title(f"{y} - {well} - {layer}")
            st.pyplot(fig)
        else:
            st.info("No numeric columns available for this filter.")

with tab4:
    export_tables = {
        "Table_1_Well_Daily": table1,
        "Table_2_Well_Layer": table2,
        "Rates_Filled": rates_full,
    }
    xlsx_bytes = build_excel_bytes(export_tables, date_to_string=date_to_string_excel)
    csv_zip = build_csv_zip_bytes(export_tables, date_to_string=date_to_string_csv)

    st.download_button(
        "Download Excel",
        data=xlsx_bytes.getvalue(),
        file_name="well_allocation_outputs.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.download_button(
        "Download CSV ZIP",
        data=csv_zip.getvalue(),
        file_name="well_allocation_outputs_csv.zip",
        mime="application/zip",
    )
