import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
import zipfile
import re

st.set_page_config(layout="wide")
st.title("VRR & Allocation Surveillance – v9 (Export: Excel + CSV ZIP)")

# ============================================================
# Export utilities (Spotfire-safe)
# ============================================================

def clean_column_name(c: str) -> str:
    c = str(c)
    c = c.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    c = re.sub(r"\s+", " ", c).strip()
    # Spotfire sometimes dislikes trailing dots/spaces
    c = c.strip(" .")
    if c == "":
        c = "col"
    return c

def sanitize_df_for_spotfire(df: pd.DataFrame, date_to_string: bool = False) -> pd.DataFrame:
    """
    Makes a DataFrame safer for Spotfire ingestion:
    - Clean column names
    - Replace inf/-inf with NaN
    - Convert timezone-aware datetimes to naive
    - Optionally convert datetime columns to ISO strings
    """
    out = df.copy()

    # Clean columns
    out.columns = [clean_column_name(c) for c in out.columns]

    # Replace inf/-inf
    out = out.replace([np.inf, -np.inf], np.nan)

    # Convert datetime columns
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            # If tz-aware, remove tz
            try:
                if getattr(s.dt, "tz", None) is not None:
                    out[col] = s.dt.tz_localize(None)
            except Exception:
                # If it fails, coerce to datetime and drop tz
                out[col] = pd.to_datetime(s, errors="coerce")
                try:
                    if getattr(out[col].dt, "tz", None) is not None:
                        out[col] = out[col].dt.tz_localize(None)
                except Exception:
                    pass

            if date_to_string:
                # Stable ISO strings for Spotfire
                # If time part is always 00:00:00, keep date only
                dt = out[col]
                if dt.notna().any():
                    has_time = (dt.dropna().dt.hour.ne(0) | dt.dropna().dt.minute.ne(0) | dt.dropna().dt.second.ne(0)).any()
                    if has_time:
                        out[col] = dt.dt.strftime("%Y-%m-%d %H:%M:%S")
                    else:
                        out[col] = dt.dt.strftime("%Y-%m-%d")
                else:
                    out[col] = dt.astype("datetime64[ns]").dt.strftime("%Y-%m-%d")
    return out

def build_excel_bytes(dfs: dict, date_to_string: bool = False) -> BytesIO:
    """
    dfs: dict[sheet_name] = DataFrame
    Returns BytesIO containing an xlsx (Spotfire-safe)
    """
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet, df in dfs.items():
            safe = sanitize_df_for_spotfire(df, date_to_string=date_to_string)
            # Excel sheet name limit 31 chars
            sheet_safe = str(sheet)[:31]
            safe.to_excel(writer, sheet_name=sheet_safe, index=False)
    output.seek(0)  # Critical for Spotfire-safe reading
    return output

def build_csv_zip_bytes(dfs: dict, date_to_string: bool = True) -> BytesIO:
    """
    Returns BytesIO zip containing csv files (UTF-8-SIG) – very Spotfire-friendly.
    """
    zbuf = BytesIO()
    with zipfile.ZipFile(zbuf, mode="w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, df in dfs.items():
            safe = sanitize_df_for_spotfire(df, date_to_string=date_to_string)
            csv_bytes = safe.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            fname = f"{clean_column_name(name).replace(' ', '_')}.csv"
            z.writestr(fname, csv_bytes)
    zbuf.seek(0)
    return zbuf

# ============================================================
# Core helpers
# ============================================================

def _to_datetime(df, col, name):
    if col not in df.columns:
        raise ValueError(f"Missing required column '{col}' in {name}.")
    df[col] = pd.to_datetime(df[col])
    return df

def resolve_effective_layers(layers_df, rates_df, well_col):
    """
    For each (well, layer, date), pick the latest layer record whose Effective_Date <= Date.
    """
    layers = layers_df.copy()
    rates = rates_df.copy()

    layers = _to_datetime(layers, "Effective_Date", f"{well_col} layers")
    rates = _to_datetime(rates, "Date", f"{well_col} rates")

    df = layers.merge(rates[[well_col, "Date"]], on=well_col, how="left")
    df = df[df["Effective_Date"] <= df["Date"]]
    df = df.sort_values(["Effective_Date"])
    return df.groupby([well_col, "Layer", "Date"], as_index=False).tail(1)

def build_pattern_weights_for_producers(pattern_af_df, prod_rates_df, normalize=True, tol=0.02):
    """
    Producer can belong to multiple patterns on same date. Uses Effective_Date <= Date and Allocation_Factor.
    Returns (Producer, Date, Pattern, Pattern_AF) where Pattern_AF sums to 1 per Producer-Date if normalize=True.
    """
    paf = pattern_af_df.copy()
    prod = prod_rates_df.copy()

    paf = _to_datetime(paf, "Effective_Date", "Pattern Allocation Factors")
    prod = _to_datetime(prod, "Date", "Producer Rates")

    required = ["Pattern", "Producer", "Effective_Date", "Allocation_Factor"]
    miss = [c for c in required if c not in paf.columns]
    if miss:
        raise ValueError(f"Pattern Allocation file missing required columns: {miss}")

    base = paf[["Producer", "Pattern", "Effective_Date", "Allocation_Factor"]].dropna().drop_duplicates()

    m = prod[["Producer", "Date"]].drop_duplicates().merge(base, on="Producer", how="left")
    m = m[m["Effective_Date"] <= m["Date"]].copy()

    # pick latest effective per Producer-Date-Pattern
    m = (m.sort_values("Effective_Date")
           .groupby(["Producer", "Date", "Pattern"], as_index=False)
           .tail(1))

    m = m.rename(columns={"Allocation_Factor": "Pattern_AF"})

    sums = m.groupby(["Producer", "Date"])["Pattern_AF"].sum().reset_index(name="sum_af")

    if normalize:
        m = m.merge(sums, on=["Producer", "Date"], how="left")
        bad = m["sum_af"].isna() | (m["sum_af"] <= 0)
        if bad.any():
            ex = m.loc[bad, ["Producer", "Date"]].drop_duplicates().head(25)
            raise ValueError("Some Producer-Date have no effective pattern allocation (or zero sum AF).\n"
                             + ex.to_string(index=False))
        m["Pattern_AF"] = m["Pattern_AF"] / m["sum_af"]
        m.drop(columns=["sum_af"], inplace=True)
    else:
        bad = sums[(sums["sum_af"] < 1 - tol) | (sums["sum_af"] > 1 + tol)]
        if not bad.empty:
            raise ValueError("Allocation_Factor sums per Producer-Date are not ~1.\n"
                             + bad.head(25).to_string(index=False))

    return m[["Producer", "Date", "Pattern", "Pattern_AF"]]

def build_injector_pattern_map_unique(pattern_af_df, inj_rates_df):
    """
    v9 assumption: each Injector belongs to ONE Pattern per Date (effective dating).
    If ambiguous -> hard error.
    """
    paf = pattern_af_df.copy()
    inj = inj_rates_df.copy()

    paf = _to_datetime(paf, "Effective_Date", "Pattern Allocation Factors")
    inj = _to_datetime(inj, "Date", "Injector Rates")

    if "Injector" not in paf.columns or "Pattern" not in paf.columns:
        raise ValueError("Pattern Allocation file must include 'Injector' and 'Pattern' columns.")

    base = paf[["Injector", "Pattern", "Effective_Date"]].dropna().drop_duplicates()

    eligible = inj[["Injector", "Date"]].drop_duplicates().merge(base, on="Injector", how="left")
    eligible = eligible[eligible["Effective_Date"] <= eligible["Date"]].copy()

    if eligible.empty:
        raise ValueError("No effective Injector→Pattern mapping found (check Effective_Date coverage).")

    # Ambiguity at max effective date
    max_eff = eligible.groupby(["Injector", "Date"])["Effective_Date"].transform("max")
    latest = eligible[eligible["Effective_Date"] == max_eff]
    amb = latest.groupby(["Injector", "Date"])["Pattern"].nunique().reset_index(name="npat")
    amb = amb[amb["npat"] > 1]
    if not amb.empty:
        raise ValueError("Ambiguous Injector→Pattern mapping (injector in multiple patterns on same Date).\n"
                         + amb.head(25).to_string(index=False))

    # Resolve mapping
    m = (eligible.sort_values("Effective_Date")
               .groupby(["Injector", "Date"], as_index=False)
               .tail(1))
    return m[["Injector", "Date", "Pattern"]]

# ============================================================
# Sidebar – Inputs
# ============================================================

st.sidebar.header("Inputs")
use_dummy = st.sidebar.checkbox("Use dummy data", value=False)
Bo = st.sidebar.number_input("Bo (Prod_Res = Oil*Bo + Water)", value=1.2)

st.sidebar.markdown("---")
st.sidebar.subheader("Spotfire-safe export options")
date_to_string_excel = st.sidebar.checkbox("Convert Date/Datetime to text in Excel export (recommended for Spotfire)", value=True)
date_to_string_csv = st.sidebar.checkbox("Convert Date/Datetime to text in CSV export (recommended)", value=True)

# ============================================================
# Data Loading
# ============================================================

if use_dummy:
    dates = pd.date_range("2015-01-01", periods=12, freq="MS")

    prod_rates = pd.DataFrame({
        "Date": np.repeat(dates, 3),
        "Producer": ["Ru-217", "Ru-213", "Ru-212"] * len(dates),
        "Total_Oil": np.random.uniform(800, 1500, 3 * len(dates)),
        "Total_Water": np.random.uniform(400, 900, 3 * len(dates)),
    })

    inj_rates = pd.DataFrame({
        "Date": np.repeat(dates, 2),
        "Injector": ["Ru-216", "Ru-217"] * len(dates),
        "Total_Injection": np.random.uniform(2500, 4500, 2 * len(dates)),
    })

    prod_layers = pd.DataFrame({
        "Producer": ["Ru-217","Ru-217","Ru-213","Ru-213","Ru-212","Ru-212"],
        "Layer": ["L1","L2"] * 3,
        "Effective_Date": ["2010-01-01"] * 6,
        "Allocation_Method": ["KH"] * 6,
        "PLT_Factor": [np.nan] * 6,
        "K": [150, 80, 130, 70, 180, 90],
        "H": [20, 15, 18, 12, 22, 14],
        "Layer_Status": ["ON"] * 6,
    })

    inj_layers = pd.DataFrame({
        "Injector": ["Ru-216","Ru-216","Ru-217","Ru-217"],
        "Layer": ["L1","L2","L1","L2"],
        "Effective_Date": ["2010-01-01"] * 4,
        "ILT_Factor": [0.6, 0.4, 0.5, 0.5],
        "K": [200, 100, 180, 90],
        "H": [25, 20, 24, 18],
        "Layer_Status": ["ON"] * 4,
    })

    # Your structure: Producer split across patterns via Allocation_Factor
    pattern_allocation = pd.DataFrame({
        "Effective_Date": ["2015-01-01"] * 8,
        "Pattern": [1,1,1,1,2,2,2,2],
        "Injector": ["Ru-216","Ru-216","Ru-216","Ru-216","Ru-217","Ru-217","Ru-217","Ru-217"],
        "Producer": ["Ru-217","Ru-213","Ru-220","Ru-212","Ru-212","Ru-221","Ru-225","Ru-210"],
        "Allocation_Factor": [1,1,1,0.5,0.5,1,1,1],
    })

else:
    st.sidebar.header("Upload Excel Files")
    prod_file = st.sidebar.file_uploader("Producer Rates", type="xlsx")
    inj_file = st.sidebar.file_uploader("Injector Rates", type="xlsx")
    prod_layers_file = st.sidebar.file_uploader("Producer Layers Effective Date", type="xlsx")
    inj_layers_file = st.sidebar.file_uploader("Injector Layers Effective Date", type="xlsx")
    pattern_alloc_file = st.sidebar.file_uploader("Pattern Allocation (SOURCE OF TRUTH)", type="xlsx")

    if not all([prod_file, inj_file, prod_layers_file, inj_layers_file, pattern_alloc_file]):
        st.info("Please upload all required files or enable dummy data.")
        st.stop()

    prod_rates = pd.read_excel(prod_file)
    inj_rates = pd.read_excel(inj_file)
    prod_layers = pd.read_excel(prod_layers_file)
    inj_layers = pd.read_excel(inj_layers_file)
    pattern_allocation = pd.read_excel(pattern_alloc_file)

# ============================================================
# Required columns check
# ============================================================

for name, df, req in [
    ("Producer Rates", prod_rates, ["Date", "Producer", "Total_Oil", "Total_Water"]),
    ("Injector Rates", inj_rates, ["Date", "Injector", "Total_Injection"]),
    ("Producer Layers", prod_layers, ["Producer", "Layer", "Effective_Date", "Layer_Status", "K", "H", "Allocation_Method"]),
    ("Injector Layers", inj_layers, ["Injector", "Layer", "Effective_Date", "Layer_Status", "K", "H"]),
    ("Pattern Allocation", pattern_allocation, ["Effective_Date", "Pattern", "Injector", "Producer", "Allocation_Factor"]),
]:
    missing = [c for c in req if c not in df.columns]
    if missing:
        st.error(f"{name} missing required columns: {missing}")
        st.stop()

# ============================================================
# Build weights/mappings from pattern_allocation ONLY
# ============================================================

try:
    # Producer many-to-many pattern weights
    prod_pattern_w = build_pattern_weights_for_producers(pattern_allocation, prod_rates, normalize=True)

    # Injector unique pattern map (v9 assumption)
    inj_pattern_map = build_injector_pattern_map_unique(pattern_allocation, inj_rates)
except Exception as e:
    st.error(str(e))
    st.stop()

# Expand production by pattern
prod_rates = _to_datetime(prod_rates, "Date", "Producer Rates")
prod_rates["Prod_Res"] = prod_rates["Total_Oil"] * Bo + prod_rates["Total_Water"]

prod_by_pattern = prod_rates.merge(prod_pattern_w, on=["Producer", "Date"], how="left")
if prod_by_pattern["Pattern_AF"].isna().any():
    missing = prod_by_pattern.loc[prod_by_pattern["Pattern_AF"].isna(), ["Producer", "Date"]].drop_duplicates().head(25)
    st.error("Some Producer-Date rows have no pattern mapping in pattern_allocation.\n" + missing.to_string(index=False))
    st.stop()
prod_by_pattern["Prod_Res_split"] = prod_by_pattern["Prod_Res"] * prod_by_pattern["Pattern_AF"]

# Map injection to pattern (unique)
inj_rates = _to_datetime(inj_rates, "Date", "Injector Rates")
inj_rates_p = inj_rates.merge(inj_pattern_map, on=["Injector", "Date"], how="left")
if inj_rates_p["Pattern"].isna().any():
    missing = inj_rates_p.loc[inj_rates_p["Pattern"].isna(), ["Injector", "Date"]].drop_duplicates().head(25)
    st.error("Some Injector-Date rows have no pattern mapping in pattern_allocation.\n" + missing.to_string(index=False))
    st.stop()

# ============================================================
# Layer allocations
# ============================================================

# Producer layer allocation
prod_layers_eff = resolve_effective_layers(prod_layers, prod_rates, "Producer")
prod_layers_eff["KH"] = prod_layers_eff["K"] * prod_layers_eff["H"]
prod_layers_eff["Raw_Factor"] = np.where(
    prod_layers_eff["Allocation_Method"].astype(str).str.upper() == "PLT",
    prod_layers_eff.get("PLT_Factor", np.nan),
    prod_layers_eff["KH"],
)
prod_layers_eff = prod_layers_eff[prod_layers_eff["Layer_Status"].astype(str).str.upper() == "ON"].copy()
prod_layers_eff["Layer_AF"] = prod_layers_eff.groupby(["Producer", "Date"])["Raw_Factor"].transform(lambda x: x / x.sum())

prod_alloc = prod_rates.merge(prod_layers_eff, on=["Producer", "Date"], how="left")
prod_alloc["Total_Prod"] = prod_alloc["Total_Oil"] + prod_alloc["Total_Water"]
prod_alloc["Prod_Res_Layer"] = prod_alloc["Total_Prod"] * prod_alloc["Layer_AF"]

# Injector layer allocation
inj_layers_eff = resolve_effective_layers(inj_layers, inj_rates, "Injector")
inj_layers_eff["KH"] = inj_layers_eff["K"] * inj_layers_eff["H"]
inj_layers_eff["Raw_Factor"] = np.where(
    inj_layers_eff.get("ILT_Factor", np.nan).notna(),
    inj_layers_eff.get("ILT_Factor", np.nan),
    inj_layers_eff["KH"],
)
inj_layers_eff = inj_layers_eff[inj_layers_eff["Layer_Status"].astype(str).str.upper() == "ON"].copy()
inj_layers_eff["Layer_AF"] = inj_layers_eff.groupby(["Injector", "Date"])["Raw_Factor"].transform(lambda x: x / x.sum())

inj_alloc = inj_rates.merge(inj_layers_eff, on=["Injector", "Date"], how="left")
inj_alloc["Injection_Alloc"] = inj_alloc["Total_Injection"] * inj_alloc["Layer_AF"]
inj_alloc_p = inj_alloc.merge(inj_pattern_map, on=["Injector", "Date"], how="left")

# ============================================================
# VRR #1: Pattern (well level)
# ============================================================

inj_pattern = inj_rates_p.groupby(["Pattern", "Date"], as_index=False)["Total_Injection"].sum()
prod_pattern = prod_by_pattern.groupby(["Pattern", "Date"], as_index=False)["Prod_Res_split"].sum()

vrr_pattern = prod_pattern.merge(inj_pattern, on=["Pattern", "Date"], how="left")
vrr_pattern["Total_Injection"] = vrr_pattern["Total_Injection"].fillna(0.0)
vrr_pattern["VRR_Pattern"] = vrr_pattern["Total_Injection"] / vrr_pattern["Prod_Res_split"]
vrr_pattern["Cum_Inj"] = vrr_pattern.groupby("Pattern")["Total_Injection"].cumsum()
vrr_pattern["Cum_Prod"] = vrr_pattern.groupby("Pattern")["Prod_Res_split"].cumsum()
vrr_pattern["Cum_VRR_Pattern"] = vrr_pattern["Cum_Inj"] / vrr_pattern["Cum_Prod"]

# ============================================================
# VRR #2: Pattern–Layer
# ============================================================

# Split producer layer production by Producer->Pattern weights
prod_alloc_p = prod_alloc.merge(prod_pattern_w, on=["Producer", "Date"], how="left")
if prod_alloc_p["Pattern_AF"].isna().any():
    missing = prod_alloc_p.loc[prod_alloc_p["Pattern_AF"].isna(), ["Producer", "Date"]].drop_duplicates().head(25)
    st.error("Missing Producer-Date pattern mapping when building Pattern–Layer VRR:\n" + missing.to_string(index=False))
    st.stop()

prod_alloc_p["Prod_Res_Layer_split"] = prod_alloc_p["Prod_Res_Layer"] * prod_alloc_p["Pattern_AF"]
prod_pattern_layer = prod_alloc_p.groupby(["Pattern", "Layer", "Date"], as_index=False)["Prod_Res_Layer_split"].sum()

inj_pattern_layer = inj_alloc_p.groupby(["Pattern", "Layer", "Date"], as_index=False)["Injection_Alloc"].sum()

vrr_pattern_layer = prod_pattern_layer.merge(inj_pattern_layer, on=["Pattern", "Layer", "Date"], how="left")
vrr_pattern_layer["Injection_Alloc"] = vrr_pattern_layer["Injection_Alloc"].fillna(0.0)
vrr_pattern_layer["VRR_Pattern_Layer"] = vrr_pattern_layer["Injection_Alloc"] / vrr_pattern_layer["Prod_Res_Layer_split"]
vrr_pattern_layer["Cum_Inj"] = vrr_pattern_layer.groupby(["Pattern", "Layer"])["Injection_Alloc"].cumsum()
vrr_pattern_layer["Cum_Prod"] = vrr_pattern_layer.groupby(["Pattern", "Layer"])["Prod_Res_Layer_split"].cumsum()
vrr_pattern_layer["Cum_VRR_Pattern_Layer"] = vrr_pattern_layer["Cum_Inj"] / vrr_pattern_layer["Cum_Prod"]

# ============================================================
# Tabs
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs(["Inputs QC", "VRR Results", "Plot", "Export (Spotfire-safe)"])

with tab1:
    st.subheader("Pattern Allocation (raw)")
    st.dataframe(pattern_allocation)

    st.subheader("Producer→Pattern weights (effective dated + normalized)")
    st.dataframe(prod_pattern_w.sort_values(["Producer", "Date", "Pattern"]))

    st.subheader("Injector→Pattern map (unique per Injector-Date)")
    st.dataframe(inj_pattern_map.sort_values(["Injector", "Date"]))

    st.subheader("Producer Allocation (Layer)")
    st.dataframe(prod_alloc)

    st.subheader("Injector Allocation (Layer)")
    st.dataframe(inj_alloc)

with tab2:
    st.subheader("VRR per Pattern (well level)")
    st.dataframe(vrr_pattern.sort_values(["Pattern", "Date"]))

    st.subheader("VRR per Pattern–Layer")
    st.dataframe(vrr_pattern_layer.sort_values(["Pattern", "Layer", "Date"]))

with tab3:
    st.subheader("Plot VRR per Pattern")
    pattern_sel = st.selectbox("Select Pattern", sorted(vrr_pattern["Pattern"].unique()))
    metric = st.radio("Metric", ["VRR_Pattern", "Cum_VRR_Pattern"], index=0)

    d = vrr_pattern[vrr_pattern["Pattern"] == pattern_sel].sort_values("Date")
    fig, ax = plt.subplots()
    ax.plot(d["Date"], d[metric])
    ax.set_xlabel("Date")
    ax.set_ylabel(metric)
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("Plot VRR per Pattern–Layer")
    layers = sorted(vrr_pattern_layer[vrr_pattern_layer["Pattern"] == pattern_sel]["Layer"].unique())
    if layers:
        layer_sel = st.selectbox("Select Layer", layers)
        metric2 = st.radio("Metric (Pattern–Layer)", ["VRR_Pattern_Layer", "Cum_VRR_Pattern_Layer"], index=0)

        d2 = vrr_pattern_layer[(vrr_pattern_layer["Pattern"] == pattern_sel) & (vrr_pattern_layer["Layer"] == layer_sel)].sort_values("Date")
        fig2, ax2 = plt.subplots()
        ax2.plot(d2["Date"], d2[metric2])
        ax2.set_xlabel("Date")
        ax2.set_ylabel(metric2)
        st.pyplot(fig2)
    else:
        st.info("No layers found for this pattern selection.")

with tab4:
    st.write("### Spotfire-safe exports")
    st.write("- Excel sometimes fails in Spotfire if buffer is not rewound, or if there are timezone datetimes / inf values / messy headers.")
    st.write("- CSV is usually the most stable choice for Spotfire.")

    export_tables = {
        "Producer_Pattern_Weights": prod_pattern_w,
        "Injector_Pattern_Map": inj_pattern_map,
        "Prod_Split_By_Pattern": prod_by_pattern,
        "VRR_Pattern": vrr_pattern,
        "VRR_Pattern_Layer": vrr_pattern_layer,
        "Prod_Layer_Alloc": prod_alloc,
        "Inj_Layer_Alloc": inj_alloc,
    }

    # Excel bytes (Spotfire-safe)
    excel_bytes = build_excel_bytes(export_tables, date_to_string=date_to_string_excel)
    st.download_button(
        "Download Excel",
        data=excel_bytes.getvalue(),
        file_name="VRR_Results_v9_spotfire_safe.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    # CSV ZIP bytes (very stable for Spotfire)
    csv_zip = build_csv_zip_bytes(export_tables, date_to_string=date_to_string_csv)
    st.download_button(
        "Download CSV ZIP (recommended)",
        data=csv_zip.getvalue(),
        file_name="VRR_Results_v9_csv.zip",
        mime="application/zip"
    )
