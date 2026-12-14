import io
import os
import time
import requests
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# --- Page Configuration ---
st.set_page_config(
    page_title="European Bank & ECB Live Macro-Retention Dashboard",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

DEFAULT_CSV_PATH = "European_Bank (3).csv"
ECB_HOME_URL = "https://www.ecb.europa.eu/home/html/index.en.html"
ECB_API_BASE = "https://data-api.ecb.europa.eu/service/data"

# Official ECB SDMX REST API Series Endpoints (Free, no API key required)
ECB_SERIES = {
    "Deposit_Facility_Rate": {
        "url": f"{ECB_API_BASE}/FM/B.U2.EUR.4F.KR.DFR.LEV?format=csvdata&lastNObservations=12",
        "label": "ECB Deposit Facility Rate (%)",
        "fallback": 2.50,
    },
    "MRO_Rate": {
        "url": f"{ECB_API_BASE}/FM/B.U2.EUR.4F.KR.MRR_FR.LEV?format=csvdata&lastNObservations=12",
        "label": "ECB Main Refinancing Rate (%)",
        "fallback": 2.65,
    },
    "EUR_USD": {
        "url": f"{ECB_API_BASE}/EXR/D.USD.EUR.SP00.A?format=csvdata&lastNObservations=30",
        "label": "EUR/USD Reference Rate",
        "fallback": 1.0801,
    },
    "Euro_Inflation_HICP": {
        "url": f"{ECB_API_BASE}/ICP/M.U2.N.000000.4.ANR?format=csvdata&lastNObservations=18",
        "label": "Euro Area HICP Inflation (YoY %)",
        "fallback": 2.00,
    },
}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_ecb_live_series() -> dict:
    """Fetches live ECB statistical series directly from data-api.ecb.europa.eu."""
    results = {}
    headers = {"Accept": "text/csv", "User-Agent": "Mozilla/5.0"}

    for key, meta in ECB_SERIES.items():
        try:
            resp = requests.get(meta["url"], headers=headers, timeout=10)
            resp.raise_for_status()
            series_df = pd.read_csv(io.StringIO(resp.text))
            if {"TIME_PERIOD", "OBS_VALUE"}.issubset(series_df.columns):
                clean = series_df[["TIME_PERIOD", "OBS_VALUE"]].dropna().copy()
                clean["OBS_VALUE"] = pd.to_numeric(clean["OBS_VALUE"], errors="coerce")
                clean = clean.dropna()
                if not clean.empty:
                    results[key] = {
                        "status": "Live ECB API",
                        "latest_value": float(clean["OBS_VALUE"].iloc[-1]),
                        "latest_period": str(clean["TIME_PERIOD"].iloc[-1]),
                        "history": clean,
                        "label": meta["label"],
                    }
                    continue
        except Exception:
            pass

        # Fallback if network/firewall blocks outbound ECB API requests
        results[key] = {
            "status": "Fallback Benchmark",
            "latest_value": meta["fallback"],
            "latest_period": "Latest Benchmark",
            "history": pd.DataFrame({
                "TIME_PERIOD": ["Benchmark"],
                "OBS_VALUE": [meta["fallback"]],
            }),
            "label": meta["label"],
        }
    return results


def get_file_signature(file_path: str):
    if os.path.exists(file_path):
        stat = os.stat(file_path)
        return True, stat.st_mtime, stat.st_size
    return False, None, None


def load_bank_csv(uploaded_file, force_reload: bool) -> tuple[pd.DataFrame, str]:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file), "Uploaded CSV File"

    exists, mtime, size = get_file_signature(DEFAULT_CSV_PATH)
    if not exists:
        # Fallback check for European_Bank.csv if (3) is renamed
        if os.path.exists("European_Bank.csv"):
            return pd.read_csv("European_Bank.csv"), "Local File (European_Bank.csv)"
        raise FileNotFoundError(f"'{DEFAULT_CSV_PATH}' not found.")

    sig = (mtime, size)
    if (
        force_reload
        or "bank_raw_df" not in st.session_state
        or st.session_state.get("bank_csv_sig") != sig
    ):
        st.session_state["bank_raw_df"] = pd.read_csv(DEFAULT_CSV_PATH)
        st.session_state["bank_csv_sig"] = sig
        st.session_state["last_sync_ts"] = time.strftime("%H:%M:%S")

    return st.session_state["bank_raw_df"], f"Live File Watch ({DEFAULT_CSV_PATH})"


def enrich_with_ecb_context(
    raw_df: pd.DataFrame,
    dfr_rate: float,
    eur_usd: float,
    hicp_inflation: float
) -> pd.DataFrame:
    """Enriches customer records with retention scores and live ECB macro metrics."""
    df = raw_df.copy()

    numeric_cols = [
        "Year", "CustomerId", "CreditScore", "Age", "Tenure",
        "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember",
        "EstimatedSalary", "Exited"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[
        "CreditScore", "Age", "Tenure", "Balance",
        "NumOfProducts", "IsActiveMember", "Exited"
    ])

    df["Engagement_Status"] = df["IsActiveMember"].map({
        1: "Active (Engaged)",
        0: "Inactive (Disengaged)"
    }).fillna("Inactive (Disengaged)")

    df["Churn_Status"] = df["Exited"].map({
        1: "Churned",
        0: "Retained"
    }).fillna("Retained")

    # Live ECB Macro Enrichment Columns
    df["Balance_USD"] = (df["Balance"] * eur_usd).round(2)
    df["Annual_ECB_Deposit_Benchmark_EUR"] = (df["Balance"] * (dfr_rate / 100.0)).round(2)
    real_rate = (dfr_rate - hicp_inflation) / 100.0
    df["Real_Purchasing_Power_Delta_EUR"] = (df["Balance"] * real_rate).round(2)

    # Composite Retention Strength Score (0 to 100)
    max_tenure = max(float(df["Tenure"].max()), 1.0)
    engagement_pts = df["IsActiveMember"] * 35.0
    product_pts = df["NumOfProducts"].map({2: 30.0, 1: 15.0, 3: 5.0, 4: 0.0}).fillna(10.0)
    tenure_pts = (df["Tenure"].clip(lower=0) / max_tenure) * 20.0
    credit_pts = ((df["CreditScore"] - 350.0) / (850.0 - 350.0)).clip(0.0, 1.0) * 15.0

    df["Retention_Score"] = (engagement_pts + product_pts + tenure_pts + credit_pts).round(1)
    df["Retention_Tier"] = pd.cut(
        df["Retention_Score"],
        bins=[-1, 40, 70, 100],
        labels=["At-Risk (0–40)", "Moderate (41–70)", "Strong (71–100)"]
    )
    return df


# --- Sidebar Controls ---
st.sidebar.title("🏛️ ECB + Bank Live Controls")
st.sidebar.markdown(f"[Official ECB Portal ↗]({ECB_HOME_URL})")

with st.sidebar.expander("⚡ Live Data Sync & Auto-Refresh", expanded=True):
    uploaded_csv = st.file_uploader("Upload Updated Bank CSV", type=["csv"])
    auto_poll = st.toggle("Auto-Refresh Every 15s", value=False)
    if st.button("🔄 Sync ECB API & CSV Now", use_container_width=True):
        fetch_ecb_live_series.clear()
        st.session_state["last_sync_ts"] = time.strftime("%H:%M:%S")
        st.rerun()

try:
    base_df, csv_source = load_bank_csv(uploaded_csv, force_reload=False)
except FileNotFoundError as err:
    st.error(f"{err} Place `{DEFAULT_CSV_PATH}` in your working folder or upload it in the sidebar.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.header("🎛️ Customer Segment Filters")

engagement_options = ["Active (Engaged)", "Inactive (Disengaged)"]
selected_engagement = st.sidebar.multiselect(
    "Engagement Status",
    options=engagement_options,
    default=engagement_options
)

selected_geo = st.sidebar.multiselect(
    "Geography",
    options=sorted(base_df["Geography"].dropna().unique()),
    default=sorted(base_df["Geography"].dropna().unique())
)

min_prod, max_prod = int(base_df["NumOfProducts"].min()), int(base_df["NumOfProducts"].max())
product_range = st.sidebar.slider(
    "Product Count Range",
    min_value=min_prod,
    max_value=max_prod,
    value=(min_prod, max_prod),
    step=1
)

st.sidebar.subheader("💰 Balance & Salary Thresholds")
balance_threshold = st.sidebar.slider(
    "Minimum Account Balance (€)",
    min_value=0.0,
    max_value=max(float(base_df["Balance"].max()), 5000.0),
    value=0.0,
    step=5000.0
)

salary_threshold = st.sidebar.slider(
    "Minimum Estimated Salary (€)",
    min_value=0.0,
    max_value=max(float(base_df["EstimatedSalary"].max()), 5000.0),
    value=0.0,
    step=5000.0
)


@st.fragment(run_every=15 if auto_poll else None)
def render_live_dashboard():
    ecb_data = fetch_ecb_live_series()
    dfr_val = ecb_data["Deposit_Facility_Rate"]["latest_value"]
    mro_val = ecb_data["MRO_Rate"]["latest_value"]
    fx_val = ecb_data["EUR_USD"]["latest_value"]
    hicp_val = ecb_data["Euro_Inflation_HICP"]["latest_value"]

    enriched_df = enrich_with_ecb_context(base_df, dfr_val, fx_val, hicp_val)

    filtered_df = enriched_df[
        (enriched_df["Engagement_Status"].isin(selected_engagement)) &
        (enriched_df["Geography"].isin(selected_geo)) &
        (enriched_df["NumOfProducts"].between(product_range[0], product_range[1])) &
        (enriched_df["Balance"] >= balance_threshold) &
        (enriched_df["EstimatedSalary"] >= salary_threshold)
    ]

    sync_time = st.session_state.get("last_sync_ts", time.strftime("%H:%M:%S"))
    api_status = ecb_data["Deposit_Facility_Rate"]["status"]

    st.title("🏛️ European Bank Retention & Live ECB Macro Dashboard")
    st.caption(
        f"**ECB Feed:** {api_status} ([ecb.europa.eu]({ECB_HOME_URL})) | "
        f"**Dataset:** {csv_source} | **Last Sync:** {sync_time} | "
        f"**Filtered Records:** {len(filtered_df):,} / {len(enriched_df):,}"
    )

    # --- Top Strip: Live ECB Policy & Market Indicators ---
    st.subheader("📡 Live European Central Bank (ECB) Key Indicators")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric(
        "ECB Deposit Facility Rate",
        f"{dfr_val:.2f}%",
        help=f"Period: {ecb_data['Deposit_Facility_Rate']['latest_period']}"
    )
    e2.metric(
        "ECB Main Refinancing Rate",
        f"{mro_val:.2f}%",
        help=f"Period: {ecb_data['MRO_Rate']['latest_period']}"
    )
    e3.metric(
        "EUR / USD Reference Rate",
        f"{fx_val:.4f}",
        help=f"Period: {ecb_data['EUR_USD']['latest_period']}"
    )
    e4.metric(
        "Euro Area Inflation (HICP)",
        f"{hicp_val:.2f}%",
        delta=f"Real Rate: {dfr_val - hicp_val:+.2f}%",
        help=f"Period: {ecb_data['Euro_Inflation_HICP']['latest_period']}"
    )

    st.markdown("---")

    if filtered_df.empty:
        st.warning("No customer records match your current sidebar filters.")
        return

    # --- Second Strip: Bank Portfolio & ECB-Adjusted Metrics ---
    st.subheader("🏦 Customer Portfolio & Macro-Adjusted KPIs")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Filtered Customers", f"{len(filtered_df):,}")
    k2.metric("Portfolio Churn Rate", f"{filtered_df['Exited'].mean() * 100:.2f}%")
    k3.metric("Active Engagement Rate", f"{filtered_df['IsActiveMember'].mean() * 100:.1f}%")
    k4.metric("Total Deposits (EUR / USD)", f"€{filtered_df['Balance'].sum() / 1e6:.1f}M", f"${filtered_df['Balance_USD'].sum() / 1e6:.1f}M USD")
    k5.metric("Annual ECB Rate Benchmark", f"€{filtered_df['Annual_ECB_Deposit_Benchmark_EUR'].sum() / 1e6:.2f}M")

    st.markdown("---")

    # --- Analytical Tabs ---
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 1. Live ECB Macro Trends",
        "📊 2. Engagement vs. Churn",
        "📦 3. Product Utilization",
        "🚨 4. High-Value Disengaged",
        "🛡️ 5. Retention Scoring"
    ])

    # TAB 1: Live ECB Trends & Deposit Rate Sensitivity
    with tab1:
        st.subheader("Live ECB Monetary Policy & Exchange Rate Feed")
        m_col1, m_col2 = st.columns(2)

        with m_col1:
            dfr_hist = ecb_data["Deposit_Facility_Rate"]["history"]
            fig_dfr = px.line(
                dfr_hist,
                x="TIME_PERIOD",
                y="OBS_VALUE",
                markers=True,
                title="ECB Deposit Facility Rate Trajectory (%)"
            )
            fig_dfr.update_layout(xaxis_title="Effective Date", yaxis_title="Rate (% per annum)")
            st.plotly_chart(fig_dfr, use_container_width=True)

        with m_col2:
            fx_hist = ecb_data["EUR_USD"]["history"]
            fig_fx = px.line(
                fx_hist,
                x="TIME_PERIOD",
                y="OBS_VALUE",
                markers=True,
                title="Recent Daily EUR/USD Reference Exchange Rate"
            )
            fig_fx.update_layout(xaxis_title="Date", yaxis_title="USD per 1 EUR")
            st.plotly_chart(fig_fx, use_container_width=True)

        st.markdown("#### Deposit Sensitivity by Country Under Current ECB Rate")
        geo_macro = (
            filtered_df.groupby("Geography")
            .agg(
                Customers=("CustomerId", "count"),
                Total_Balance_EUR=("Balance", "sum"),
                Total_Balance_USD=("Balance_USD", "sum"),
                Annual_ECB_Yield_EUR=("Annual_ECB_Deposit_Benchmark_EUR", "sum"),
                Churn_Rate_Pct=("Exited", lambda x: x.mean() * 100),
            )
            .reset_index()
        )
        st.dataframe(
            geo_macro.style.format({
                "Customers": "{:,}",
                "Total_Balance_EUR": "€{:,.2f}",
                "Total_Balance_USD": "${:,.2f}",
                "Annual_ECB_Yield_EUR": "€{:,.2f}",
                "Churn_Rate_Pct": "{:.2f}%",
            }),
            use_container_width=True
        )

    # TAB 2: Engagement vs Churn
    with tab2:
        st.subheader("Engagement vs. Churn Overview")
        c1, c2 = st.columns(2)
        with c1:
            eng_churn = (
                filtered_df.groupby(["Engagement_Status", "Churn_Status"])
                .size()
                .reset_index(name="Customers")
            )
            fig_eng = px.bar(
                eng_churn,
                x="Engagement_Status",
                y="Customers",
                color="Churn_Status",
                barmode="group",
                text_auto=True,
                title="Customer Count: Active vs. Inactive",
                color_discrete_map={"Retained": "#1f77b4", "Churned": "#d62728"}
            )
            st.plotly_chart(fig_eng, use_container_width=True)

        with c2:
            geo_eng = (
                filtered_df.groupby(["Geography", "Engagement_Status"])["Exited"]
                .mean()
                .mul(100)
                .reset_index(name="Churn_Rate_Pct")
            )
            fig_geo = px.bar(
                geo_eng,
                x="Geography",
                y="Churn_Rate_Pct",
                color="Engagement_Status",
                barmode="group",
                text=geo_eng["Churn_Rate_Pct"].apply(lambda x: f"{x:.1f}%"),
                title="Churn Rate (%) by Geography & Engagement",
                color_discrete_map={"Active (Engaged)": "#2ca02c", "Inactive (Disengaged)": "#ff7f0e"}
            )
            st.plotly_chart(fig_geo, use_container_width=True)

    # TAB 3: Product Utilization
    with tab3:
        st.subheader("Product Utilization Impact Analysis")
        prod_df = (
            filtered_df.groupby("NumOfProducts")
            .agg(
                Customers=("CustomerId", "count"),
                Churn_Rate_Pct=("Exited", lambda x: x.mean() * 100),
                Avg_Balance_EUR=("Balance", "mean"),
                Avg_Balance_USD=("Balance_USD", "mean"),
            )
            .reset_index()
        )
        p1, p2 = st.columns(2)
        with p1:
            fig_prod = px.bar(
                prod_df,
                x="NumOfProducts",
                y="Churn_Rate_Pct",
                text=prod_df["Churn_Rate_Pct"].apply(lambda x: f"{x:.1f}%"),
                color="Churn_Rate_Pct",
                color_continuous_scale="RdYlGn_r",
                title="Churn Rate (%) by Number of Products"
            )
            fig_prod.update_layout(xaxis=dict(tickmode="linear", dtick=1))
            st.plotly_chart(fig_prod, use_container_width=True)

        with p2:
            fig_box = px.box(
                filtered_df,
                x="NumOfProducts",
                y="Balance",
                color="Churn_Status",
                title="Balance Distribution (€) Across Product Tiers",
                color_discrete_map={"Retained": "#1f77b4", "Churned": "#d62728"}
            )
            st.plotly_chart(fig_box, use_container_width=True)

        st.dataframe(
            prod_df.style.format({
                "Customers": "{:,}",
                "Churn_Rate_Pct": "{:.2f}%",
                "Avg_Balance_EUR": "€{:,.2f}",
                "Avg_Balance_USD": "${:,.2f}",
            }),
            use_container_width=True
        )

    # TAB 4: High-Value Disengaged Detector
    with tab4:
        st.subheader("High-Value Disengaged Customer Detector")
        hv1, hv2, hv3 = st.columns(3)
        hv_bal = hv1.number_input("High-Value Balance Cutoff (€)", min_value=0, value=100000, step=10000)
        hv_sal = hv2.number_input("High-Value Salary Cutoff (€)", min_value=0, value=100000, step=10000)
        inc_churn = hv3.checkbox("Include Already Churned Accounts", value=False)

        disengaged_hv = filtered_df[
            (filtered_df["IsActiveMember"] == 0) &
            ((filtered_df["Balance"] >= hv_bal) | (filtered_df["EstimatedSalary"] >= hv_sal))
        ]
        if not inc_churn:
            disengaged_hv = disengaged_hv[disengaged_hv["Exited"] == 0]

        m1, m2, m3 = st.columns(3)
        m1.metric("Flagged High-Value Disengaged", f"{len(disengaged_hv):,}")
        m2.metric("Capital at Risk (EUR)", f"€{disengaged_hv['Balance'].sum():,.2f}")
        m3.metric("Capital at Risk (USD @ ECB FX)", f"${disengaged_hv['Balance_USD'].sum():,.2f}")

        if not disengaged_hv.empty:
            cols = [
                "CustomerId", "Surname", "Geography", "Age", "Balance",
                "Balance_USD", "Annual_ECB_Deposit_Benchmark_EUR",
                "EstimatedSalary", "NumOfProducts", "Retention_Score", "Churn_Status"
            ]
            st.dataframe(disengaged_hv[cols].sort_values(by="Balance", ascending=False), use_container_width=True)
            st.download_button(
                "📥 Export High-Value Outreach List (CSV)",
                data=disengaged_hv[cols].to_csv(index=False).encode("utf-8"),
                file_name="ecb_enriched_high_value_disengaged.csv",
                mime="text/csv"
            )
        else:
            st.info("No disengaged customers match these cutoffs.")

    # TAB 5: Retention Strength Scoring
    with tab5:
        st.subheader("Retention Strength Scoring Panels")
        tier_counts = (
            filtered_df["Retention_Tier"]
            .value_counts()
            .reindex(["Strong (71–100)", "Moderate (41–70)", "At-Risk (0–40)"])
            .fillna(0)
        )
        s1, s2, s3 = st.columns(3)
        s1.metric("🟢 Strong (71–100)", f"{int(tier_counts['Strong (71–100)']):,}")
        s2.metric("🟡 Moderate (41–70)", f"{int(tier_counts['Moderate (41–70)']):,}")
        s3.metric("🔴 At-Risk (0–40)", f"{int(tier_counts['At-Risk (0–40)']):,}")

        r1, r2 = st.columns(2)
        with r1:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=filtered_df["Retention_Score"].mean(),
                title={"text": "Average Retention Strength Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#1f77b4"},
                    "steps": [
                        {"range": [0, 40], "color": "#ffcccc"},
                        {"range": [40, 70], "color": "#fff3cd"},
                        {"range": [70, 100], "color": "#d4edda"}
                    ]
                }
            ))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with r2:
            tier_churn = (
                filtered_df.groupby("Retention_Tier", observed=False)["Exited"]
                .agg(Customers="count", Actual_Churn_Rate=lambda x: x.mean() * 100)
                .reset_index()
            )
            fig_tier = px.bar(
                tier_churn,
                x="Retention_Tier",
                y="Actual_Churn_Rate",
                text=tier_churn["Actual_Churn_Rate"].apply(lambda x: f"{x:.1f}%"),
                color="Retention_Tier",
                title="Observed Churn Rate by Retention Tier",
                color_discrete_map={
                    "Strong (71–100)": "#2ca02c",
                    "Moderate (41–70)": "#ffbf00",
                    "At-Risk (0–40)": "#d62728"
                }
            )
            fig_tier.update_layout(yaxis_title="Observed Churn Rate (%)", showlegend=False)
            st.plotly_chart(fig_tier, use_container_width=True)


render_live_dashboard()