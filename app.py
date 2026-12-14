import os
import time
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# --- Page Configuration ---
st.set_page_config(
    page_title="European Bank Live Retention Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

DEFAULT_CSV_PATH = "European_Bank.csv"


def get_file_signature(file_path: str):
    """Returns (exists, modified_timestamp, file_size) to detect live CSV edits."""
    if os.path.exists(file_path):
        stat = os.stat(file_path)
        return True, stat.st_mtime, stat.st_size
    return False, None, None


def enrich_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Computes live analytical dimensions and retention strength scores."""
    df = raw_df.copy()

    # Ensure core numeric columns are clean
    numeric_cols = [
        "Year", "CustomerId", "CreditScore", "Age", "Tenure",
        "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember",
        "EstimatedSalary", "Exited"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "IsActiveMember", "Exited"])

    df["Engagement_Status"] = df["IsActiveMember"].map({
        1: "Active (Engaged)",
        0: "Inactive (Disengaged)"
    }).fillna("Inactive (Disengaged)")

    df["Churn_Status"] = df["Exited"].map({
        1: "Churned",
        0: "Retained"
    }).fillna("Retained")

    # Composite Retention Strength Score (0 - 100)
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


def load_live_base_data(uploaded_file, force_reload: bool):
    """Loads uploaded CSV or watches local CSV file changes automatically."""
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file), "Uploaded CSV Stream"

    exists, mtime, size = get_file_signature(DEFAULT_CSV_PATH)
    if not exists:
        raise FileNotFoundError(f"'{DEFAULT_CSV_PATH}' not found.")

    sig = (mtime, size)
    if (
        force_reload
        or "base_raw_df" not in st.session_state
        or st.session_state.get("csv_signature") != sig
    ):
        st.session_state["base_raw_df"] = pd.read_csv(DEFAULT_CSV_PATH)
        st.session_state["csv_signature"] = sig
        st.session_state["last_sync_time"] = time.strftime("%H:%M:%S")

    return st.session_state["base_raw_df"], f"Live File Watch ({DEFAULT_CSV_PATH})"


def append_simulated_batch(df_current: pd.DataFrame, batch_size: int = 25) -> pd.DataFrame:
    """Appends synthetic incoming customer events so you can test live dashboard updates."""
    rng = np.random.default_rng()
    start_id = int(df_current["CustomerId"].max()) + 1 if "CustomerId" in df_current.columns else 16000000
    geos = sorted(df_current["Geography"].unique()) if "Geography" in df_current.columns else ["France", "Germany", "Spain"]

    new_rows = pd.DataFrame({
        "Year": [int(df_current["Year"].max())] * batch_size if "Year" in df_current.columns else [2025] * batch_size,
        "CustomerId": np.arange(start_id, start_id + batch_size),
        "Surname": rng.choice(["Weber", "Rossi", "Laurent", "Silva", "Keller", "Dubois"], size=batch_size),
        "CreditScore": rng.integers(450, 840, size=batch_size),
        "Geography": rng.choice(geos, size=batch_size),
        "Gender": rng.choice(["Male", "Female"], size=batch_size),
        "Age": rng.integers(22, 72, size=batch_size),
        "Tenure": rng.integers(0, 10, size=batch_size),
        "Balance": np.round(rng.choice([0.0, 65000.0, 115000.0, 145000.0, 175000.0], size=batch_size) + rng.normal(0, 5000, size=batch_size).clip(0), 2),
        "NumOfProducts": rng.choice([1, 2, 3], p=[0.5, 0.4, 0.1], size=batch_size),
        "HasCrCard": rng.choice([0, 1], size=batch_size),
        "IsActiveMember": rng.choice([0, 1], p=[0.48, 0.52], size=batch_size),
        "EstimatedSalary": np.round(rng.uniform(25000, 190000, size=batch_size), 2),
        "Exited": rng.choice([0, 1], p=[0.8, 0.2], size=batch_size),
    })
    return pd.concat([df_current, new_rows], ignore_index=True)


# --- Session State for Live Stream Buffer ---
if "live_stream_active" not in st.session_state:
    st.session_state["live_stream_active"] = False
if "stream_df" not in st.session_state:
    st.session_state["stream_df"] = None

# --- Sidebar: Live Stream & Filters ---
st.sidebar.title("📡 Live Analytics Controls")

with st.sidebar.expander("⚡ Live Data Feed & Auto-Refresh", expanded=True):
    uploaded_csv = st.file_uploader("Upload Live / Updated CSV", type=["csv"])
    auto_refresh = st.toggle("Auto-Poll Every 5s", value=False)
    live_sim = st.toggle("Simulate Live Incoming Events", value=False)
    force_sync = st.button("🔄 Force Sync Now", use_container_width=True)
    if st.button("🧹 Reset Live Buffer", use_container_width=True):
        st.session_state["stream_df"] = None
        st.rerun()

try:
    base_df, source_label = load_live_base_data(uploaded_csv, force_sync)
except FileNotFoundError as err:
    st.error(f"{err} Place `{DEFAULT_CSV_PATH}` in the working folder or upload a CSV above.")
    st.stop()

# Maintain live working dataframe
if st.session_state["stream_df"] is None or uploaded_csv is not None or force_sync:
    st.session_state["stream_df"] = base_df.copy()

if live_sim:
    st.session_state["stream_df"] = append_simulated_batch(st.session_state["stream_df"], batch_size=15)
    st.session_state["last_sync_time"] = time.strftime("%H:%M:%S")

df = enrich_dataframe(st.session_state["stream_df"])
last_sync = st.session_state.get("last_sync_time", time.strftime("%H:%M:%S"))

st.sidebar.markdown("---")
st.sidebar.header("🎛️ Live Segment Filters")

engagement_options = ["Active (Engaged)", "Inactive (Disengaged)"]
selected_engagement = st.sidebar.multiselect(
    "Engagement Status",
    options=engagement_options,
    default=engagement_options
)

selected_geo = st.sidebar.multiselect(
    "Geography",
    options=sorted(df["Geography"].unique()),
    default=sorted(df["Geography"].unique())
)

min_prod, max_prod = int(df["NumOfProducts"].min()), int(df["NumOfProducts"].max())
product_range = st.sidebar.slider(
    "Product Count Range",
    min_value=min_prod,
    max_value=max_prod,
    value=(min_prod, max_prod),
    step=1
)

st.sidebar.subheader("💰 Financial Thresholds")
max_bal = max(float(df["Balance"].max()), 5000.0)
max_sal = max(float(df["EstimatedSalary"].max()), 5000.0)

balance_threshold = st.sidebar.slider(
    "Minimum Account Balance (€)",
    min_value=0.0,
    max_value=max_bal,
    value=0.0,
    step=5000.0
)

salary_threshold = st.sidebar.slider(
    "Minimum Estimated Salary (€)",
    min_value=0.0,
    max_value=max_sal,
    value=0.0,
    step=5000.0
)


@st.fragment(run_every=5 if auto_refresh else None)
def render_live_analytics_body(
    current_df: pd.DataFrame,
    source_name: str,
    sync_ts: str,
    sim_enabled: bool,
    polling_enabled: bool
):
    # If auto-polling or simulation is enabled inside the fragment, tick simulation if on
    working_df = current_df
    if sim_enabled and polling_enabled:
        working_df = append_simulated_batch(working_df, batch_size=10)
        st.session_state["stream_df"] = working_df
        working_df = enrich_dataframe(working_df)
        sync_ts = time.strftime("%H:%M:%S")

    filtered_df = working_df[
        (working_df["Engagement_Status"].isin(selected_engagement)) &
        (working_df["Geography"].isin(selected_geo)) &
        (working_df["NumOfProducts"].between(product_range[0], product_range[1])) &
        (working_df["Balance"] >= balance_threshold) &
        (working_df["EstimatedSalary"] >= salary_threshold)
    ]

    status_badge = "🟢 LIVE STREAMING" if (sim_enabled or polling_enabled) else "🔵 LIVE FILE WATCH"
    st.title("🏦 European Bank — Live Retention & Engagement Analytics")
    st.caption(
        f"{status_badge} | Source: **{source_name}** | Last Sync: **{sync_ts} IST** | "
        f"Showing **{len(filtered_df):,}** of **{len(working_df):,}** records"
    )

    if filtered_df.empty:
        st.warning("No records match your current filters or balance/salary thresholds.")
        return

    # --- Live KPI Row ---
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Active Records", f"{len(filtered_df):,}")
    k2.metric("Live Churn Rate", f"{filtered_df['Exited'].mean() * 100:.2f}%")
    k3.metric("Engagement Rate", f"{filtered_df['IsActiveMember'].mean() * 100:.1f}%")
    k4.metric("Avg Retention Score", f"{filtered_df['Retention_Score'].mean():.1f} / 100")
    k5.metric("Total Balance", f"€{filtered_df['Balance'].sum() / 1e6:.2f}M")

    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 1. Engagement vs. Churn",
        "📦 2. Product Utilization Impact",
        "🚨 3. High-Value Disengaged Detector",
        "🛡️ 4. Retention Strength Scoring"
    ])

    # --- MODULE 1: Engagement vs Churn Overview ---
    with tab1:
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
                title="Live Customer Volume: Active vs. Inactive",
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
            fig_geo.update_layout(yaxis_title="Churn Rate (%)")
            st.plotly_chart(fig_geo, use_container_width=True)

    # --- MODULE 2: Product Utilization Impact Analysis ---
    with tab2:
        st.subheader("Product Utilization Impact Analysis")
        prod_df = (
            filtered_df.groupby("NumOfProducts")
            .agg(
                Customer_Count=("CustomerId", "count"),
                Churn_Rate=("Exited", lambda x: x.mean() * 100),
                Avg_Balance=("Balance", "mean"),
                Active_Share=("IsActiveMember", lambda x: x.mean() * 100)
            )
            .reset_index()
        )

        p1, p2 = st.columns(2)
        with p1:
            fig_prod_churn = px.bar(
                prod_df,
                x="NumOfProducts",
                y="Churn_Rate",
                text=prod_df["Churn_Rate"].apply(lambda x: f"{x:.1f}%"),
                color="Churn_Rate",
                color_continuous_scale="RdYlGn_r",
                title="Churn Rate (%) by Product Count"
            )
            fig_prod_churn.update_layout(xaxis=dict(tickmode="linear", dtick=1), yaxis_title="Churn Rate (%)")
            st.plotly_chart(fig_prod_churn, use_container_width=True)

        with p2:
            fig_prod_bal = px.box(
                filtered_df,
                x="NumOfProducts",
                y="Balance",
                color="Churn_Status",
                title="Balance Distribution by Product Count",
                color_discrete_map={"Retained": "#1f77b4", "Churned": "#d62728"}
            )
            st.plotly_chart(fig_prod_bal, use_container_width=True)

        st.dataframe(
            prod_df.style.format({
                "Customer_Count": "{:,}",
                "Churn_Rate": "{:.2f}%",
                "Avg_Balance": "€{:,.2f}",
                "Active_Share": "{:.1f}%"
            }),
            use_container_width=True
        )

    # --- MODULE 3: High-Value Disengaged Customer Detector ---
    with tab3:
        st.subheader("High-Value Disengaged Customer Detector")
        hv1, hv2, hv3 = st.columns(3)
        hv_min_bal = hv1.number_input("High-Value Balance Cutoff (€)", min_value=0, value=100000, step=10000, key="hv_bal")
        hv_min_sal = hv2.number_input("High-Value Salary Cutoff (€)", min_value=0, value=100000, step=10000, key="hv_sal")
        inc_churned = hv3.checkbox("Include Churned Accounts", value=False, key="hv_churned")

        disengaged_hv = filtered_df[
            (filtered_df["IsActiveMember"] == 0) &
            ((filtered_df["Balance"] >= hv_min_bal) | (filtered_df["EstimatedSalary"] >= hv_min_sal))
        ]
        if not inc_churned:
            disengaged_hv = disengaged_hv[disengaged_hv["Exited"] == 0]

        m1, m2, m3 = st.columns(3)
        m1.metric("Flagged Customers", f"{len(disengaged_hv):,}")
        m2.metric("Capital at Risk", f"€{disengaged_hv['Balance'].sum():,.2f}")
        m3.metric("Avg Retention Score", f"{disengaged_hv['Retention_Score'].mean() if len(disengaged_hv) else 0:.1f}")

        if not disengaged_hv.empty:
            fig_sc = px.scatter(
                disengaged_hv,
                x="Balance",
                y="EstimatedSalary",
                color="Geography",
                size="NumOfProducts",
                hover_data=["CustomerId", "Surname", "Age", "CreditScore", "Retention_Score"],
                title="High-Value Disengaged Segment (Balance vs. Salary)"
            )
            st.plotly_chart(fig_sc, use_container_width=True)

            cols = [
                "CustomerId", "Surname", "Geography", "Age", "Balance",
                "EstimatedSalary", "NumOfProducts", "CreditScore", "Retention_Score", "Churn_Status"
            ]
            st.dataframe(disengaged_hv[cols].sort_values(by="Balance", ascending=False), use_container_width=True)
            st.download_button(
                "📥 Export Live Outreach Queue (CSV)",
                data=disengaged_hv[cols].to_csv(index=False).encode("utf-8"),
                file_name="live_high_value_disengaged.csv",
                mime="text/csv"
            )
        else:
            st.info("No disengaged high-value customers match these cutoffs.")

    # --- MODULE 4: Retention Strength Scoring Panels ---
    with tab4:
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
                title={"text": "Live Portfolio Retention Strength"},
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


render_live_analytics_body(df, source_label, last_sync, live_sim, auto_refresh)