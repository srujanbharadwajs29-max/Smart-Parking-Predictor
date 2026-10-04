import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="Overview - Smart Parking", page_icon="📊", layout="wide")

# Custom CSS for dark theme card look
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #161a24 100%);
        color: #e2e8f0;
    }
    h1, h2, h3, h4 {
        color: #38bdf8 !important;
    }
    .kpi-card {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 20px 0 rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(8px);
        text-align: center;
        margin-bottom: 15px;
    }
    .kpi-val {
        font-size: 2rem;
        font-weight: 800;
        color: #0ea5e9;
        margin-top: 5px;
    }
    .kpi-lbl {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)

st.title("📊 Citywide Parking Overview")
st.markdown("### System-wide KPIs & Spatial Occupancy Heatmaps")

# Load Cleaned Data
data_path = Path(__file__).resolve().parents[2] / "data" / "processed" / "parking_cleaned.parquet"

if not data_path.exists():
    st.error("Cleaned data not found. Please run raw data ingestion pipeline first.")
else:
    df = pd.read_parquet(data_path)
    df["date_time"] = pd.to_datetime(df["date_time"])
    
    # Calculate KPIs
    # Since there are multiple records over time, we use the latest timestamp's metrics
    # or general aggregates for the dataset.
    latest_time = df["date_time"].max()
    latest_df = df[df["date_time"] == latest_time]
    
    total_spaces = latest_df["total_slots"].sum()
    
    # Citywide occupancy rate at the latest time
    latest_occupied = latest_df["occupied_slots"].sum()
    citywide_occupancy_pct = (latest_occupied / total_spaces * 100) if total_spaces > 0 else df["occupancy_rate_percent"].mean()
    
    # High demand bottlenecks (> 85% occupancy in latest reading or overall)
    bottleneck_lots = latest_df[latest_df["occupancy_rate_percent"] > 85.0]["parking_id"].tolist()
    n_bottlenecks = len(bottleneck_lots)
    
    # Total revenue collected
    total_revenue = df["parking_fee_collected"].sum()
    
    # Display KPIs in columns
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-lbl">Total Capacity (Latest)</div>
            <div class="kpi-val">{total_spaces:,.0f} Spaces</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-lbl">Citywide Occupancy</div>
            <div class="kpi-val">{citywide_occupancy_pct:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-lbl">Congestion Bottlenecks</div>
            <div class="kpi-val">{n_bottlenecks} Lots (>85%)</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-lbl">Cumulative Revenue</div>
            <div class="kpi-val">${total_revenue:,.2f}</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    
    # Heatmap setup: Zone vs Hour of day average occupancy
    df["hour"] = df["date_time"].dt.hour
    heatmap_df = df.groupby(["zone", "hour"], observed=True)["occupancy_rate_percent"].mean().reset_index()
    heatmap_pivot = heatmap_df.pivot(index="zone", columns="hour", values="occupancy_rate_percent")
    
    st.subheader("🗺️ Zone-Level Hourly Occupancy Heatmap")
    
    # Plotly Heatmap
    fig = px.imshow(
        heatmap_pivot,
        labels=dict(x="Hour of Day", y="Parking Zone", color="Avg Occupancy %"),
        x=list(range(24)),
        y=heatmap_pivot.index,
        color_continuous_scale="Viridis",
        aspect="auto"
    )
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='#cbd5e1',
        margin=dict(l=10, r=10, t=10, b=10)
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed Zone breakdown
    st.markdown("### 🏢 Parking Zone Summaries")
    zone_summary = df.groupby("zone", observed=True).agg(
        avg_occupancy=("occupancy_rate_percent", "mean"),
        max_occupancy=("occupancy_rate_percent", "max"),
        total_revenue=("parking_fee_collected", "sum"),
        avg_duration=("avg_parking_duration_minutes", "mean")
    ).reset_index()
    
    # Format zone summary columns
    zone_summary["avg_occupancy"] = zone_summary["avg_occupancy"].round(2).astype(str) + "%"
    zone_summary["max_occupancy"] = zone_summary["max_occupancy"].round(2).astype(str) + "%"
    zone_summary["total_revenue"] = "$" + zone_summary["total_revenue"].round(2).astype(str)
    zone_summary["avg_duration"] = zone_summary["avg_duration"].round(1).astype(str) + " min"
    
    st.dataframe(zone_summary, use_container_width=True, hide_index=True)
