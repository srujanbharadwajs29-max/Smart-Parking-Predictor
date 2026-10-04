import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title="Analytics - Smart Parking", page_icon="📈", layout="wide")

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #161a24 100%);
        color: #e2e8f0;
    }
    h1, h2, h3, h4 {
        color: #38bdf8 !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("📈 Deep-Dive Parking Analytics")
st.markdown("### Historical occupancy profiles and temporal behavior analysis")

data_path = Path(__file__).resolve().parents[2] / "data" / "processed" / "parking_cleaned.parquet"

if not data_path.exists():
    st.error("Cleaned data not found. Please run raw data ingestion pipeline first.")
else:
    df = pd.read_parquet(data_path)
    df["date_time"] = pd.to_datetime(df["date_time"])
    
    # Feature extraction for analytics
    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.day_name()
    df["is_weekend"] = df["date_time"].dt.dayofweek >= 5
    df["is_weekend_lbl"] = df["is_weekend"].map({True: "Weekend", False: "Weekday"})
    
    # Interactive filtering options in the sidebar
    st.sidebar.subheader("Filter Settings")
    zones = st.sidebar.multiselect("Select Zones", options=list(df["zone"].unique()), default=list(df["zone"].unique()))
    
    # Filter dataset
    filtered_df = df[df["zone"].isin(zones)]
    
    if filtered_df.empty:
        st.warning("No data matches the selected filters.")
    else:
        # Chart 1: Hourly Pattern (Weekday vs Weekend)
        st.subheader("⏰ Occupancy Profiles by Hour of Day")
        hourly_df = filtered_df.groupby(["hour", "is_weekend_lbl"], observed=True)["occupancy_rate_percent"].mean().reset_index()
        fig_hourly = px.line(
            hourly_df,
            x="hour",
            y="occupancy_rate_percent",
            color="is_weekend_lbl",
            labels=dict(hour="Hour of Day", occupancy_rate_percent="Average Occupancy %", is_weekend_lbl="Day Type"),
            title="Hourly Parking Profile (Weekday vs. Weekend)",
            template="plotly_dark",
            line_shape="spline"
        )
        st.plotly_chart(fig_hourly, use_container_width=True)
        
        # Chart 2: Daily Pattern
        st.subheader("📅 Average Occupancy by Day of Week")
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        daily_df = filtered_df.groupby("day_of_week", observed=True)["occupancy_rate_percent"].mean().reindex(day_order).reset_index()
        fig_daily = px.bar(
            daily_df,
            x="day_of_week",
            y="occupancy_rate_percent",
            labels=dict(day_of_week="Day of Week", occupancy_rate_percent="Average Occupancy %"),
            title="Occupancy Profile Across the Week",
            template="plotly_dark",
            color="occupancy_rate_percent",
            color_continuous_scale="Tealgrn"
        )
        st.plotly_chart(fig_daily, use_container_width=True)
        
        # Chart 3: Zone Comparison
        st.subheader("🏢 Zone-to-Zone Demand Comparison")
        zone_df = filtered_df.groupby("zone", observed=True)["occupancy_rate_percent"].mean().reset_index()
        fig_zone = px.pie(
            zone_df,
            names="zone",
            values="occupancy_rate_percent",
            title="Distribution of Average Occupancy by Zone",
            template="plotly_dark",
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        st.plotly_chart(fig_zone, use_container_width=True)
