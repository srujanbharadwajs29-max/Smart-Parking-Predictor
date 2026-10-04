import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.models.predict_model import ParkingPredictor

st.set_page_config(page_title="Predictor - Smart Parking", page_icon="🔮", layout="wide")

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #161a24 100%);
        color: #e2e8f0;
    }
    h1, h2, h3, h4 {
        color: #38bdf8 !important;
    }
    .result-card {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 25px;
        box-shadow: 0 4px 30px 0 rgba(0, 0, 0, 0.35);
        backdrop-filter: blur(8px);
        margin-top: 10px;
    }
    .risk-badge {
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 800;
        font-size: 1.1rem;
        display: inline-block;
        margin-top: 10px;
    }
    .risk-low {
        background-color: rgba(16, 185, 129, 0.2);
        color: #10b981;
        border: 1px solid #10b981;
    }
    .risk-medium {
        background-color: rgba(245, 158, 11, 0.2);
        color: #f59e0b;
        border: 1px solid #f59e0b;
    }
    .risk-high {
        background-color: rgba(239, 68, 68, 0.2);
        color: #ef4444;
        border: 1px solid #ef4444;
    }
</style>
""", unsafe_allow_html=True)

st.title("🔮 Parking Occupancy Forecast Engine")
st.markdown("### Predict future occupancy and assess local congestion risks")

# Load Predictor
@st.cache_resource
def load_predictor():
    return ParkingPredictor()

try:
    predictor = load_predictor()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}. Make sure training has run.")
    st.stop()

# Load data to pre-populate features
data_path = Path(__file__).resolve().parents[2] / "data" / "processed" / "parking_features.parquet"

if not data_path.exists():
    st.warning("Feature dataset not found. Please run build_features.py first.")
    st.stop()

df_features = pd.read_parquet(data_path)
df_features["date_time"] = pd.to_datetime(df_features["date_time"])

# Setup Input Controls
st.markdown("### 🎛️ Input Parameter Configuration")

col_left, col_right = st.columns([1, 1])

# We let the user pre-fill features by selecting a sample row from history
st.sidebar.subheader("Presets")
use_preset = st.sidebar.checkbox("Pre-populate from Historical Records", value=True)

if use_preset:
    sample_zones = list(df_features["parking_id"].unique())
    selected_zone = st.sidebar.selectbox("Select historical lot/zone", options=sample_zones)
    
    zone_history = df_features[df_features["parking_id"] == selected_zone].sort_values("date_time", ascending=False)
    sample_times = zone_history["date_time"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
    
    selected_time = st.sidebar.selectbox("Select historical snapshot", options=sample_times)
    
    # Extract the historical features row
    preset_row = zone_history[zone_history["date_time"] == pd.Timestamp(selected_time)].iloc[0]
else:
    preset_row = None

with col_left:
    st.markdown("#### 📍 General Parameters")
    zone_val = st.selectbox(
        "Parking Zone", 
        options=["Mall", "Hospital", "Office", "Residential", "Commercial"],
        index=["Mall", "Hospital", "Office", "Residential", "Commercial"].index(preset_row["parking_id"]) if preset_row is not None else 0
    )
    
    total_slots = st.number_input(
        "Total Lot Capacity (Slots)", 
        min_value=10, 
        max_value=1000, 
        value=int(preset_row["total_slots"]) if preset_row is not None else 100
    )
    
    avg_duration = st.number_input(
        "Average Duration (minutes)", 
        min_value=5.0, 
        max_value=300.0, 
        value=float(preset_row["avg_parking_duration_minutes"]) if preset_row is not None else 60.0
    )
    
    entry_count = st.slider(
        "Entry Count (Hourly)", 
        0, 100, 
        int(preset_row["entry_count"]) if preset_row is not None else 15
    )
    
    exit_count = st.slider(
        "Exit Count (Hourly)", 
        0, 100, 
        int(preset_row["exit_count"]) if preset_row is not None else 12
    )

with col_right:
    st.markdown("#### ⏳ Lag & Rolling Statistics (Time-Series Features)")
    
    lag_1h = st.slider(
        "1-Hour Lag Occupancy %", 
        0.0, 100.0, 
        float(preset_row["lag_1h_occupancy"]) if preset_row is not None else 50.0
    )
    
    lag_2h = st.slider(
        "2-Hour Lag Occupancy %", 
        0.0, 100.0, 
        float(preset_row["lag_2h_occupancy"]) if preset_row is not None else 45.0
    )
    
    lag_24h = st.slider(
        "24-Hour Lag Occupancy %", 
        0.0, 100.0, 
        float(preset_row["lag_24h_occupancy"]) if preset_row is not None else 48.0
    )
    
    rolling_mean_24h = st.slider(
        "24-Hour Rolling Mean Occupancy %", 
        0.0, 100.0, 
        float(preset_row["rolling_mean_24h"]) if preset_row is not None else 50.0
    )
    
    rolling_std_3h = st.slider(
        "3-Hour Rolling Std Occupancy %", 
        0.0, 20.0, 
        float(preset_row["rolling_std_3h"]) if preset_row is not None else 2.5
    )

# When clicked, calculate forecast
if st.button("🔮 Generate Occupancy Forecast", type="primary", use_container_width=True):
    # Assemble feature dictionary
    input_features = {
        "total_slots": total_slots,
        "avg_parking_duration_minutes": avg_duration,
        "entry_count": entry_count,
        "exit_count": exit_count,
        "parking_fee_collected": entry_count * 5.0,  # approximate revenue
        "hour": 12,
        "day_of_week": 2,
        "day_of_month": 15,
        "month": 4,
        "quarter": 2,
        "is_weekend": 0,
        "is_month_start": 0,
        "is_month_end": 0,
        "hour_sin": np.sin(2 * np.pi * 12 / 24),
        "hour_cos": np.cos(2 * np.pi * 12 / 24),
        "day_of_week_sin": np.sin(2 * np.pi * 2 / 7),
        "day_of_week_cos": np.cos(2 * np.pi * 2 / 7),
        "month_sin": np.sin(2 * np.pi * 3 / 12),
        "month_cos": np.cos(2 * np.pi * 3 / 12),
        "is_rush_hour": 0,
        "is_morning": 0,
        "is_evening": 0,
        "is_business_hour": 1,
        "net_flow": entry_count - exit_count,
        "turnover_ratio": (entry_count + exit_count) / total_slots,
        "revenue_per_entry": 5.0,
        "lag_1h_occupancy": lag_1h,
        "lag_2h_occupancy": lag_2h,
        "lag_24h_occupancy": lag_24h,
        "lag_168h_occupancy": lag_24h, # fallback
        "rolling_mean_3h": (lag_1h + lag_2h) / 2.0,
        "rolling_std_3h": rolling_std_3h,
        "rolling_mean_24h": rolling_mean_24h,
        "rolling_max_24h": max(lag_1h, lag_24h, rolling_mean_24h),
        "rolling_min_24h": min(lag_1h, lag_24h, rolling_mean_24h),
        "rolling_range_24h": max(lag_1h, lag_24h, rolling_mean_24h) - min(lag_1h, lag_24h, rolling_mean_24h),
        "ema_6h": lag_1h,
        "ema_24h": rolling_mean_24h,
        "zone": zone_val
    }
    
    input_df = pd.DataFrame([input_features])
    
    # Map zone name to encoded value
    if predictor.zone_encoder is not None:
        input_df["zone_encoded"] = (
            predictor.zone_encoder.transform([zone_val])[0]
            if zone_val in predictor.zone_encoder.classes_
            else -1
        )
    else:
        input_df["zone_encoded"] = 0
        
    # Get predictions
    forecast_df = predictor.predict_from_features(input_df)
    
    predicted_occupancy = float(forecast_df["predicted_occupancy_percent"].iloc[0])
    predicted_class = str(forecast_df["predicted_class"].iloc[0])
    
    # Determine risk category
    if predicted_occupancy <= 40.0:
        risk_class = "risk-low"
        risk_text = "LOW DEMAND (Plenty of space)"
    elif predicted_occupancy <= 70.0:
        risk_class = "risk-medium"
        risk_text = "MEDIUM DEMAND (Normal occupancy)"
    else:
        risk_class = "risk-high"
        risk_text = "HIGH CONGESTION (Rerouting recommended)"
        
    st.markdown("---")
    st.markdown("### 📊 Forecast Results Summary")
    
    res_col1, res_col2 = st.columns([1, 1])
    
    with res_col1:
        st.markdown(f"""
        <div class="result-card">
            <h4>Prediction Summary</h4>
            <p style="color: #94a3b8; font-size: 1.0rem; margin-bottom: 5px;">Occupancy Rate Forecast</p>
            <div style="font-size: 2.8rem; font-weight: 800; color: #38bdf8;">{predicted_occupancy:.1f}%</div>
            <p style="color: #94a3b8; font-size: 1.0rem; margin-top: 15px; margin-bottom: 5px;">Availability Classification</p>
            <span class="risk-badge {risk_class}">{risk_text}</span>
            <p style="color: #64748b; font-size: 0.9rem; margin-top: 20px;">
                *Estimates indicate approximately <strong>{int(total_slots * (1 - predicted_occupancy/100))}</strong> out of <strong>{total_slots}</strong> slots are available.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
    with res_col2:
        # Gauge chart using Plotly
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = predicted_occupancy,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Predicted Occupancy Rate %", 'font': {'size': 20, 'color': '#cbd5e1'}},
            gauge = {
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
                'bar': {'color': "#0ea5e9"},
                'bgcolor': "rgba(30, 41, 59, 0.45)",
                'borderwidth': 2,
                'bordercolor': "#475569",
                'steps': [
                    {'range': [0, 40], 'color': 'rgba(16, 185, 129, 0.15)'},
                    {'range': [40, 70], 'color': 'rgba(245, 158, 11, 0.15)'},
                    {'range': [70, 100], 'color': 'rgba(239, 68, 68, 0.15)'}
                ],
                'threshold': {
                    'line': {'color': "#ef4444", 'width': 4},
                    'thickness': 0.75,
                    'value': 85
                }
            }
        ))
        
        fig_gauge.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': "#cbd5e1", 'family': "sans-serif"},
            margin=dict(l=20, r=20, t=50, b=20),
            height=280
        )
        
        st.plotly_chart(fig_gauge, use_container_width=True)
