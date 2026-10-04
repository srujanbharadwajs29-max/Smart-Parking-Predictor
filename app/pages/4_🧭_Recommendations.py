import streamlit as st
import pandas as pd
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.models.recommendation import RecommendationEngine

st.set_page_config(page_title="Rerouting Guidance - Smart Parking", page_icon="🧭", layout="wide")

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #161a24 100%);
        color: #e2e8f0;
    }
    h1, h2, h3, h4 {
        color: #38bdf8 !important;
    }
    .status-card {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 20px 0 rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(8px);
        margin-bottom: 20px;
    }
    .rec-card {
        background: rgba(15, 23, 42, 0.4);
        border: 1px solid rgba(56, 189, 248, 0.15);
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 15px;
        transition: transform 0.2s ease-in-out;
    }
    .rec-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.4);
    }
</style>
""", unsafe_allow_html=True)

st.title("🧭 Smart Parking Rerouting Guidance")
st.markdown("### Intelligent parking search and predictive rerouting recommendations")

# Load Recommendation Engine
@st.cache_resource
def load_recommendation_engine():
    # Instantiate RecommendationEngine which internally loads history & predictor
    return RecommendationEngine()

try:
    engine = load_recommendation_engine()
except Exception as e:
    st.error(f"Error initializing recommendation engine: {e}. Make sure training has completed.")
    st.stop()

# Form Inputs
st.markdown("### 🔍 Rerouting Query")

# Get list of unique parking locations (mapped to Mall, Hospital, etc.)
history_df = engine._load_history()
locations = list(history_df["parking_id"].unique())

col1, col2 = st.columns(2)

with col1:
    intended_lot = st.selectbox("Intended Parking Lot", options=locations, index=locations.index("Mall") if "Mall" in locations else 0)

with col2:
    # Sort timestamps in descending order so latest times appear first
    unique_times = sorted(history_df["date_time"].unique(), reverse=True)
    time_options = [t.strftime("%Y-%m-%d %H:%M:%S") for t in pd.to_datetime(unique_times)]
    target_time_str = st.selectbox("Forecast Target Time", options=time_options)

if st.button("🧭 Get Rerouting Guidance", type="primary", use_container_width=True):
    try:
        target_timestamp = pd.Timestamp(target_time_str)
    except Exception:
        st.error("Invalid datetime format. Please use: YYYY-MM-DD HH:MM:SS")
        st.stop()
        
    # Get recommendation result
    with st.spinner("Analyzing parking demands and alternate locations..."):
        try:
            res = engine.recommend_parking(
                current_parking_id=intended_lot,
                target_time=target_timestamp
            )
            res_dict = res.as_dict()
        except Exception as e:
            st.error(f"Failed to generate recommendations: {e}")
            st.stop()
            
    st.markdown("---")
    st.markdown("### 📊 Rerouting Decision Summary")
    
    # Intended Lot Status Card
    primary_occ = res_dict["current_predicted_occupancy"]
    needs_reroute = res_dict["needs_recommendation"]
    
    if needs_reroute:
        status_color = "#ef4444" # red
        status_text = f"CONGESTED ({primary_occ:.1f}% occupied) — Rerouting Required!"
    else:
        status_color = "#10b981" # green
        status_text = f"AVAILABLE ({primary_occ:.1f}% occupied) — No rerouting needed."
        
    st.markdown(f"""
    <div class="status-card">
        <h4>Status for Intended Lot: <span style="color: #38bdf8;">{intended_lot}</span></h4>
        <p style="color: #94a3b8; font-size: 1.0rem; margin-bottom: 5px;">Forecast Occupancy at {target_time_str}:</p>
        <div style="font-size: 2.2rem; font-weight: 800; color: {status_color};">{primary_occ:.1f}%</div>
        <p style="font-size: 1.1rem; font-weight: 600; margin-top: 10px; color: {status_color};">{status_text}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Recommendations Card
    st.markdown("### 🛣️ Recommended Alternatives")
    
    recs = res_dict["recommendations"]
    
    if not recs:
        if needs_reroute:
            st.warning("All alternative lots in the area are also congested. No recommendations available.")
        else:
            st.info("Primary lot is clear. Alternate suggestions are omitted.")
    else:
        st.markdown(f"Found **{len(recs)}** recommended alternative(s) below:")
        
        for idx, rec in enumerate(recs):
            rec_id = rec["parking_id"]
            rec_occ = rec["expected_occupancy_rate"]
            slots = rec["available_slots"]
            conf = rec["confidence_score"]
            match_type = "Same Zone" if rec["match_type"] == "same_zone" else "Adjacent Zone"
            
            st.markdown(f"""
            <div class="rec-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <h5 style="margin: 0; color: #38bdf8; font-size: 1.2rem;">Option #{idx + 1}: {rec_id}</h5>
                    <span style="background-color: rgba(56, 189, 248, 0.15); color: #38bdf8; padding: 3px 8px; border-radius: 4px; font-size: 0.8rem; font-weight: 600;">{match_type}</span>
                </div>
                <div style="margin-top: 10px; display: grid; grid-template-columns: repeat(3, 1fr); gap: 15px;">
                    <div>
                        <div style="font-size: 0.8rem; color: #64748b; text-transform: uppercase;">Expected Occupancy</div>
                        <div style="font-size: 1.3rem; font-weight: 700; color: #10b981;">{rec_occ:.1f}%</div>
                    </div>
                    <div>
                        <div style="font-size: 0.8rem; color: #64748b; text-transform: uppercase;">Est. Free Slots</div>
                        <div style="font-size: 1.3rem; font-weight: 700; color: #e2e8f0;">{slots:.0f} spaces</div>
                    </div>
                    <div>
                        <div style="font-size: 0.8rem; color: #64748b; text-transform: uppercase;">Confidence Score</div>
                        <div style="font-size: 1.3rem; font-weight: 700; color: #f59e0b;">{conf:.2f}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
