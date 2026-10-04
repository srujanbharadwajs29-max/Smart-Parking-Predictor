import streamlit as st
import pandas as pd
from pathlib import Path

# Page config
st.set_page_config(
    page_title="Smart Parking Availability Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for Premium Dark Mode Theme
st.markdown("""
<style>
    /* Main Background and text color */
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #161a24 100%);
        color: #e2e8f0;
    }
    
    /* Header styling */
    h1, h2, h3 {
        color: #38bdf8 !important;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
    }
    
    /* Custom container cards (Glassmorphism) */
    .glass-card {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        margin-bottom: 20px;
    }
    
    /* Metric label & value styling */
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0ea5e9;
        margin: 5px 0;
    }
    .metric-label {
        font-size: 0.95rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar styling & project metadata
st.sidebar.image("https://img.icons8.com/color/192/000000/parking.png", width=90)
st.sidebar.title("Smart Parking Dashboard")
st.sidebar.markdown("""
---
**Version:** `1.0.0`  
**AI Engines:** `RandomForest`  
**Deployment:** Production Staging  
---
Navigate between modules using the menu above.
""")

# Title & Subtitle
st.title("🚗 Smart Parking Availability & Forecast Engine")
st.markdown("### Predictive Parking Management and Intelligent Rerouting System")

# Overview Section
st.markdown("""
<div class="glass-card">
    <h4>Project Overview</h4>
    <p style="color: #94a3b8; font-size: 1.05rem; line-height: 1.6;">
        Welcome to the <strong>Smart Parking Predictor</strong> platform. This enterprise-grade dashboard integrates historical time-series analytics, 
        machine learning occupancy forecasts, and live rerouting recommendation logic. By leveraging advanced machine learning, the system forecasts 
        congested areas and recommends adjacent lower-demand zones to optimize traffic flow and urban space utility.
    </p>
</div>
""", unsafe_allow_html=True)

# Display Key System Architecture and Metrics
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""<div class="glass-card" style="height: 100%;">
<h4 style="margin-bottom: 20px;">⚡ Platform Architecture Flow</h4>
<div style="background: rgba(15, 23, 42, 0.4); padding: 15px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.05);">
<svg viewBox="0 0 740 280" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">
<defs>
<linearGradient id="nodeGrad" x1="0%" y1="0%" x2="100%" y2="100%">
<stop offset="0%" stop-color="#1e293b" />
<stop offset="100%" stop-color="#0f172a" />
</linearGradient>
<filter id="shadow" x="-5%" y="-5%" width="110%" height="110%">
<feDropShadow dx="0" dy="3" stdDeviation="3" flood-color="#000" flood-opacity="0.5"/>
</filter>
<marker id="arrow" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#38bdf8" />
</marker>
</defs>
<g filter="url(#shadow)">
<rect x="10" y="10" width="190" height="70" rx="8" fill="url(#nodeGrad)" stroke="rgba(56, 189, 248, 0.25)" stroke-width="1"/>
<text x="105" y="40" fill="#e2e8f0" font-family="system-ui, -apple-system, BlinkMacSystemFont, sans-serif" font-size="13" font-weight="600" text-anchor="middle">Raw Usage Logs</text>
<text x="105" y="58" fill="#94a3b8" font-family="system-ui, sans-serif" font-size="11" text-anchor="middle">(data/raw/*.csv)</text>
</g>
<path d="M 200 45 L 225 45" fill="none" stroke="#38bdf8" stroke-width="2" marker-end="url(#arrow)" />
<g filter="url(#shadow)">
<rect x="235" y="10" width="210" height="70" rx="8" fill="url(#nodeGrad)" stroke="rgba(56, 189, 248, 0.25)" stroke-width="1"/>
<text x="340" y="40" fill="#e2e8f0" font-family="system-ui, -apple-system, BlinkMacSystemFont, sans-serif" font-size="13" font-weight="600" text-anchor="middle">Ingestion &amp; Cleaning</text>
<text x="340" y="58" fill="#38bdf8" font-family="system-ui, sans-serif" font-size="11" font-weight="bold" text-anchor="middle">make_dataset.py</text>
</g>
<path d="M 445 45 L 470 45" fill="none" stroke="#38bdf8" stroke-width="2" marker-end="url(#arrow)" />
<g filter="url(#shadow)">
<rect x="480" y="10" width="210" height="70" rx="8" fill="url(#nodeGrad)" stroke="rgba(56, 189, 248, 0.25)" stroke-width="1"/>
<text x="585" y="40" fill="#e2e8f0" font-family="system-ui, -apple-system, BlinkMacSystemFont, sans-serif" font-size="13" font-weight="600" text-anchor="middle">Feature Engineering</text>
<text x="585" y="58" fill="#38bdf8" font-family="system-ui, sans-serif" font-size="11" font-weight="bold" text-anchor="middle">build_features.py</text>
</g>
<path d="M 585 80 L 585 160" fill="none" stroke="#38bdf8" stroke-width="2" marker-end="url(#arrow)" />
<g filter="url(#shadow)">
<rect x="480" y="170" width="210" height="70" rx="8" fill="url(#nodeGrad)" stroke="rgba(56, 189, 248, 0.25)" stroke-width="1"/>
<text x="585" y="200" fill="#e2e8f0" font-family="system-ui, -apple-system, BlinkMacSystemFont, sans-serif" font-size="13" font-weight="600" text-anchor="middle">Model Training &amp; Optuna</text>
<text x="585" y="218" fill="#38bdf8" font-family="system-ui, sans-serif" font-size="11" font-weight="bold" text-anchor="middle">train_model.py</text>
</g>
<path d="M 480 205 L 455 205" fill="none" stroke="#38bdf8" stroke-width="2" marker-end="url(#arrow)" />
<g filter="url(#shadow)">
<rect x="235" y="170" width="210" height="70" rx="8" fill="url(#nodeGrad)" stroke="rgba(56, 189, 248, 0.25)" stroke-width="1"/>
<text x="340" y="200" fill="#e2e8f0" font-family="system-ui, -apple-system, BlinkMacSystemFont, sans-serif" font-size="13" font-weight="600" text-anchor="middle">Serialized Models</text>
<text x="340" y="218" fill="#94a3b8" font-family="system-ui, sans-serif" font-size="11" text-anchor="middle">models/*.joblib</text>
</g>
<path d="M 235 205 L 210 205" fill="none" stroke="#38bdf8" stroke-width="2" marker-end="url(#arrow)" />
<g filter="url(#shadow)">
<rect x="10" y="170" width="190" height="70" rx="8" fill="url(#nodeGrad)" stroke="rgba(56, 189, 248, 0.25)" stroke-width="1"/>
<text x="105" y="200" fill="#e2e8f0" font-family="system-ui, -apple-system, BlinkMacSystemFont, sans-serif" font-size="13" font-weight="600" text-anchor="middle">Streamlit Dashboard</text>
<text x="105" y="218" fill="#38bdf8" font-family="system-ui, sans-serif" font-size="11" font-weight="bold" text-anchor="middle">streamlit_app.py</text>
</g>
</svg>
</div>
<p style="color: #94a3b8; font-size: 0.95rem; margin-top: 15px;">
The pipelines ensure complete leakage safeguards by shifting temporal data before rolling calculations are made, guaranteeing production integrity.
</p>
</div>
""", unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="glass-card" style="height: 100%;">
        <h4>📌 Available Modules</h4>
        <ul style="color: #cbd5e1; font-size: 0.95rem; line-height: 2.0; padding-left: 20px;">
            <li><strong>📊 Overview:</strong> High-level KPIs and interactive spatial zone heatmaps.</li>
            <li><strong>📈 Analytics:</strong> In-depth temporal pattern analyses (hourly, daily, weekend).</li>
            <li><strong>🔮 Predictor:</strong> Interactive occupancy forecast and risk assessor interface.</li>
            <li><strong>🧭 Recommendations:</strong> Alternative smart parking guidance and route recommendation.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: #64748b;'>© 2026 Smart Parking Predictor Inc. All Rights Reserved.</p>", unsafe_allow_html=True)
