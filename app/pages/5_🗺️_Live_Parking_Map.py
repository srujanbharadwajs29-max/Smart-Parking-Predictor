import streamlit as st
import pandas as pd
import pydeck as pdk
from pathlib import Path


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Smart Parking Map",
    page_icon="🗺️",
    layout="wide"
)


# =========================================================
# PROJECT PATH
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "parking_features.parquet"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #0b0f17 0%,
        #111827 100%
    );
}

.map-title {
    font-size: 42px;
    font-weight: 800;
    color: #38bdf8;
}

.map-subtitle {
    font-size: 18px;
    color: #94a3b8;
}

.info-card {
    background: rgba(30, 41, 59, 0.65);
    border-radius: 15px;
    padding: 20px;
    border: 1px solid rgba(56,189,248,0.15);
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# TITLE
# =========================================================

st.markdown(
    '<div class="map-title">🗺️ Smart Parking Map</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="map-subtitle">'
    'Real-time parking occupancy and availability overview'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    df = pd.read_parquet(DATA_PATH)

    df["date_time"] = pd.to_datetime(
        df["date_time"]
    )

    return df


try:

    df = load_data()

except Exception as e:

    st.error(
        f"Unable to load parking data: {e}"
    )

    st.stop()


# =========================================================
# GET LATEST RECORD FOR EACH PARKING ZONE
# =========================================================

latest = (
    df.sort_values("date_time")
      .groupby("parking_id")
      .tail(1)
      .copy()
)


# =========================================================
# CALCULATE OCCUPANCY
# =========================================================

latest["total_slots"] = pd.to_numeric(
    latest["total_slots"],
    errors="coerce"
)

latest["occupied_slots"] = pd.to_numeric(
    latest["occupied_slots"],
    errors="coerce"
)

latest["available_slots"] = (
    latest["total_slots"]
    - latest["occupied_slots"]
)

latest["available_slots"] = (
    latest["available_slots"]
    .clip(lower=0)
)

latest["occupancy_percent"] = (
    latest["occupied_slots"]
    / latest["total_slots"]
    * 100
)

latest["occupancy_percent"] = (
    latest["occupancy_percent"]
    .clip(0, 100)
)


# =========================================================
# PARKING LOCATION COORDINATES
# =========================================================
#
# IMPORTANT:
# Replace these coordinates with the REAL coordinates
# of your parking zones.
#
# These are demonstration coordinates.
# =========================================================

PARKING_LOCATIONS = {

    "Commercial": {
        "lat": 12.3051,
        "lon": 76.6551
    },

    "Hospital": {
        "lat": 12.3105,
        "lon": 76.6505
    },

    "Mall": {
        "lat": 12.2975,
        "lon": 76.6435
    },

    "Residential": {
        "lat": 12.3140,
        "lon": 76.6650
    }

}


# =========================================================
# ADD COORDINATES
# =========================================================

latest["latitude"] = latest["parking_id"].map(
    lambda x: PARKING_LOCATIONS.get(
        str(x),
        {}
    ).get("lat")
)

latest["longitude"] = latest["parking_id"].map(
    lambda x: PARKING_LOCATIONS.get(
        str(x),
        {}
    ).get("lon")
)


# Remove locations that don't have coordinates

map_data = latest.dropna(
    subset=["latitude", "longitude"]
).copy()


# =========================================================
# DETERMINE PARKING STATUS
# =========================================================

def get_status(occupancy):

    if occupancy >= 85:
        return "Critical"

    elif occupancy >= 70:
        return "High"

    elif occupancy >= 50:
        return "Moderate"

    else:
        return "Available"


def get_color(occupancy):

    if occupancy >= 85:
        return [239, 68, 68, 220]       # Red

    elif occupancy >= 70:
        return [249, 115, 22, 220]      # Orange

    elif occupancy >= 50:
        return [234, 179, 8, 220]       # Yellow

    else:
        return [34, 197, 94, 220]       # Green


map_data["status"] = map_data[
    "occupancy_percent"
].apply(get_status)

map_data["color"] = map_data[
    "occupancy_percent"
].apply(get_color)


# =========================================================
# KPI CARDS
# =========================================================

total_capacity = int(
    map_data["total_slots"].sum()
)

total_occupied = int(
    map_data["occupied_slots"].sum()
)

total_available = max(
    total_capacity - total_occupied,
    0
)

if total_capacity > 0:

    citywide_occupancy = (
        total_occupied
        / total_capacity
        * 100
    )

else:

    citywide_occupancy = 0


critical_count = int(
    (map_data["occupancy_percent"] >= 85).sum()
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "🅿️ Total Spaces",
        total_capacity
    )


with col2:

    st.metric(
        "🟢 Available",
        total_available
    )


with col3:

    st.metric(
        "📊 Occupancy",
        f"{citywide_occupancy:.1f}%"
    )


with col4:

    st.metric(
        "🚨 Critical Zones",
        critical_count
    )


st.write("")


# =========================================================
# MAP
# =========================================================

st.markdown("## 📍 Live Parking Zones")


# Center map around the available parking locations

if len(map_data) > 0:

    center_lat = map_data["latitude"].mean()
    center_lon = map_data["longitude"].mean()

else:

    center_lat = 12.3051
    center_lon = 76.6551


# =========================================================
# MAP LAYER
# =========================================================

layer = pdk.Layer(

    "ScatterplotLayer",

    data=map_data,

    get_position=[
        "longitude",
        "latitude"
    ],

    get_fill_color="color",

    get_radius=120,

    radius_min_pixels=10,

    radius_max_pixels=35,

    pickable=True,

    auto_highlight=True,

)


# =========================================================
# TOOLTIP
# =========================================================

tooltip = {

    "html": """
    <div style="
        background:#111827;
        padding:12px;
        border-radius:10px;
        color:white;
    ">

    <b style="font-size:18px;">
    🅿️ {parking_id}
    </b>

    <br><br>

    <b>Occupancy:</b>
    {occupancy_percent}%

    <br>

    <b>Available:</b>
    {available_slots}

    <br>

    <b>Total:</b>
    {total_slots}

    <br>

    <b>Status:</b>
    {status}

    </div>
    """,

    "style": {
        "backgroundColor": "#111827",
        "color": "white"
    }
}


# =========================================================
# DECK
# =========================================================

deck = pdk.Deck(

    layers=[layer],

    initial_view_state=pdk.ViewState(

        latitude=center_lat,

        longitude=center_lon,

        zoom=12,

        pitch=40

    ),

    tooltip=tooltip,

    map_style="light"

)


# =========================================================
# DISPLAY MAP
# =========================================================

st.pydeck_chart(
    deck,
    use_container_width=True
)


# =========================================================
# LEGEND
# =========================================================

st.markdown("### 🎨 Parking Status")

legend1, legend2, legend3, legend4 = st.columns(4)


with legend1:

    st.success(
        "🟢 Available\n\n< 50%"
    )


with legend2:

    st.warning(
        "🟡 Moderate\n\n50–69%"
    )


with legend3:

    st.info(
        "🟠 High\n\n70–84%"
    )


with legend4:

    st.error(
        "🔴 Critical\n\n≥ 85%"
    )


# =========================================================
# PARKING TABLE
# =========================================================

st.markdown("## 📊 Parking Zone Details")


display_df = map_data[
    [
        "parking_id",
        "total_slots",
        "occupied_slots",
        "available_slots",
        "occupancy_percent",
        "status"
    ]
].copy()


display_df.columns = [

    "Parking Zone",

    "Total Spaces",

    "Occupied",

    "Available",

    "Occupancy %",

    "Status"

]


display_df["Occupancy %"] = (
    display_df["Occupancy %"]
    .round(1)
)


st.dataframe(

    display_df,

    use_container_width=True,

    hide_index=True

)