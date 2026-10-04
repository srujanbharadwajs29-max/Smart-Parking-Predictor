import streamlit as st
import pandas as pd
import sys
from pathlib import Path
import re

# Allow imports from project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.models.recommendation import RecommendationEngine


# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------

st.set_page_config(
    page_title="AI Parking Assistant",
    page_icon="🤖",
    layout="wide"
)


# ---------------------------------------------------------
# PREMIUM DARK THEME
# ---------------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0e1117 0%, #161a24 100%);
    color: #e2e8f0;
}

h1, h2, h3, h4 {
    color: #38bdf8 !important;
}

.assistant-card {
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(56, 189, 248, 0.18);
    border-radius: 16px;
    padding: 25px;
    margin-bottom: 20px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.30);
}

.user-message {
    background: rgba(56, 189, 248, 0.10);
    border-left: 4px solid #38bdf8;
    padding: 15px;
    border-radius: 10px;
    margin: 15px 0;
}

.ai-message {
    background: rgba(16, 185, 129, 0.10);
    border-left: 4px solid #10b981;
    padding: 18px;
    border-radius: 10px;
    margin: 15px 0;
}

.recommendation-card {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(56, 189, 248, 0.20);
    border-radius: 12px;
    padding: 18px;
    margin-top: 12px;
}

.big-number {
    font-size: 2rem;
    font-weight: 800;
    color: #38bdf8;
}

.small-label {
    color: #94a3b8;
    font-size: 0.85rem;
    text-transform: uppercase;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# TITLE
# ---------------------------------------------------------

st.title("🤖 AI Parking Assistant")

st.markdown(
    "### Your intelligent parking companion"
)

st.markdown("""
<div class="assistant-card">

<strong>Ask me anything about parking.</strong>

<br><br>

Examples:

• Where should I park?

• Which parking lot is least crowded?

• Is Mall parking busy?

• Which lot has more available spaces?

• Give me the best parking recommendation.

</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# LOAD RECOMMENDATION ENGINE
# ---------------------------------------------------------

@st.cache_resource
def load_engine():
    return RecommendationEngine()


try:
    engine = load_engine()
    history_df = engine._load_history()

except Exception as e:
    st.error(
        f"Unable to load the parking intelligence engine: {e}"
    )
    st.stop()


# ---------------------------------------------------------
# PARKING DATA
# ---------------------------------------------------------

locations = sorted(
    history_df["parking_id"].dropna().unique().tolist()
)

latest_time = pd.to_datetime(
    history_df["date_time"]
).max()


# ---------------------------------------------------------
# USER INPUT
# ---------------------------------------------------------

st.markdown("## 💬 Ask the Assistant")

question = st.chat_input(
    "Example: Where should I park?"
)


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def get_latest_parking_status():

    df = history_df.copy()

    df["date_time"] = pd.to_datetime(df["date_time"])

    latest = (
        df.sort_values("date_time")
        .groupby("parking_id")
        .tail(1)
    )

    results = []

    for _, row in latest.iterrows():

        total = float(row.get("total_slots", 0))
        occupied = float(row.get("occupied_slots", 0))

        if total > 0:
            occupancy = (occupied / total) * 100
        else:
            occupancy = 0

        available = max(total - occupied, 0)

        results.append({
            "parking_id": row["parking_id"],
            "occupancy": occupancy,
            "available": available,
            "total": total
        })

    return pd.DataFrame(results)


def get_least_crowded():

    df = get_latest_parking_status()

    if df.empty:
        return None

    return df.sort_values(
        ["occupancy", "available"],
        ascending=[True, False]
    ).iloc[0]


def get_most_available():

    df = get_latest_parking_status()

    if df.empty:
        return None

    return df.sort_values(
        "available",
        ascending=False
    ).iloc[0]


def answer_question(question):

    q = question.lower().strip()

    # -----------------------------------------------------
    # LEAST CROWDED
    # -----------------------------------------------------

    if (
        "least crowded" in q
        or "less crowded" in q
        or "least busy" in q
        or "best parking" in q
        or "where should i park" in q
        or "where can i park" in q
    ):

        best = get_least_crowded()

        if best is None:
            return None, "I couldn't find enough parking data."

        return "recommendation", best


    # -----------------------------------------------------
    # MOST AVAILABLE
    # -----------------------------------------------------

    if (
        "more available" in q
        or "most available" in q
        or "maximum space" in q
        or "more space" in q
        or "free space" in q
    ):

        best = get_most_available()

        if best is None:
            return None, "I couldn't find enough parking data."

        return "availability", best


    # -----------------------------------------------------
    # SPECIFIC PARKING LOT
    # -----------------------------------------------------

    for location in locations:

        if location.lower() in q:

            df = get_latest_parking_status()

            row = df[
                df["parking_id"].astype(str).str.lower()
                == location.lower()
            ]

            if not row.empty:

                return "specific", row.iloc[0]


    # -----------------------------------------------------
    # GENERAL PARKING STATUS
    # -----------------------------------------------------

    if (
        "parking status" in q
        or "parking situation" in q
        or "parking condition" in q
        or "parking today" in q
    ):

        return "status", get_latest_parking_status()


    # -----------------------------------------------------
    # HELP
    # -----------------------------------------------------

    if (
        "help" in q
        or "what can you do" in q
        or "what can i ask" in q
    ):

        return "help", None


    return "unknown", None


# ---------------------------------------------------------
# PROCESS QUESTION
# ---------------------------------------------------------

if question:

    st.markdown(
        f"""
        <div class="user-message">
        <strong>👤 You</strong><br><br>
        {question}
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.spinner("🤖 Analyzing parking data..."):

        answer_type, result = answer_question(question)


    # -----------------------------------------------------
    # RECOMMENDATION
    # -----------------------------------------------------

    if answer_type == "recommendation":

        st.markdown(
            """
            <div class="ai-message">
            <strong>🤖 AI Parking Assistant</strong><br><br>
            Based on the latest parking information, I recommend:
            </div>
            """,
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.markdown(
                f"""
                <div class="recommendation-card">
                <div class="small-label">Recommended Parking</div>
                <div class="big-number">
                🅿️ {result["parking_id"]}
                </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:

            st.markdown(
                f"""
                <div class="recommendation-card">
                <div class="small-label">Occupancy</div>
                <div class="big-number">
                {result["occupancy"]:.1f}%
                </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col3:

            st.markdown(
                f"""
                <div class="recommendation-card">
                <div class="small-label">Available Spaces</div>
                <div class="big-number">
                {result["available"]:.0f}
                </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.success(
            f"✅ {result['parking_id']} currently appears to be the least crowded option."
        )


    # -----------------------------------------------------
    # MOST AVAILABLE
    # -----------------------------------------------------

    elif answer_type == "availability":

        st.markdown(
            """
            <div class="ai-message">
            <strong>🤖 AI Parking Assistant</strong><br><br>
            The parking lot with the highest estimated availability is:
            </div>
            """,
            unsafe_allow_html=True
        )

        st.success(
            f"""
            🅿️ **{result["parking_id"]}**

            Available spaces: **{result["available"]:.0f}**

            Occupancy: **{result["occupancy"]:.1f}%**
            """
        )


    # -----------------------------------------------------
    # SPECIFIC PARKING
    # -----------------------------------------------------

    elif answer_type == "specific":

        occupancy = result["occupancy"]

        if occupancy >= 85:

            status = "🔴 Highly Occupied"

        elif occupancy >= 60:

            status = "🟡 Moderately Occupied"

        else:

            status = "🟢 Good Availability"

        st.markdown(
            f"""
            <div class="ai-message">

            <strong>🤖 {result["parking_id"]} Parking Status</strong>

            <br><br>

            Status: <strong>{status}</strong>

            <br><br>

            Occupancy: <strong>{occupancy:.1f}%</strong>

            <br>

            Available spaces: <strong>{result["available"]:.0f}</strong>

            </div>
            """,
            unsafe_allow_html=True
        )


    # -----------------------------------------------------
    # STATUS
    # -----------------------------------------------------

    elif answer_type == "status":

        st.markdown(
            """
            <div class="ai-message">
            <strong>🤖 Current Parking Overview</strong>
            </div>
            """,
            unsafe_allow_html=True
        )

        df = result.copy()

        df["Status"] = df["occupancy"].apply(
            lambda x:
            "🔴 High" if x >= 85
            else "🟡 Medium" if x >= 60
            else "🟢 Low"
        )

        display_df = df[
            [
                "parking_id",
                "occupancy",
                "available",
                "Status"
            ]
        ].copy()

        display_df.columns = [
            "Parking Zone",
            "Occupancy %",
            "Available Spaces",
            "Status"
        ]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )


    # -----------------------------------------------------
    # HELP
    # -----------------------------------------------------

    elif answer_type == "help":

        st.info(
            """
            ### 🤖 You can ask me:

            🅿️ **Where should I park?**

            🚗 **Which parking lot is least crowded?**

            📊 **Which lot has more available spaces?**

            🔴 **Is Mall parking busy?**

            📈 **What is the parking situation?**

            Try asking something naturally!
            """
        )


    # -----------------------------------------------------
    # UNKNOWN QUESTION
    # -----------------------------------------------------

    else:

        st.warning(
            """
            🤔 I didn't understand that question yet.

            Try:

            **"Where should I park?"**

            or

            **"Which parking lot is least crowded?"**
            """
        )


# ---------------------------------------------------------
# QUICK QUESTIONS
# ---------------------------------------------------------

st.markdown("---")

st.markdown("## ⚡ Quick Questions")

col1, col2, col3 = st.columns(3)

with col1:

    if st.button(
        "🅿️ Where should I park?",
        use_container_width=True
    ):
        st.info(
            "Ask the assistant using the chat box above: "
            "**Where should I park?**"
        )

with col2:

    if st.button(
        "📊 Least crowded lot",
        use_container_width=True
    ):
        st.info(
            "Ask: **Which parking lot is least crowded?**"
        )

with col3:

    if st.button(
        "🚗 Parking status",
        use_container_width=True
    ):
        st.info(
            "Ask: **What is the parking situation?**"
        )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <p style="text-align:center; color:#64748b;">
    🤖 AI Parking Assistant • Powered by Smart Parking ML Intelligence
    </p>
    """,
    unsafe_allow_html=True
)