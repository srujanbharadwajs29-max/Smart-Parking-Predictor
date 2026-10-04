import streamlit as st
import sqlite3
from pathlib import Path

# ==================================================
# DATABASE
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "database" / "parking.db"


def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Admin Control Panel",
    page_icon="👨‍💼",
    layout="wide"
)


# ==================================================
# SESSION STATE
# ==================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user_role" not in st.session_state:
    st.session_state.user_role = None

if "user_name" not in st.session_state:
    st.session_state.user_name = None


# ==================================================
# ADMIN ACCESS CHECK
# ==================================================

if not st.session_state.logged_in:
    st.warning("🔐 Please login first.")
    st.info("Go to the 🔐 Login page and login.")
    st.stop()

if st.session_state.user_role != "admin":
    st.error("🚫 Access Denied")
    st.warning("This page is available only to administrators.")
    st.stop()


# ==================================================
# HEADER
# ==================================================

st.title("👨‍💼 Admin Control Panel")
st.caption(
    f"Welcome, {st.session_state.user_name}! "
    "Manage the Smart Parking System."
)

st.divider()


# ==================================================
# GET DATA
# ==================================================

connection = get_connection()

slots = connection.execute(
    """
    SELECT
        slot_id,
        slot_number,
        zone,
        status
    FROM parking_slots
    ORDER BY zone, slot_number
    """
).fetchall()

users = connection.execute(
    """
    SELECT COUNT(*) AS total
    FROM users
    """
).fetchone()["total"]

reservations = connection.execute(
    """
    SELECT COUNT(*) AS total
    FROM reservations
    """
).fetchone()["total"]

confirmed_reservations = connection.execute(
    """
    SELECT COUNT(*) AS total
    FROM reservations
    WHERE status = 'confirmed'
    """
).fetchone()["total"]

connection.close()


# ==================================================
# STATISTICS
# ==================================================

total_slots = len(slots)

available = sum(
    1 for slot in slots
    if slot["status"] == "available"
)

reserved = sum(
    1 for slot in slots
    if slot["status"] == "reserved"
)

occupied = sum(
    1 for slot in slots
    if slot["status"] == "occupied"
)

maintenance = sum(
    1 for slot in slots
    if slot["status"] == "maintenance"
)


col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric(
        "Total Slots",
        total_slots
    )

with col2:
    st.metric(
        "🟢 Available",
        available
    )

with col3:
    st.metric(
        "🟡 Reserved",
        reserved
    )

with col4:
    st.metric(
        "🔴 Occupied",
        occupied
    )

with col5:
    st.metric(
        "⚫ Maintenance",
        maintenance
    )


st.divider()


# ==================================================
# SYSTEM STATISTICS
# ==================================================

st.subheader("📊 System Statistics")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "👥 Registered Users",
        users
    )

with col2:
    st.metric(
        "📋 Total Reservations",
        reservations
    )

with col3:
    st.metric(
        "🟡 Active Reservations",
        confirmed_reservations
    )


st.divider()


# ==================================================
# SLOT MANAGEMENT
# ==================================================

st.header("🅿️ Parking Slot Management")

st.info(
    "Administrators can manually change the current status "
    "of any parking slot."
)


# ==================================================
# FILTER
# ==================================================

col1, col2 = st.columns(2)

with col1:
    selected_zone = st.selectbox(
        "🏢 Select Zone",
        ["All Zones", "A", "B", "C", "D"]
    )

with col2:
    selected_status = st.selectbox(
        "🔎 Filter by Status",
        [
            "All Status",
            "available",
            "reserved",
            "occupied",
            "maintenance"
        ]
    )


# ==================================================
# FILTER SLOTS
# ==================================================

filtered_slots = slots

if selected_zone != "All Zones":
    filtered_slots = [
        slot for slot in filtered_slots
        if slot["zone"] == selected_zone
    ]

if selected_status != "All Status":
    filtered_slots = [
        slot for slot in filtered_slots
        if slot["status"] == selected_status
    ]


st.write(
    f"Showing **{len(filtered_slots)}** parking slots."
)


# ==================================================
# SLOT TABLE
# ==================================================

for slot in filtered_slots:

    slot_id = slot["slot_id"]
    slot_number = slot["slot_number"]
    zone = slot["zone"]
    current_status = slot["status"]

    if current_status == "available":
        icon = "🟢"
    elif current_status == "reserved":
        icon = "🟡"
    elif current_status == "occupied":
        icon = "🔴"
    else:
        icon = "⚫"

    with st.container(border=True):

        col1, col2, col3, col4 = st.columns(
            [1.5, 1.5, 2, 1.5]
        )

        with col1:
            st.subheader(
                f"{icon} {slot_number}"
            )

        with col2:
            st.write(
                f"**Zone:** {zone}"
            )

        with col3:
            new_status = st.selectbox(
                "Current Status",
                [
                    "available",
                    "reserved",
                    "occupied",
                    "maintenance"
                ],
                index=[
                    "available",
                    "reserved",
                    "occupied",
                    "maintenance"
                ].index(current_status),
                key=f"status_{slot_id}"
            )

        with col4:

            if st.button(
                "💾 Update",
                key=f"update_{slot_id}",
                use_container_width=True
            ):

                connection = get_connection()

                connection.execute(
                    """
                    UPDATE parking_slots
                    SET status = ?
                    WHERE slot_id = ?
                    """,
                    (
                        new_status,
                        slot_id
                    )
                )

                connection.commit()
                connection.close()

                st.success(
                    f"Slot {slot_number} updated!"
                )

                st.rerun()


st.divider()


# ==================================================
# RESERVATION MANAGEMENT
# ==================================================

st.header("📋 Reservation Management")

connection = get_connection()

all_reservations = connection.execute(
    """
    SELECT
        reservations.reservation_id,
        reservations.reservation_date,
        reservations.start_time,
        reservations.end_time,
        reservations.vehicle_number,
        reservations.status,
        users.name AS user_name,
        users.email AS user_email,
        parking_slots.slot_number,
        parking_slots.zone
    FROM reservations
    JOIN users
        ON reservations.user_id = users.user_id
    JOIN parking_slots
        ON reservations.slot_id = parking_slots.slot_id
    ORDER BY
        reservations.reservation_date DESC,
        reservations.start_time DESC
    """
).fetchall()

connection.close()


if not all_reservations:

    st.info("📭 No reservations found.")

else:

    st.write(
        f"Total reservations: **{len(all_reservations)}**"
    )

    for reservation in all_reservations:

        reservation_id = reservation["reservation_id"]

        if reservation["status"] == "confirmed":
            status_icon = "🟡"
        elif reservation["status"] == "cancelled":
            status_icon = "❌"
        else:
            status_icon = "⚪"

        with st.container(border=True):

            col1, col2, col3 = st.columns(
                [1.5, 4, 1.5]
            )

            with col1:
                st.subheader(
                    f"🅿️ {reservation['slot_number']}"
                )
                st.caption(
                    f"Zone {reservation['zone']}"
                )

            with col2:

                st.write(
                    f"👤 **User:** "
                    f"{reservation['user_name']}"
                )

                st.write(
                    f"📧 **Email:** "
                    f"{reservation['user_email']}"
                )

                st.write(
                    f"📅 **Date:** "
                    f"{reservation['reservation_date']}"
                )

                st.write(
                    f"🕐 **Time:** "
                    f"{reservation['start_time']} - "
                    f"{reservation['end_time']}"
                )

                st.write(
                    f"🚗 **Vehicle:** "
                    f"{reservation['vehicle_number']}"
                )

                st.write(
                    f"{status_icon} **"
                    f"{reservation['status'].upper()}**"
                )

            with col3:

                if reservation["status"] == "confirmed":

                    if st.button(
                        "❌ Cancel",
                        key=f"admin_cancel_{reservation_id}",
                        use_container_width=True
                    ):

                        connection = get_connection()

                        reservation_data = connection.execute(
                            """
                            SELECT slot_id
                            FROM reservations
                            WHERE reservation_id = ?
                            """,
                            (reservation_id,)
                        ).fetchone()

                        if reservation_data:

                            connection.execute(
                                """
                                UPDATE reservations
                                SET status = 'cancelled'
                                WHERE reservation_id = ?
                                """,
                                (reservation_id,)
                            )

                            connection.execute(
                                """
                                UPDATE parking_slots
                                SET status = 'available'
                                WHERE slot_id = ?
                                """,
                                (
                                    reservation_data["slot_id"],
                                )
                            )

                            connection.commit()

                        connection.close()

                        st.success(
                            "Reservation cancelled."
                        )

                        st.rerun()


st.divider()


# ==================================================
# REFRESH
# ==================================================

if st.button(
    "🔄 Refresh Admin Panel",
    use_container_width=True
):
    st.rerun()