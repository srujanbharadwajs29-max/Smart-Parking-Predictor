import streamlit as st
import sqlite3
from pathlib import Path
from datetime import datetime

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
    page_title="My Bookings",
    page_icon="📋",
    layout="wide"
)


# ==================================================
# LOGIN CHECK
# ==================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "user_name" not in st.session_state:
    st.session_state.user_name = None


if not st.session_state.logged_in:

    st.warning(
        "🔐 Please login to view your bookings."
    )

    st.info(
        "Go to the 🔐 Login page from the sidebar."
    )

    st.stop()


# ==================================================
# HEADER
# ==================================================

st.title("📋 My Bookings")

st.caption(
    f"Parking reservations for {st.session_state.user_name}"
)


# ==================================================
# GET USER BOOKINGS
# ==================================================

connection = get_connection()

bookings = connection.execute(
    """
    SELECT
        reservations.reservation_id,
        reservations.reservation_date,
        reservations.start_time,
        reservations.end_time,
        reservations.vehicle_number,
        reservations.status,
        parking_slots.slot_number,
        parking_slots.zone
    FROM reservations
    JOIN parking_slots
        ON reservations.slot_id = parking_slots.slot_id
    WHERE reservations.user_id = ?
    ORDER BY
        reservations.reservation_date DESC,
        reservations.start_time DESC
    """,
    (st.session_state.user_id,)
).fetchall()

connection.close()


# ==================================================
# NO BOOKINGS
# ==================================================

if not bookings:

    st.info(
        "📭 You don't have any parking bookings yet."
    )

    st.write(
        "Go to **🅿️ Parking Slots** and reserve your first slot!"
    )

    st.stop()


# ==================================================
# BOOKING STATISTICS
# ==================================================

total_bookings = len(bookings)

confirmed_bookings = sum(
    1 for booking in bookings
    if booking["status"] == "confirmed"
)

cancelled_bookings = sum(
    1 for booking in bookings
    if booking["status"] == "cancelled"
)


col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Bookings",
        total_bookings
    )

with col2:
    st.metric(
        "🟡 Confirmed",
        confirmed_bookings
    )

with col3:
    st.metric(
        "❌ Cancelled",
        cancelled_bookings
    )


st.divider()


# ==================================================
# DISPLAY BOOKINGS
# ==================================================

st.subheader("Your Reservations")


for booking in bookings:

    reservation_id = booking["reservation_id"]
    status = booking["status"]

    if status == "confirmed":

        status_icon = "🟡"
        status_text = "CONFIRMED"

    elif status == "cancelled":

        status_icon = "❌"
        status_text = "CANCELLED"

    else:

        status_icon = "⚪"
        status_text = status.upper()


    # ----------------------------------------------
    # BOOKING CARD
    # ----------------------------------------------

    with st.container(border=True):

        col1, col2, col3 = st.columns(
            [2, 3, 2]
        )


        # ------------------------------------------
        # SLOT
        # ------------------------------------------

        with col1:

            st.subheader(
                f"🅿️ {booking['slot_number']}"
            )

            st.caption(
                f"Zone {booking['zone']}"
            )


        # ------------------------------------------
        # DETAILS
        # ------------------------------------------

        with col2:

            st.write(
                f"📅 **Date:** "
                f"{booking['reservation_date']}"
            )

            st.write(
                f"🕐 **Time:** "
                f"{booking['start_time']} – "
                f"{booking['end_time']}"
            )

            st.write(
                f"🚗 **Vehicle:** "
                f"{booking['vehicle_number']}"
            )

            st.write(
                f"{status_icon} **{status_text}**"
            )


        # ------------------------------------------
        # ACTION
        # ------------------------------------------

        with col3:

            if status == "confirmed":

                if st.button(
                    "❌ Cancel Booking",
                    key=f"cancel_{reservation_id}",
                    use_container_width=True
                ):

                    connection = get_connection()

                    # ----------------------------------
                    # GET SLOT ID
                    # ----------------------------------

                    reservation = connection.execute(
                        """
                        SELECT slot_id
                        FROM reservations
                        WHERE reservation_id = ?
                        AND user_id = ?
                        """,
                        (
                            reservation_id,
                            st.session_state.user_id
                        )
                    ).fetchone()


                    if reservation:

                        # ------------------------------
                        # CANCEL RESERVATION
                        # ------------------------------

                        connection.execute(
                            """
                            UPDATE reservations
                            SET status = 'cancelled'
                            WHERE reservation_id = ?
                            AND user_id = ?
                            """,
                            (
                                reservation_id,
                                st.session_state.user_id
                            )
                        )


                        # ------------------------------
                        # MAKE SLOT AVAILABLE
                        # ------------------------------

                        connection.execute(
                            """
                            UPDATE parking_slots
                            SET status = 'available'
                            WHERE slot_id = ?
                            """,
                            (
                                reservation["slot_id"],
                            )
                        )


                        connection.commit()

                        st.success(
                            f"Booking for "
                            f"{booking['slot_number']} "
                            "cancelled successfully."
                        )


                    connection.close()

                    st.rerun()

            else:

                st.caption(
                    "No action available"
                )


# ==================================================
# REFRESH
# ==================================================

st.divider()

if st.button(
    "🔄 Refresh Bookings",
    use_container_width=True
):

    st.rerun()