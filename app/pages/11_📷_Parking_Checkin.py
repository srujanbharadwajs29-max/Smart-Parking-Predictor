import streamlit as st
import sqlite3
from pathlib import Path
from datetime import datetime
import math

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
    page_title="Parking Check-In",
    page_icon="📷",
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
    st.warning("🔐 Please login first.")
    st.info("Go to the 🔐 Login page.")
    st.stop()


# ==================================================
# HEADER
# ==================================================

st.title("📷 Parking Check-In / Check-Out")
st.caption(
    f"Welcome, {st.session_state.user_name}! "
    "Manage your active parking session."
)

st.divider()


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
        parking_slots.slot_id,
        parking_slots.slot_number,
        parking_slots.zone,
        parking_slots.status AS slot_status
    FROM reservations
    JOIN parking_slots
        ON reservations.slot_id = parking_slots.slot_id
    WHERE reservations.user_id = ?
    AND reservations.status = 'confirmed'
    ORDER BY
        reservations.reservation_date DESC,
        reservations.start_time DESC
    """,
    (st.session_state.user_id,)
).fetchall()

connection.close()


# ==================================================
# CHECK-IN SECTION
# ==================================================

st.header("🚗 Parking Check-In")

if not bookings:

    st.info(
        "📭 You don't have any confirmed parking reservations."
    )

else:

    booking_options = {}

    for booking in bookings:

        label = (
            f"🅿️ {booking['slot_number']} | "
            f"{booking['reservation_date']} | "
            f"{booking['start_time']} - "
            f"{booking['end_time']} | "
            f"🚗 {booking['vehicle_number']}"
        )

        booking_options[label] = booking["reservation_id"]

    selected_label = st.selectbox(
        "🎫 Select your reservation",
        list(booking_options.keys())
    )

    selected_reservation_id = booking_options[selected_label]

    selected_booking = None

    for booking in bookings:
        if booking["reservation_id"] == selected_reservation_id:
            selected_booking = booking
            break

    if selected_booking:

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Parking Slot",
                selected_booking["slot_number"]
            )

        with col2:
            st.metric(
                "Zone",
                selected_booking["zone"]
            )

        with col3:
            st.metric(
                "Vehicle",
                selected_booking["vehicle_number"]
            )

        st.write(
            f"📅 **Booking Date:** "
            f"{selected_booking['reservation_date']}"
        )

        st.write(
            f"🕐 **Reserved Time:** "
            f"{selected_booking['start_time']} - "
            f"{selected_booking['end_time']}"
        )

        st.write(
            f"📍 **Current Slot Status:** "
            f"{selected_booking['slot_status'].upper()}"
        )

        st.divider()

        # Check if this booking already has an active parking session
        connection = get_connection()

        active_session = connection.execute(
            """
            SELECT
                history_id,
                entry_time,
                amount
            FROM parking_history
            WHERE user_id = ?
            AND slot_id = ?
            AND exit_time IS NULL
            ORDER BY history_id DESC
            LIMIT 1
            """,
            (
                st.session_state.user_id,
                selected_booking["slot_id"]
            )
        ).fetchone()

        connection.close()

        # ==================================================
        # CHECK-IN BUTTON
        # ==================================================

        if active_session:

            st.success(
                "🟢 You are currently checked in!"
            )

            st.write(
                f"🕐 **Entry Time:** "
                f"{active_session['entry_time']}"
            )

            st.info(
                "Your parking session is currently active. "
                "Use the Check-Out button when you leave."
            )

        else:

            if selected_booking["slot_status"] == "occupied":

                st.warning(
                    "🔴 This slot is currently occupied."
                )

            elif selected_booking["slot_status"] == "maintenance":

                st.error(
                    "⚫ This slot is under maintenance."
                )

            else:

                st.success(
                    "🟡 Reservation is confirmed. "
                    "You can check in."
                )

                if st.button(
                    "📷 CHECK-IN",
                    use_container_width=True
                ):

                    connection = get_connection()

                    # Re-check slot status
                    slot = connection.execute(
                        """
                        SELECT status
                        FROM parking_slots
                        WHERE slot_id = ?
                        """,
                        (selected_booking["slot_id"],)
                    ).fetchone()

                    if slot is None:

                        connection.close()

                        st.error(
                            "❌ Parking slot not found."
                        )

                    elif slot["status"] not in [
                        "reserved",
                        "available"
                    ]:

                        connection.close()

                        st.error(
                            "❌ This parking slot cannot be checked in."
                        )

                    else:

                        entry_time = datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )

                        connection.execute(
                            """
                            INSERT INTO parking_history
                            (
                                user_id,
                                slot_id,
                                entry_time,
                                exit_time,
                                amount
                            )
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (
                                st.session_state.user_id,
                                selected_booking["slot_id"],
                                entry_time,
                                None,
                                0
                            )
                        )

                        connection.execute(
                            """
                            UPDATE parking_slots
                            SET status = 'occupied'
                            WHERE slot_id = ?
                            """,
                            (selected_booking["slot_id"],)
                        )

                        connection.commit()
                        connection.close()

                        st.success(
                            f"🎉 Check-in successful! "
                            f"Slot {selected_booking['slot_number']} "
                            f"is now OCCUPIED."
                        )

                        st.balloons()

                        st.rerun()


# ==================================================
# CHECK-OUT SECTION
# ==================================================

st.divider()

st.header("🚪 Parking Check-Out")


# ==================================================
# GET ACTIVE PARKING SESSION
# ==================================================

connection = get_connection()

active_sessions = connection.execute(
    """
    SELECT
        parking_history.history_id,
        parking_history.entry_time,
        parking_history.slot_id,
        parking_slots.slot_number,
        parking_slots.zone
    FROM parking_history
    JOIN parking_slots
        ON parking_history.slot_id = parking_slots.slot_id
    WHERE parking_history.user_id = ?
    AND parking_history.exit_time IS NULL
    ORDER BY parking_history.history_id DESC
    """,
    (st.session_state.user_id,)
).fetchall()

connection.close()


if not active_sessions:

    st.info(
        "🅿️ You don't have an active parking session."
    )

else:

    for session in active_sessions:

        st.subheader(
            f"🔴 Slot {session['slot_number']}"
        )

        st.write(
            f"🏢 **Zone:** {session['zone']}"
        )

        st.write(
            f"🕐 **Entry Time:** "
            f"{session['entry_time']}"
        )

        st.info(
            "Parking fee: ₹50 per hour "
            "(partial hours are charged as a full hour)."
        )

        if st.button(
            f"🚪 CHECK-OUT — {session['slot_number']}",
            key=f"checkout_{session['history_id']}",
            use_container_width=True
        ):

            entry_datetime = datetime.strptime(
                session["entry_time"],
                "%Y-%m-%d %H:%M:%S"
            )

            exit_datetime = datetime.now()

            duration_seconds = (
                exit_datetime - entry_datetime
            ).total_seconds()

            duration_hours = max(
                1,
                math.ceil(
                    duration_seconds / 3600
                )
            )

            parking_rate = 50

            amount = duration_hours * parking_rate

            exit_time = exit_datetime.strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            connection = get_connection()

            connection.execute(
                """
                UPDATE parking_history
                SET
                    exit_time = ?,
                    amount = ?
                WHERE history_id = ?
                """,
                (
                    exit_time,
                    amount,
                    session["history_id"]
                )
            )

            connection.execute(
                """
                UPDATE parking_slots
                SET status = 'available'
                WHERE slot_id = ?
                """,
                (session["slot_id"],)
            )

            connection.commit()
            connection.close()

            st.success(
                f"🎉 Check-out successful!"
            )

            st.success(
                f"⏱️ Parking Duration: "
                f"{duration_hours} hour(s)"
            )

            st.success(
                f"💰 Parking Fee: ₹{amount}"
            )

            st.balloons()

            st.rerun()


# ==================================================
# PARKING RATE
# ==================================================

st.divider()

st.caption(
    "💰 Current parking rate: ₹50 per hour"
)