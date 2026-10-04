import streamlit as st
import sqlite3
from pathlib import Path
from datetime import date, time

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
    page_title="Parking Slots",
    page_icon="🅿️",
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

    st.warning("🔐 Please login before using the parking reservation system.")

    st.info("Go to the 🔐 Login page from the sidebar and login first.")

    st.stop()


# ==================================================
# HEADER
# ==================================================

st.title("🅿️ Smart Parking Slots")

st.caption(
    f"Welcome, {st.session_state.user_name}! "
    "Select an available parking slot to reserve it."
)


# ==================================================
# SESSION STATE
# ==================================================

if "selected_slot" not in st.session_state:
    st.session_state.selected_slot = None


# ==================================================
# GET PARKING SLOTS
# ==================================================

connection = get_connection()

slots = connection.execute(
    """
    SELECT slot_id, slot_number, zone, status
    FROM parking_slots
    ORDER BY zone, slot_number
    """
).fetchall()

connection.close()


# ==================================================
# PARKING STATISTICS
# ==================================================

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


# ==================================================
# STATISTICS DISPLAY
# ==================================================

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric(
        "Total Slots",
        len(slots)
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
# LEGEND
# ==================================================

st.markdown(
    """
    ### Status Legend

    🟢 **Available** &nbsp;&nbsp;&nbsp;
    🟡 **Reserved** &nbsp;&nbsp;&nbsp;
    🔴 **Occupied** &nbsp;&nbsp;&nbsp;
    ⚫ **Maintenance**
    """
)

st.divider()


# ==================================================
# PARKING ZONES
# ==================================================

zones = ["A", "B", "C", "D"]

for zone in zones:

    st.subheader(f"Zone {zone}")

    zone_slots = [
        slot for slot in slots
        if slot["zone"] == zone
    ]

    # Five slots per row
    for row_start in range(0, len(zone_slots), 5):

        row_slots = zone_slots[
            row_start:row_start + 5
        ]

        columns = st.columns(5)

        for column, slot in zip(columns, row_slots):

            slot_number = slot["slot_number"]
            status = slot["status"]

            # ------------------------------------------
            # SLOT ICON
            # ------------------------------------------

            if status == "available":

                icon = "🟢"

            elif status == "reserved":

                icon = "🟡"

            elif status == "occupied":

                icon = "🔴"

            else:

                icon = "⚫"


            # ------------------------------------------
            # DISPLAY SLOT
            # ------------------------------------------

            with column:

                button_text = f"{icon} {slot_number}"

                # Available slots are clickable
                if status == "available":

                    if st.button(
                        button_text,
                        key=f"slot_{slot['slot_id']}",
                        use_container_width=True
                    ):

                        st.session_state.selected_slot = (
                            slot_number
                        )

                        st.rerun()

                # Other slots are disabled
                else:

                    st.button(
                        button_text,
                        key=f"disabled_slot_{slot['slot_id']}",
                        disabled=True,
                        use_container_width=True
                    )

                st.caption(
                    status.upper()
                )

    st.divider()


# ==================================================
# RESERVATION FORM
# ==================================================

if st.session_state.selected_slot:

    selected_slot = st.session_state.selected_slot

    st.markdown("---")

    st.header(
        f"🅿️ Reserve Parking Slot {selected_slot}"
    )

    st.info(
        f"You selected parking slot **{selected_slot}**."
    )


    # ----------------------------------------------
    # RESERVATION FORM
    # ----------------------------------------------

    with st.form("reservation_form"):

        reservation_date = st.date_input(
            "📅 Parking Date",
            value=date.today(),
            min_value=date.today()
        )

        col1, col2 = st.columns(2)

        with col1:

            start_time = st.time_input(
                "🕐 Start Time",
                value=time(9, 0)
            )

        with col2:

            end_time = st.time_input(
                "🕐 End Time",
                value=time(11, 0)
            )

        vehicle_number = st.text_input(
            "🚗 Vehicle Number",
            placeholder="Example: KA09AB1234"
        )

        st.markdown("")

        col1, col2 = st.columns(2)

        with col1:

            reserve_button = st.form_submit_button(
                "🚗 Reserve Slot",
                use_container_width=True
            )

        with col2:

            cancel_button = st.form_submit_button(
                "❌ Cancel",
                use_container_width=True
            )


    # ==================================================
    # CANCEL RESERVATION FORM
    # ==================================================

    if cancel_button:

        st.session_state.selected_slot = None

        st.rerun()


    # ==================================================
    # RESERVE SLOT
    # ==================================================

    if reserve_button:

        # ----------------------------------------------
        # VALIDATE VEHICLE NUMBER
        # ----------------------------------------------

        if not vehicle_number.strip():

            st.error(
                "❌ Please enter your vehicle number."
            )

        # ----------------------------------------------
        # VALIDATE TIME
        # ----------------------------------------------

        elif end_time <= start_time:

            st.error(
                "❌ End time must be later than start time."
            )

        else:

            connection = get_connection()

            # ------------------------------------------
            # FIND SELECTED SLOT
            # ------------------------------------------

            slot = connection.execute(
                """
                SELECT slot_id, slot_number, status
                FROM parking_slots
                WHERE slot_number = ?
                """,
                (selected_slot,)
            ).fetchone()


            if slot is None:

                st.error(
                    "❌ Parking slot could not be found."
                )

                connection.close()

            else:

                # --------------------------------------
                # CHECK CURRENT STATUS
                # --------------------------------------

                if slot["status"] != "available":

                    st.error(
                        "❌ This parking slot is no longer available."
                    )

                    connection.close()

                else:

                    # ----------------------------------
                    # CHECK RESERVATION CONFLICT
                    # ----------------------------------

                    existing = connection.execute(
                        """
                        SELECT reservation_id
                        FROM reservations
                        WHERE slot_id = ?
                        AND reservation_date = ?
                        AND status = 'confirmed'
                        AND start_time < ?
                        AND end_time > ?
                        """,
                        (
                            slot["slot_id"],
                            reservation_date.isoformat(),
                            end_time.strftime("%H:%M"),
                            start_time.strftime("%H:%M")
                        )
                    ).fetchone()


                    if existing:

                        st.error(
                            "❌ This slot is already reserved "
                            "for the selected time."
                        )

                        connection.close()

                    else:

                        # ----------------------------------
                        # GET LOGGED-IN USER
                        # ----------------------------------

                        user_id = st.session_state.user_id


                        # ----------------------------------
                        # CREATE RESERVATION
                        # ----------------------------------

                        connection.execute(
                            """
                            INSERT INTO reservations
                            (
                                user_id,
                                slot_id,
                                reservation_date,
                                start_time,
                                end_time,
                                vehicle_number,
                                status
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                user_id,
                                slot["slot_id"],
                                reservation_date.isoformat(),
                                start_time.strftime("%H:%M"),
                                end_time.strftime("%H:%M"),
                                vehicle_number.upper().strip(),
                                "confirmed"
                            )
                        )


                        # ----------------------------------
                        # UPDATE SLOT STATUS
                        # ----------------------------------

                        connection.execute(
                            """
                            UPDATE parking_slots
                            SET status = 'reserved'
                            WHERE slot_id = ?
                            """,
                            (
                                slot["slot_id"],
                            )
                        )


                        # ----------------------------------
                        # SAVE DATABASE
                        # ----------------------------------

                        connection.commit()

                        connection.close()


                        # ----------------------------------
                        # CLEAR SELECTED SLOT
                        # ----------------------------------

                        st.session_state.selected_slot = None


                        # ----------------------------------
                        # SUCCESS
                        # ----------------------------------

                        st.success(
                            f"🎉 Slot {selected_slot} "
                            "reserved successfully!"
                        )

                        st.balloons()

                        st.rerun()