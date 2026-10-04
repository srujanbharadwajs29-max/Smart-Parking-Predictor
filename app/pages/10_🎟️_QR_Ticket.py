import streamlit as st
import sqlite3
from pathlib import Path
import qrcode
import io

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
    page_title="QR Parking Ticket",
    page_icon="🎟️",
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

st.title("🎟️ My QR Parking Ticket")
st.caption(
    "Generate a QR code for your confirmed parking reservation."
)

st.divider()


# ==================================================
# GET BOOKINGS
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
    AND reservations.status = 'confirmed'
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
        "📭 You don't have any confirmed parking reservations."
    )
    st.write(
        "Go to **🅿️ Parking Slots** and reserve a slot first."
    )
    st.stop()


# ==================================================
# SELECT BOOKING
# ==================================================

booking_options = {}

for booking in bookings:

    label = (
        f"🅿️ {booking['slot_number']} | "
        f"{booking['reservation_date']} | "
        f"{booking['start_time']} - "
        f"{booking['end_time']}"
    )

    booking_options[label] = booking["reservation_id"]


selected_label = st.selectbox(
    "🎫 Select your booking",
    list(booking_options.keys())
)

selected_reservation_id = booking_options[selected_label]


# ==================================================
# GET SELECTED BOOKING
# ==================================================

selected_booking = None

for booking in bookings:
    if booking["reservation_id"] == selected_reservation_id:
        selected_booking = booking
        break


# ==================================================
# DISPLAY BOOKING
# ==================================================

if selected_booking:

    st.subheader("🎫 Parking Reservation")

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            f"### 🅿️ Slot {selected_booking['slot_number']}"
        )

        st.write(
            f"🏢 **Zone:** {selected_booking['zone']}"
        )

        st.write(
            f"📅 **Date:** "
            f"{selected_booking['reservation_date']}"
        )

        st.write(
            f"🕐 **Time:** "
            f"{selected_booking['start_time']} - "
            f"{selected_booking['end_time']}"
        )

    with col2:

        st.write(
            f"🚗 **Vehicle:** "
            f"{selected_booking['vehicle_number']}"
        )

        st.write(
            f"👤 **Driver:** "
            f"{st.session_state.user_name}"
        )

        st.write(
            f"🎫 **Booking ID:** "
            f"{selected_booking['reservation_id']}"
        )

        st.success("🟢 CONFIRMED")


    st.divider()


    # ==================================================
    # QR DATA
    # ==================================================

    qr_data = (
        f"SMART_PARKING|"
        f"BOOKING_ID={selected_booking['reservation_id']}|"
        f"USER_ID={st.session_state.user_id}|"
        f"SLOT={selected_booking['slot_number']}|"
        f"ZONE={selected_booking['zone']}|"
        f"DATE={selected_booking['reservation_date']}|"
        f"START={selected_booking['start_time']}|"
        f"END={selected_booking['end_time']}|"
        f"VEHICLE={selected_booking['vehicle_number']}"
    )


    # ==================================================
    # GENERATE QR
    # ==================================================

    qr = qrcode.QRCode(
        version=1,
        box_size=10,
        border=4
    )

    qr.add_data(qr_data)
    qr.make(fit=True)

    qr_image = qr.make_image(
        fill_color="black",
        back_color="white"
    )

    image_bytes = io.BytesIO()
    qr_image.save(
        image_bytes,
        format="PNG"
    )

    image_bytes.seek(0)


    # ==================================================
    # DISPLAY QR
    # ==================================================

    col1, col2, col3 = st.columns(
        [1, 2, 1]
    )

    with col2:

        st.subheader(
            "📱 Scan this QR at the parking entrance"
        )

        st.image(
            image_bytes,
            width=350
        )

        st.download_button(
            label="⬇️ Download QR Ticket",
            data=image_bytes.getvalue(),
            file_name=(
                f"parking_ticket_"
                f"{selected_booking['slot_number']}.png"
            ),
            mime="image/png",
            use_container_width=True
        )


    st.divider()

    st.info(
        "💡 Keep this QR code ready when you arrive "
        "at the parking area."
    )