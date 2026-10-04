import streamlit as st
import sqlite3
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np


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
    page_title="QR Scanner",
    page_icon="📷",
    layout="wide"
)


# ==================================================
# SESSION STATE
# ==================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user_role" not in st.session_state:
    st.session_state.user_role = None


# ==================================================
# LOGIN CHECK
# ==================================================

if not st.session_state.logged_in:
    st.warning("🔐 Please login first.")
    st.info("Go to the 🔐 Login page and login.")
    st.stop()


# ==================================================
# ADMIN CHECK
# ==================================================

if st.session_state.user_role != "admin":
    st.error("🚫 Admin access required.")
    st.info(
        "Only parking administrators can scan "
        "customer QR tickets."
    )
    st.stop()


# ==================================================
# HEADER
# ==================================================

st.title("📷 QR Parking Scanner")

st.caption(
    "Scan a customer's QR ticket to check them in "
    "or check them out."
)

st.divider()


# ==================================================
# CAMERA
# ==================================================

st.subheader("📷 Scan QR Ticket")

camera_image = st.camera_input(
    "Point your camera at the customer's QR code"
)


# ==================================================
# PROCESS QR
# ==================================================

if camera_image is not None:

    # --------------------------------------------------
    # Convert camera image to OpenCV image
    # --------------------------------------------------

    image_bytes = camera_image.getvalue()

    image_array = cv2.imdecode(
        np.frombuffer(
            image_bytes,
            dtype=np.uint8
        ),
        cv2.IMREAD_COLOR
    )

    # --------------------------------------------------
    # QR CODE DETECTOR
    # --------------------------------------------------

    detector = cv2.QRCodeDetector()

    qr_data, points, _ = detector.detectAndDecode(
        image_array
    )

    # --------------------------------------------------
    # QR NOT FOUND
    # --------------------------------------------------

    if not qr_data:

        st.warning(
            "⚠️ QR code could not be detected."
        )

        st.info(
            "Make sure the complete QR code is visible "
            "and try again."
        )

    # --------------------------------------------------
    # QR FOUND
    # --------------------------------------------------

    else:

        st.success("✅ QR code detected!")

        st.subheader("🎫 QR Information")

        st.code(qr_data)


        # ==================================================
        # PARSE QR DATA
        # ==================================================

        qr_parts = qr_data.split("|")

        qr_values = {}

        for part in qr_parts:

            if "=" in part:

                key, value = part.split(
                    "=",
                    1
                )

                qr_values[key] = value


        # ==================================================
        # GET QR VALUES
        # ==================================================

        booking_id = qr_values.get(
            "BOOKING_ID"
        )

        user_id = qr_values.get(
            "USER_ID"
        )

        slot_number = qr_values.get(
            "SLOT"
        )

        vehicle_number = qr_values.get(
            "VEHICLE"
        )


        # ==================================================
        # VALIDATE QR
        # ==================================================

        if not booking_id:

            st.error(
                "❌ Invalid Smart Parking QR code."
            )

        else:

            # ==================================================
            # GET BOOKING
            # ==================================================

            connection = get_connection()

            booking = connection.execute(
                """
                SELECT
                    reservations.reservation_id,
                    reservations.user_id,
                    reservations.status,
                    reservations.vehicle_number,
                    reservations.reservation_date,
                    reservations.start_time,
                    reservations.end_time,

                    parking_slots.slot_id,
                    parking_slots.slot_number,
                    parking_slots.zone,
                    parking_slots.status AS slot_status,

                    users.name AS user_name,
                    users.email AS user_email

                FROM reservations

                JOIN parking_slots
                    ON reservations.slot_id =
                       parking_slots.slot_id

                JOIN users
                    ON reservations.user_id =
                       users.user_id

                WHERE reservations.reservation_id = ?
                """,
                (booking_id,)
            ).fetchone()

            connection.close()


            # ==================================================
            # BOOKING NOT FOUND
            # ==================================================

            if booking is None:

                st.error(
                    "❌ Booking not found."
                )


            else:

                # ==================================================
                # BOOKING DETAILS
                # ==================================================

                st.subheader(
                    "🎫 Booking Details"
                )

                col1, col2, col3 = st.columns(3)


                with col1:

                    st.write(
                        f"👤 **Customer:** "
                        f"{booking['user_name']}"
                    )

                    st.write(
                        f"📧 **Email:** "
                        f"{booking['user_email']}"
                    )


                with col2:

                    st.write(
                        f"🅿️ **Slot:** "
                        f"{booking['slot_number']}"
                    )

                    st.write(
                        f"🏢 **Zone:** "
                        f"{booking['zone']}"
                    )


                with col3:

                    st.write(
                        f"🚗 **Vehicle:** "
                        f"{booking['vehicle_number']}"
                    )

                    st.write(
                        f"📅 **Date:** "
                        f"{booking['reservation_date']}"
                    )


                st.write(
                    f"🕐 **Time:** "
                    f"{booking['start_time']} - "
                    f"{booking['end_time']}"
                )


                st.divider()


                # ==================================================
                # VALIDATE QR AGAINST DATABASE
                # ==================================================

                qr_user_id = str(user_id) if user_id else ""
                db_user_id = str(
                    booking["user_id"]
                )

                if qr_user_id and qr_user_id != db_user_id:

                    st.error(
                        "❌ QR code user information "
                        "does not match the booking."
                    )

                    st.stop()


                if (
                    slot_number
                    and slot_number != booking["slot_number"]
                ):

                    st.error(
                        "❌ QR code parking slot "
                        "does not match the booking."
                    )

                    st.stop()


                if (
                    vehicle_number
                    and vehicle_number.upper().strip()
                    != booking["vehicle_number"].upper().strip()
                ):

                    st.error(
                        "❌ QR code vehicle number "
                        "does not match the booking."
                    )

                    st.stop()


                # ==================================================
                # CHECK ACTIVE PARKING SESSION
                # ==================================================

                connection = get_connection()

                active_session = connection.execute(
                    """
                    SELECT
                        history_id,
                        entry_time
                    FROM parking_history
                    WHERE reservation_id = ?
                    AND exit_time IS NULL
                    ORDER BY history_id DESC
                    LIMIT 1
                    """,
                    (booking_id,)
                ).fetchone()

                connection.close()


                # ==================================================
                # CUSTOMER IS ALREADY CHECKED IN
                # ==================================================

                if active_session:

                    st.success(
                        "🔴 Customer is currently "
                        "checked in."
                    )

                    st.write(
                        f"🕐 **Entry Time:** "
                        f"{active_session['entry_time']}"
                    )

                    st.info(
                        "Use the button below when "
                        "the vehicle exits."
                    )


                    # ==================================================
                    # CHECK OUT
                    # ==================================================

                    if st.button(
                        "🚪 CHECK-OUT VEHICLE",
                        use_container_width=True
                    ):

                        try:

                            entry_time = datetime.strptime(
                                active_session["entry_time"],
                                "%Y-%m-%d %H:%M:%S"
                            )

                        except ValueError:

                            st.error(
                                "❌ Invalid entry time format."
                            )

                            st.stop()


                        exit_time = datetime.now()


                        # --------------------------------------------------
                        # CALCULATE PARKING DURATION
                        # --------------------------------------------------

                        duration_seconds = (
                            exit_time - entry_time
                        ).total_seconds()


                        duration_hours = max(
                            1,
                            int(
                                (
                                    duration_seconds
                                    + 3599
                                )
                                // 3600
                            )
                        )


                        # --------------------------------------------------
                        # PARKING FEE
                        # --------------------------------------------------

                        rate_per_hour = 50

                        amount = (
                            duration_hours
                            * rate_per_hour
                        )


                        # --------------------------------------------------
                        # UPDATE DATABASE
                        # --------------------------------------------------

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
                                exit_time.strftime(
                                    "%Y-%m-%d %H:%M:%S"
                                ),
                                amount,
                                active_session[
                                    "history_id"
                                ]
                            )
                        )


                        connection.execute(
                            """
                            UPDATE parking_slots

                            SET status = 'available'

                            WHERE slot_id = ?
                            """,
                            (
                                booking["slot_id"],
                            )
                        )


                        connection.commit()

                        connection.close()


                        # --------------------------------------------------
                        # SUCCESS
                        # --------------------------------------------------

                        st.success(
                            "🎉 Vehicle checked out successfully!"
                        )

                        st.success(
                            f"⏱️ Duration: "
                            f"{duration_hours} hour(s)"
                        )

                        st.success(
                            f"💰 Parking Fee: "
                            f"₹{amount}"
                        )

                        st.balloons()

                        st.rerun()


                # ==================================================
                # CUSTOMER IS NOT CHECKED IN
                # ==================================================

                else:

                    # --------------------------------------------------
                    # BOOKING STATUS
                    # --------------------------------------------------

                    if booking["status"] != "confirmed":

                        st.error(
                            "❌ This booking is not active."
                        )


                    # --------------------------------------------------
                    # MAINTENANCE
                    # --------------------------------------------------

                    elif (
                        booking["slot_status"]
                        == "maintenance"
                    ):

                        st.error(
                            "⚫ This parking slot is "
                            "under maintenance."
                        )


                    # --------------------------------------------------
                    # OCCUPIED
                    # --------------------------------------------------

                    elif (
                        booking["slot_status"]
                        == "occupied"
                    ):

                        st.warning(
                            "🔴 This slot is already occupied."
                        )


                    # --------------------------------------------------
                    # VALID RESERVATION
                    # --------------------------------------------------

                    else:

                        st.success(
                            "🟡 Valid reservation."
                        )

                        st.info(
                            f"Ready to check in "
                            f"vehicle {booking['vehicle_number']} "
                            f"into slot "
                            f"{booking['slot_number']}."
                        )


                        # ==================================================
                        # CHECK IN
                        # ==================================================

                        if st.button(
                            "🚗 CHECK-IN VEHICLE",
                            use_container_width=True
                        ):

                            entry_time = datetime.now()


                            connection = get_connection()


                            # --------------------------------------------------
                            # INSERT PARKING HISTORY
                            # IMPORTANT:
                            # reservation_id is now stored
                            # --------------------------------------------------

                            connection.execute(
                                """
                                INSERT INTO parking_history
                                (
                                    user_id,
                                    slot_id,
                                    reservation_id,
                                    entry_time,
                                    exit_time,
                                    amount
                                )

                                VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    booking["user_id"],
                                    booking["slot_id"],
                                    booking["reservation_id"],
                                    entry_time.strftime(
                                        "%Y-%m-%d %H:%M:%S"
                                    ),
                                    None,
                                    0
                                )
                            )


                            # --------------------------------------------------
                            # CHANGE SLOT TO OCCUPIED
                            # --------------------------------------------------

                            connection.execute(
                                """
                                UPDATE parking_slots

                                SET status = 'occupied'

                                WHERE slot_id = ?
                                """,
                                (
                                    booking["slot_id"],
                                )
                            )


                            connection.commit()

                            connection.close()


                            # --------------------------------------------------
                            # SUCCESS MESSAGE
                            # --------------------------------------------------

                            st.success(
                                "🎉 Vehicle checked in successfully!"
                            )

                            st.success(
                                f"🔴 Slot "
                                f"{booking['slot_number']} "
                                f"is now OCCUPIED."
                            )

                            st.info(
                                "The parking session is now "
                                "linked to this booking."
                            )

                            st.rerun()