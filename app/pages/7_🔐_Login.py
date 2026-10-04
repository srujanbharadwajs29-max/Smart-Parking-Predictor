import streamlit as st
import sqlite3
from pathlib import Path
import hashlib

# --------------------------------------------------
# DATABASE
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "database" / "parking.db"


def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


# --------------------------------------------------
# PASSWORD HASHING
# --------------------------------------------------

def hash_password(password):
    return hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Login",
    page_icon="🔐",
    layout="centered"
)

st.title("🔐 Smart Parking Login")
st.caption("Login to access your Smart Parking account")


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "user_name" not in st.session_state:
    st.session_state.user_name = None

if "user_role" not in st.session_state:
    st.session_state.user_role = None


# --------------------------------------------------
# ALREADY LOGGED IN
# --------------------------------------------------

if st.session_state.logged_in:

    st.success(
        f"Welcome, {st.session_state.user_name}! 👋"
    )

    st.write(
        f"**Role:** {st.session_state.user_role.title()}"
    )

    if st.button("🚪 Logout", use_container_width=True):

        st.session_state.logged_in = False
        st.session_state.user_id = None
        st.session_state.user_name = None
        st.session_state.user_role = None

        st.rerun()

    st.stop()


# --------------------------------------------------
# LOGIN / REGISTER TABS
# --------------------------------------------------

login_tab, register_tab = st.tabs(
    ["🔑 Login", "📝 Create Account"]
)


# ==================================================
# LOGIN
# ==================================================

with login_tab:

    st.subheader("Login")

    email = st.text_input(
        "📧 Email",
        key="login_email",
        placeholder="Enter your email"
    )

    password = st.text_input(
        "🔒 Password",
        type="password",
        key="login_password",
        placeholder="Enter your password"
    )

    if st.button(
        "🔑 Login",
        use_container_width=True
    ):

        if not email.strip() or not password:

            st.error(
                "Please enter your email and password."
            )

        else:

            connection = get_connection()

            user = connection.execute(
                """
                SELECT user_id, name, email, password, role
                FROM users
                WHERE email = ?
                """,
                (email.strip().lower(),)
            ).fetchone()

            connection.close()

            if user is None:

                st.error(
                    "❌ Account not found."
                )

            elif user["password"] != hash_password(password):

                st.error(
                    "❌ Incorrect password."
                )

            else:

                st.session_state.logged_in = True
                st.session_state.user_id = user["user_id"]
                st.session_state.user_name = user["name"]
                st.session_state.user_role = user["role"]

                st.success(
                    f"Welcome {user['name']}! 🎉"
                )

                st.rerun()


# ==================================================
# REGISTRATION
# ==================================================

with register_tab:

    st.subheader("Create New Account")

    name = st.text_input(
        "👤 Full Name",
        key="register_name",
        placeholder="Enter your name"
    )

    new_email = st.text_input(
        "📧 Email",
        key="register_email",
        placeholder="Enter your email"
    )

    new_password = st.text_input(
        "🔒 Password",
        type="password",
        key="register_password",
        placeholder="Create a password"
    )

    confirm_password = st.text_input(
        "🔒 Confirm Password",
        type="password",
        key="confirm_password",
        placeholder="Re-enter your password"
    )

    if st.button(
        "📝 Create Account",
        use_container_width=True
    ):

        if not name.strip():

            st.error("Please enter your name.")

        elif not new_email.strip():

            st.error("Please enter your email.")

        elif not new_password:

            st.error("Please create a password.")

        elif len(new_password) < 6:

            st.error(
                "Password must contain at least 6 characters."
            )

        elif new_password != confirm_password:

            st.error(
                "Passwords do not match."
            )

        else:

            connection = get_connection()

            existing_user = connection.execute(
                """
                SELECT user_id
                FROM users
                WHERE email = ?
                """,
                (new_email.strip().lower(),)
            ).fetchone()

            if existing_user:

                st.error(
                    "❌ An account with this email already exists."
                )

                connection.close()

            else:

                connection.execute(
                    """
                    INSERT INTO users
                    (name, email, password, role)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        name.strip(),
                        new_email.strip().lower(),
                        hash_password(new_password),
                        "user"
                    )
                )

                connection.commit()
                connection.close()

                st.success(
                    "🎉 Account created successfully!"
                )

                st.info(
                    "Go to the Login tab and sign in."
                )