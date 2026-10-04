import sqlite3
from pathlib import Path


# =========================================================
# DATABASE LOCATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_DIR = PROJECT_ROOT / "database"

DATABASE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DATABASE_PATH = DATABASE_DIR / "parking.db"


# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_connection():

    connection = sqlite3.connect(
        DATABASE_PATH,
        check_same_thread=False
    )

    connection.row_factory = sqlite3.Row

    return connection


# =========================================================
# CREATE TABLES
# =========================================================

def initialize_database():

    connection = get_connection()

    cursor = connection.cursor()


    # -----------------------------------------------------
    # USERS
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (

            user_id INTEGER PRIMARY KEY AUTOINCREMENT,

            name TEXT NOT NULL,

            email TEXT UNIQUE NOT NULL,

            password TEXT NOT NULL,

            role TEXT NOT NULL DEFAULT 'user'

        )
    """)


    # -----------------------------------------------------
    # PARKING SLOTS
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS parking_slots (

            slot_id INTEGER PRIMARY KEY AUTOINCREMENT,

            slot_number TEXT UNIQUE NOT NULL,

            zone TEXT NOT NULL,

            status TEXT NOT NULL DEFAULT 'available'

        )
    """)


    # -----------------------------------------------------
    # RESERVATIONS
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reservations (

            reservation_id INTEGER PRIMARY KEY AUTOINCREMENT,

            user_id INTEGER NOT NULL,

            slot_id INTEGER NOT NULL,

            reservation_date TEXT NOT NULL,

            start_time TEXT NOT NULL,

            end_time TEXT NOT NULL,

            vehicle_number TEXT,

            status TEXT NOT NULL DEFAULT 'confirmed',

            created_at TEXT DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (user_id)
                REFERENCES users(user_id),

            FOREIGN KEY (slot_id)
                REFERENCES parking_slots(slot_id)

        )
    """)


    # -----------------------------------------------------
    # PARKING HISTORY
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS parking_history (

            history_id INTEGER PRIMARY KEY AUTOINCREMENT,

            user_id INTEGER,

            slot_id INTEGER,

            entry_time TEXT,

            exit_time TEXT,

            amount REAL DEFAULT 0,

            FOREIGN KEY (user_id)
                REFERENCES users(user_id),

            FOREIGN KEY (slot_id)
                REFERENCES parking_slots(slot_id)

        )
    """)


    connection.commit()

    connection.close()


# =========================================================
# RUN DATABASE INITIALIZATION
# =========================================================

if __name__ == "__main__":

    initialize_database()

    print("Database initialized successfully.")

    print(
        f"Database location: {DATABASE_PATH}"
    )