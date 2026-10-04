import sqlite3
from pathlib import Path

# ==================================================
# DATABASE PATH
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DATABASE_PATH = DATABASE_DIR / "parking.db"


# ==================================================
# CONNECT TO DATABASE
# ==================================================

connection = sqlite3.connect(DATABASE_PATH)
cursor = connection.cursor()


print("=" * 55)
print("       SMART PARKING DATABASE UPDATE")
print("=" * 55)


# ==================================================
# CHECK parking_history TABLE
# ==================================================

cursor.execute(
    """
    PRAGMA table_info(parking_history)
    """
)

columns = cursor.fetchall()

column_names = [
    column[1]
    for column in columns
]


# ==================================================
# ADD reservation_id IF MISSING
# ==================================================

if "reservation_id" not in column_names:

    print()
    print("Adding reservation_id column...")

    cursor.execute(
        """
        ALTER TABLE parking_history
        ADD COLUMN reservation_id INTEGER
        """
    )

    connection.commit()

    print(
        "✅ reservation_id column added successfully."
    )

else:

    print()
    print(
        "ℹ️ reservation_id column already exists."
    )


# ==================================================
# VERIFY DATABASE
# ==================================================

cursor.execute(
    """
    PRAGMA table_info(parking_history)
    """
)

updated_columns = cursor.fetchall()

print()
print("Current parking_history columns:")
print("-" * 55)

for column in updated_columns:
    print(
        f"ID: {column[0]} | "
        f"Name: {column[1]} | "
        f"Type: {column[2]}"
    )


# ==================================================
# CLOSE DATABASE
# ==================================================

connection.close()


print()
print("=" * 55)
print("✅ DATABASE UPDATE COMPLETED")
print("=" * 55)
print()
print("Your existing data has NOT been deleted.")
print("Your existing bookings have NOT been deleted.")
print("Your existing users have NOT been deleted.")
print()