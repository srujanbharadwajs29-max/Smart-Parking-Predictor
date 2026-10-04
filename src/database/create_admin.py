import sqlite3
from pathlib import Path
import hashlib
import getpass

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "database" / "parking.db"


def hash_password(password):
    return hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()


def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


print("=" * 50)
print("       SMART PARKING ADMIN ACCOUNT")
print("=" * 50)

name = input("Enter admin name: ").strip()
email = input("Enter admin email: ").strip().lower()
password = getpass.getpass("Enter admin password: ")
confirm_password = getpass.getpass("Confirm password: ")

if not name:
    print("❌ Name cannot be empty.")
    exit()

if not email:
    print("❌ Email cannot be empty.")
    exit()

if len(password) < 6:
    print("❌ Password must contain at least 6 characters.")
    exit()

if password != confirm_password:
    print("❌ Passwords do not match.")
    exit()

connection = get_connection()

existing_user = connection.execute(
    """
    SELECT user_id
    FROM users
    WHERE email = ?
    """,
    (email,)
).fetchone()

if existing_user:
    connection.execute(
        """
        UPDATE users
        SET role = 'admin',
            name = ?,
            password = ?
        WHERE email = ?
        """,
        (
            name,
            hash_password(password),
            email
        )
    )

    connection.commit()
    connection.close()

    print()
    print("✅ Existing account promoted to ADMIN.")
    print(f"📧 Email: {email}")

else:
    connection.execute(
        """
        INSERT INTO users
        (name, email, password, role)
        VALUES (?, ?, ?, ?)
        """,
        (
            name,
            email,
            hash_password(password),
            "admin"
        )
    )

    connection.commit()
    connection.close()

    print()
    print("✅ Admin account created successfully.")
    print(f"👤 Name: {name}")
    print(f"📧 Email: {email}")

print()
print("You can now login using the Admin account.")