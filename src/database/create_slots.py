from database import get_connection


def create_parking_slots():
    connection = get_connection()
    cursor = connection.cursor()

    zones = ["A", "B", "C", "D"]

    for zone in zones:
        for number in range(1, 51):
            slot_number = f"{zone}{number:02d}"

            cursor.execute(
                """
                INSERT OR IGNORE INTO parking_slots
                (slot_number, zone, status)
                VALUES (?, ?, ?)
                """,
                (slot_number, zone, "available")
            )

    connection.commit()

    cursor.execute("SELECT COUNT(*) FROM parking_slots")
    total_slots = cursor.fetchone()[0]

    connection.close()

    print(f"Total parking slots: {total_slots}")
    print("200 parking slots created successfully!")


if __name__ == "__main__":
    create_parking_slots()