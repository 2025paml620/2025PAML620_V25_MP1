
"""
SQLite database tools for RecallBot V25.

Provides:
1. Database initialization
2. Sample order records for demonstration
3. Order lookup
4. Delivery booking, only after explicit confirmation
"""

import sqlite3
from datetime import datetime, timezone

from src.config import DATABASE_PATH, create_project_directories


def get_connection():
    """Create a connection to the RecallBot SQLite database."""
    create_project_directories()

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    """Create database tables if they do not already exist."""

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                product_name TEXT NOT NULL,
                order_status TEXT NOT NULL,
                order_date TEXT,
                refund_status TEXT
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS delivery_bookings (
                booking_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                order_id TEXT NOT NULL,
                delivery_date TEXT NOT NULL,
                time_slot TEXT NOT NULL,
                booking_status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (order_id) REFERENCES orders(order_id)
            )
        """)

        connection.commit()


def seed_sample_orders():
    """
    Insert demonstration orders.

    Existing records are not overwritten.
    These are sample project records, not real customer data.
    """

    sample_orders = [
        (
            "ORD-101",
            "customer_001",
            "Wireless Headphones",
            "delivered",
            "2026-11-20",
            "requested"
        ),
        (
            "ORD-102",
            "customer_001",
            "Smart Watch",
            "shipped",
            "2026-11-22",
            "not_applicable"
        ),
        (
            "ORD-103",
            "customer_002",
            "Bluetooth Speaker",
            "processing",
            "2026-11-24",
            "not_applicable"
        )
    ]

    with get_connection() as connection:
        connection.executemany("""
            INSERT OR IGNORE INTO orders (
                order_id, user_id, product_name,
                order_status, order_date, refund_status
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, sample_orders)

        connection.commit()


def get_order(order_id, user_id):
    """Retrieve an order belonging to the specified user."""

    with get_connection() as connection:
        row = connection.execute("""
            SELECT order_id, product_name, order_status,
                   order_date, refund_status
            FROM orders
            WHERE order_id = ? AND user_id = ?
        """, (order_id, user_id)).fetchone()

    return dict(row) if row else None


def book_slot(user_id, order_id, delivery_date,
              time_slot, confirmed=False):
    """
    Book a delivery slot only after explicit user confirmation.

    Returns a status message and booking details.
    """

    if not confirmed:
        return {
            "success": False,
            "message": "Please confirm the booking before proceeding."
        }

    if not all([user_id, order_id, delivery_date, time_slot]):
        return {
            "success": False,
            "message": "Missing booking information."
        }

    try:
        datetime.strptime(delivery_date, "%Y-%m-%d")
    except ValueError:
        return {
            "success": False,
            "message": "Invalid date. Use YYYY-MM-DD."
        }

    with get_connection() as connection:

        order = connection.execute("""
            SELECT order_id
            FROM orders
            WHERE order_id = ? AND user_id = ?
        """, (order_id, user_id)).fetchone()

        if not order:
            return {
                "success": False,
                "message": "Order not found for this user."
            }

        cursor = connection.execute("""
            INSERT INTO delivery_bookings (
                user_id, order_id, delivery_date,
                time_slot, booking_status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            order_id,
            delivery_date,
            time_slot,
            "confirmed",
            datetime.now(timezone.utc).isoformat()
        ))

        connection.commit()

        booking_id = cursor.lastrowid

    return {
        "success": True,
        "booking_id": booking_id,
        "order_id": order_id,
        "delivery_date": delivery_date,
        "time_slot": time_slot,
        "booking_status": "confirmed",
        "message": "Delivery booking confirmed successfully."
    }


def get_bookings(user_id):
    """Retrieve delivery bookings for a user."""

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT booking_id, order_id, delivery_date,
                   time_slot, booking_status
            FROM delivery_bookings
            WHERE user_id = ?
            ORDER BY booking_id DESC
        """, (user_id,)).fetchall()

    return [dict(row) for row in rows]


if __name__ == "__main__":

    initialize_database()
    seed_sample_orders()

    print("RecallBot database initialized successfully.")
    print(f"Database location: {DATABASE_PATH}")

    print("\nSample order lookup:")
    print(get_order("ORD-101", "customer_001"))

    print("\nExisting bookings:")
    print(get_bookings("customer_001"))
