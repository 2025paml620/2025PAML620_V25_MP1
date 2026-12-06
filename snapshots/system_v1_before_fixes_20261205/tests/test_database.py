
import pytest
import src.database as database


@pytest.fixture
def test_database(tmp_path, monkeypatch):
    # Use a temporary database so tests do not change project data.
    monkeypatch.setattr(
        database,
        "DATABASE_PATH",
        tmp_path / "test_recallbot.db"
    )

    database.initialize_database()
    database.seed_sample_orders()

    return database


def test_order_lookup(test_database):
    order = test_database.get_order(
        "ORD-101", "customer_001"
    )

    assert order is not None
    assert order["product_name"] == "Wireless Headphones"


def test_unconfirmed_booking_is_rejected(test_database):
    result = test_database.book_slot(
        "customer_001",
        "ORD-101",
        "2026-12-05",
        "Evening",
        confirmed=False
    )

    assert result["success"] is False
    assert "confirm" in result["message"].lower()


def test_confirmed_booking_is_saved(test_database):
    result = test_database.book_slot(
        "customer_001",
        "ORD-101",
        "2026-12-05",
        "Evening",
        confirmed=True
    )

    assert result["success"] is True
    assert result["booking_status"] == "confirmed"

    bookings = test_database.get_bookings("customer_001")

    assert len(bookings) == 1
    assert bookings[0]["order_id"] == "ORD-101"


def test_invalid_order_cannot_be_booked(test_database):
    result = test_database.book_slot(
        "customer_001",
        "ORD-999",
        "2026-12-05",
        "Evening",
        confirmed=True
    )

    assert result["success"] is False
