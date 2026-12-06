"""Focused, database-safe tests for RecallBot V25 delivery booking flow.

Run from the project root:
    python -m pytest -v tests/test_booking_flow.py

These tests mock database functions, so they do not create real bookings.
"""

from unittest.mock import patch

from src.chatbot import RecallBot


class FakeEpisodicMemory:
    def __init__(self):
        self.events = []

    def add_episode(self, **kwargs):
        self.events.append(kwargs)


def make_bot():
    # Avoid API, retriever, and database initialization for unit testing.
    bot = RecallBot.__new__(RecallBot)
    bot.user_id = "customer_001"
    bot.session = "A"
    bot.turn = 0
    bot.state = {
        "last_order_id": None,
        "pending_booking": None,
    }
    bot.episodic = FakeEpisodicMemory()
    return bot


@patch("src.chatbot.get_order")
@patch("src.chatbot.book_slot")
def test_booking_confirmation_flow(mock_book_slot, mock_get_order):
    bot = make_bot()
    mock_get_order.return_value = {
        "order_id": "ORD-101",
        "product_name": "Sample product",
        "order_status": "Shipped",
        "refund_status": "Not applicable",
    }
    mock_book_slot.return_value = {
        "success": True,
        "booking_id": "TEST-BOOKING-001",
        "order_id": "ORD-101",
        "delivery_date": "2026-12-05",
        "time_slot": "Evening",
    }

    reply = bot.handle_booking("Book a delivery for order ORD-101")
    assert "date" in reply.lower()
    assert bot.state["pending_booking"]["order_id"] == "ORD-101"
    mock_book_slot.assert_not_called()

    reply = bot.handle_booking("Saturday, 5 December 2026")
    assert "time slot" in reply.lower()
    assert bot.state["pending_booking"]["delivery_date"] == "2026-12-05"
    mock_book_slot.assert_not_called()

    reply = bot.handle_booking("Evening slot")
    assert "confirm" in reply.lower()
    assert bot.state["pending_booking"]["time_slot"] == "Evening"
    mock_book_slot.assert_not_called()

    reply = bot.handle_booking("YES, please confirm the booking.")
    assert "confirmed" in reply.lower()
    mock_book_slot.assert_called_once_with(
        user_id="customer_001",
        order_id="ORD-101",
        delivery_date="2026-12-05",
        time_slot="Evening",
        confirmed=True,
    )
    assert bot.state["pending_booking"] is None
    assert len(bot.episodic.events) == 1
    assert bot.episodic.events[0]["event_type"] == "booking"


@patch("src.chatbot.get_order")
@patch("src.chatbot.book_slot")
def test_unrelated_message_does_not_trigger_booking_write(
    mock_book_slot, mock_get_order
):
    bot = make_bot()
    mock_get_order.return_value = {
        "order_id": "ORD-101",
        "product_name": "Sample product",
        "order_status": "Shipped",
        "refund_status": "Not applicable",
    }

    bot.handle_booking("Book a delivery for order ORD-101")
    bot.handle_booking("Saturday, 5 December 2026")
    bot.handle_booking("Evening slot")

    reply = bot.handle_booking("What is the delivery charge?")
    assert reply is None
    mock_book_slot.assert_not_called()
    assert bot.state["pending_booking"] is not None


def test_written_date_is_parsed_correctly():
    assert RecallBot.extract_date(
        "Saturday, 5 December 2026"
    ) == "2026-12-05"


def test_sunday_availability_is_not_booking_request():
    bot = make_bot()

    reply = bot.handle_booking(
        "And for Sunday, can you check whether "
        "a delivery slot is available too?"
    )

    assert reply is None
    assert bot.state["pending_booking"] is None
