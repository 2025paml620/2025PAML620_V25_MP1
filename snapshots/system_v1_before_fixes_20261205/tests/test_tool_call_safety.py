from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.chatbot import RecallBot


class FakeRetriever:
    def search(self, query, top_k):
        return {"hybrid": []}


class FakeSemanticMemory:
    def get_facts(self, user):
        return []


def make_bot(response_message, finish_reason="stop"):
    bot = RecallBot.__new__(RecallBot)
    bot.user_id = "customer_001"
    bot.session = "B"
    bot.turn = 27
    bot.run_id = "mock_tool_safety_run"
    bot.evaluation_config = "hybrid"
    bot.state = {"last_order_id": None, "pending_booking": None}
    bot.history = []
    bot.procedural_skill = "No callable tools are available during generation."
    bot.retriever = FakeRetriever()
    bot.semantic = FakeSemanticMemory()
    bot.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=Mock(return_value=SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=response_message,
                        finish_reason=finish_reason,
                    )],
                    usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5),
                ))
            )
        )
    )
    return bot


@patch("src.chatbot.log_call")
def test_normal_text_response_uses_text_only_chat_request(mock_log_call):
    bot = make_bot(SimpleNamespace(content="Your refund usually takes five days."))

    answer = bot.respond("When will my refund arrive?")

    assert answer == "Your refund usually takes five days."
    request = bot.client.chat.completions.create.call_args.kwargs
    assert "tools" not in request
    prompt = request["messages"][0]["content"]
    assert "normal text" in prompt.lower()
    assert "never emit a function call" in prompt.lower()
    mock_log_call.assert_called()


@patch("src.chatbot.book_slot")
@patch("src.chatbot.get_order")
@patch("src.chatbot.log_call")
def test_unexpected_tool_call_is_not_executed(mock_log_call, mock_get_order, mock_book_slot):
    generated_call = SimpleNamespace(
        function=SimpleNamespace(
            name="order_lookup",
            arguments='{"order_id":"?","customer_id":"customer_001"}',
        )
    )
    bot = make_bot(
        SimpleNamespace(content=None, tool_calls=[generated_call]),
        finish_reason="tool_calls",
    )

    answer = bot.respond("Do you remember what happened with my headphones order?")

    assert "couldn't safely process" in answer.lower()
    assert "?" not in answer
    mock_get_order.assert_not_called()
    mock_book_slot.assert_not_called()
    mock_log_call.assert_called()


@patch("src.chatbot.book_slot")
@patch("src.chatbot.get_order")
def test_invalid_order_id_does_not_reach_database(mock_book_slot, mock_get_order):
    bot = make_bot(SimpleNamespace(content="Please share the order ID."))
    bot.generate_answer = Mock(return_value="Please share the order ID.")

    answer = bot.respond("Where is my order ?")

    assert answer == "Please share the order ID."
    mock_get_order.assert_not_called()
    mock_book_slot.assert_not_called()
    bot.generate_answer.assert_called_once()


@patch("src.chatbot.book_slot")
@patch("src.chatbot.get_order")
def test_valid_order_lookup_uses_dialogue_manager_without_writes(
    mock_get_order, mock_book_slot
):
    mock_get_order.return_value = {
        "order_id": "ORD-101",
        "product_name": "Headphones",
        "order_status": "Delivered",
        "refund_status": "Not applicable",
    }
    bot = make_bot(SimpleNamespace(content="unused"))
    bot.generate_answer = Mock(side_effect=AssertionError("generation should not run"))

    answer = bot.respond("What is the status of order ORD-101?")

    assert "ORD-101" in answer
    assert "Delivered" in answer
    mock_get_order.assert_called_once_with("ORD-101", "customer_001")
    mock_book_slot.assert_not_called()
    bot.generate_answer.assert_not_called()
