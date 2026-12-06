import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import src.chatbot as chatbot_module
import src.logger as logger_module
from src.chatbot import CHAT_MODEL, MAX_COMPLETION_TOKENS, RecallBot, TOKENIZER
from src.config import CONTEXT_OVERHEAD_MARGIN, CONTEXT_WINDOW


class FakeRetriever:
    def __init__(self, results=None):
        self.results = results or []

    def search(self, query, top_k):
        return {"hybrid": list(self.results)}


class FakeSemanticMemory:
    def __init__(self, facts=None):
        self.facts = facts or []

    def get_facts(self, user):
        return list(self.facts)


class FakeEpisodicMemory:
    def __init__(self, episodes=None, reflection=None):
        self.episodes = episodes or []
        self.reflection = reflection

    def retrieve(self, user, query, top_k):
        return list(self.episodes[:top_k])

    def get_reflection(self, user):
        return self.reflection


def make_bot(
    *, kb=None, facts=None, episodes=None, reflection=None, history=None,
    config="hybrid_mem",
):
    bot = RecallBot.__new__(RecallBot)
    bot.user_id = "budget_test_user"
    bot.session = "A"
    bot.run_id = "budget_test_run"
    bot.turn = 5
    bot.evaluation_config = config
    bot.history = list(history or [])
    bot.retriever = FakeRetriever(kb)
    bot.semantic = FakeSemanticMemory(facts)
    bot.episodic = FakeEpisodicMemory(episodes, reflection)
    bot.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=Mock(return_value=SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content="answer")
                    )],
                    usage=SimpleNamespace(prompt_tokens=321, completion_tokens=42),
                ))
            )
        )
    )
    return bot


def chunk(chunk_id, text):
    return {
        "doc_id": f"DOC-{chunk_id}",
        "chunk_id": chunk_id,
        "version": "1",
        "text": text,
    }


def test_token_budget_reserves_completion_and_overhead():
    from src.context_budget import TokenBudget

    budget = TokenBudget(
        TOKENIZER, CONTEXT_WINDOW, MAX_COMPLETION_TOKENS,
        CONTEXT_OVERHEAD_MARGIN,
    )
    assert budget.input_budget_tokens == 3332


def test_token_counter_uses_gpt_oss_encoding():
    assert TOKENIZER.name == "o200k_harmony"


def test_versioned_procedural_skill_is_loaded_into_prompt(tmp_path, monkeypatch):
    skill_text = "Ask for explicit confirmation before every booking write."
    (tmp_path / "ecommerce_support_v1.md").write_text(
        skill_text, encoding="utf-8"
    )
    monkeypatch.setattr(chatbot_module, "SKILLS_DIR", tmp_path)

    bot = make_bot()
    bot.procedural_skill = RecallBot.load_procedural_skill()
    prompt = bot._build_prompt(
        message="Change my delivery slot.",
        semantic_context="",
        episodic_context="",
        reflection_text=None,
        kb_context="",
        history_text="",
    )

    assert "VERSIONED PROCEDURAL SKILL:" in prompt
    assert skill_text in prompt


@patch("src.chatbot.log_call")
def test_evaluation_configs_include_only_their_enabled_evidence(mock_log_call):
    kb = [chunk("KB-CFG", "KB evidence")]
    facts = [{"key": "pref_key", "value": "SEMANTIC-EVIDENCE"}]
    episodes = [{
        "event_type": "event", "text": "EPISODIC-EVIDENCE",
        "retrieval_score": 0.9,
    }]
    reflection = {"reflection": "REFLECTION-EVIDENCE"}
    expected = {
        "no_rag": (False, False, False, False),
        "hybrid": (True, False, False, False),
        "hybrid_sem": (True, True, False, False),
        "hybrid_mem": (True, True, True, True),
    }

    for config, (has_kb, has_sem, has_epi, has_reflection) in expected.items():
        bot = make_bot(
            kb=kb, facts=facts, episodes=episodes, reflection=reflection,
            config=config,
        )
        if config == "no_rag":
            bot.retriever = None
        bot.generate_answer("What do you remember?")
        prompt = bot.client.chat.completions.create.call_args.kwargs[
            "messages"
        ][0]["content"]
        assert ("KB-CFG" in prompt) is has_kb
        assert ("SEMANTIC-EVIDENCE" in prompt) is has_sem
        assert ("EPISODIC-EVIDENCE" in prompt) is has_epi
        assert ("REFLECTION-EVIDENCE" in prompt) is has_reflection
        bot.client.chat.completions.create.reset_mock()
        mock_log_call.reset_mock()


@patch("src.chatbot.log_call")
def test_under_budget_prompt_is_sent_unchanged(mock_log_call):
    bot = make_bot()
    expected_prompt = bot._build_prompt(
        message="Where is my order?",
        semantic_context="",
        episodic_context="",
        reflection_text="No prior session reflection.",
        kb_context="",
        history_text="",
    )

    assert bot.generate_answer("Where is my order?") == "answer"
    call = bot.client.chat.completions.create
    assert call.call_args.kwargs["messages"] == [
        {"role": "user", "content": expected_prompt}
    ]
    assert call.call_args.kwargs["model"] == CHAT_MODEL
    assert call.call_args.kwargs["max_completion_tokens"] == 700
    budget_row = next(
        row.kwargs for row in mock_log_call.call_args_list
        if row.kwargs["call_type"] == "chat_budget"
    )
    assert budget_row["extra_fields"]["context_trimmed"] is False


@patch("src.chatbot.log_call")
def test_context_trims_in_priority_order_and_keeps_top_evidence(
    mock_log_call, monkeypatch
):
    message = "Need order status and preferred language"
    kb = [
        chunk("KB-HIGH", "order status " * 180),
        chunk("KB-LOW", "irrelevant policy " * 260),
    ]
    facts = [
        {"key": "preferred_language", "value": "Hinglish"},
        {"key": "favorite_color", "value": "ultraviolet " * 180},
    ]
    episodes = [
        {"event_type": "order", "text": "order status is shipped", "retrieval_score": 0.9},
        {"event_type": "old", "text": "unrelated event " * 180, "retrieval_score": 0.01},
    ]
    reflection = "REFLECTION-LOW-PRIORITY " + "old summary " * 500
    history = [
        {"user": f"OLD-{index} " + "old history " * 180,
         "assistant": "old response " * 180}
        for index in range(2)
    ] + [{"user": "LATEST-HISTORY", "assistant": "recent reply"}]
    bot = make_bot(
        kb=kb, facts=facts, episodes=episodes,
        reflection={"reflection": reflection}, history=history,
    )

    expected_prompt = bot._build_prompt(
        message=message,
        semantic_context="- preferred_language: Hinglish",
        episodic_context="- order: order status is shipped",
        reflection_text=None,
        kb_context=bot._render_kb(kb[:1]),
        history_text="User: LATEST-HISTORY\nAssistant: recent reply",
    )
    required_budget = len(TOKENIZER.encode(
        expected_prompt, disallowed_special=()
    ))
    monkeypatch.setattr(
        chatbot_module, "CONTEXT_WINDOW",
        required_budget + 20 + 700 + CONTEXT_OVERHEAD_MARGIN,
    )

    rendered_sections = []
    build_prompt = bot._build_prompt

    def record_prompt_build(**kwargs):
        rendered_sections.append(kwargs.copy())
        return build_prompt(**kwargs)

    bot._build_prompt = record_prompt_build

    assert bot.generate_answer(message) == "answer"
    sent_prompt = bot.client.chat.completions.create.call_args.kwargs[
        "messages"
    ][0]["content"]
    assert sent_prompt == expected_prompt
    assert "REFLECTION-LOW-PRIORITY" not in sent_prompt
    assert "PREVIOUS SESSION REFLECTION:" not in sent_prompt
    assert "OLD-0" not in sent_prompt and "OLD-1" not in sent_prompt
    assert "LATEST-HISTORY" in sent_prompt
    assert "ultraviolet" not in sent_prompt
    assert "unrelated event" not in sent_prompt
    assert "KB-LOW" not in sent_prompt
    assert "KB-HIGH" in sent_prompt
    assert message in sent_prompt
    assert "Do not claim that a booking is complete unless the database tool confirms it." in sent_prompt

    # Each category starts trimming only after all higher-priority categories
    # have already been removed as needed.
    first_reflection_removal = next(
        i for i, state in enumerate(rendered_sections)
        if state["reflection_text"] is None
    )
    assert rendered_sections[first_reflection_removal - 1]["reflection_text"] == reflection
    assert rendered_sections[first_reflection_removal]["history_text"].count("User:") == 3

    first_history_removal = next(
        i for i, state in enumerate(rendered_sections)
        if state["history_text"].count("User:") < 3
    )
    assert rendered_sections[first_history_removal]["reflection_text"] is None
    assert rendered_sections[first_history_removal]["semantic_context"] == (
        "- preferred_language: Hinglish\n- favorite_color: " + "ultraviolet " * 180
    )

    first_memory_removal = next(
        i for i, state in enumerate(rendered_sections)
        if state["semantic_context"] != rendered_sections[0]["semantic_context"]
        or state["episodic_context"] != rendered_sections[0]["episodic_context"]
    )
    assert rendered_sections[first_memory_removal]["reflection_text"] is None
    assert rendered_sections[first_memory_removal]["history_text"].count("User:") == 1

    first_kb_removal = next(
        i for i, state in enumerate(rendered_sections)
        if state["kb_context"] != rendered_sections[0]["kb_context"]
    )
    assert rendered_sections[first_kb_removal]["reflection_text"] is None
    assert rendered_sections[first_kb_removal]["history_text"].count("User:") == 1
    assert rendered_sections[first_kb_removal]["semantic_context"] == (
        "- preferred_language: Hinglish"
    )
    assert rendered_sections[first_kb_removal]["episodic_context"] == (
        "- order: order status is shipped"
    )

    budget_row = next(
        row.kwargs for row in mock_log_call.call_args_list
        if row.kwargs["call_type"] == "chat_budget"
    )
    assert budget_row["extra_fields"]["context_trimmed"] is True
    assert budget_row["extra_fields"]["estimated_input_tokens"] <= (
        budget_row["extra_fields"]["available_input_budget_tokens"]
    )


@patch("src.chatbot.log_call")
def test_oversized_core_returns_fallback_without_groq_call(
    mock_log_call, monkeypatch
):
    bot = make_bot()
    monkeypatch.setattr(chatbot_module, "CONTEXT_WINDOW", 850)

    reply = bot.generate_answer("A short message")

    assert "Please shorten it" in reply
    bot.client.chat.completions.create.assert_not_called()
    failure_row = next(
        row.kwargs for row in mock_log_call.call_args_list
        if row.kwargs["call_type"] == "chat_budget"
    )
    assert failure_row["extra_fields"]["budget_failure"] is True
    assert failure_row["extra_fields"]["provider_call_made"] is False


@patch("src.chatbot.log_call")
def test_preflight_estimate_and_actual_usage_are_separate_rows(mock_log_call):
    bot = make_bot()
    bot.generate_answer("Where is my order?")

    rows = [call.kwargs for call in mock_log_call.call_args_list]
    preflight = next(row for row in rows if row["call_type"] == "chat_budget")
    actual = next(row for row in rows if row["call_type"] == "chat")
    assert preflight["extra_fields"]["token_count_type"] == "local_estimate"
    assert preflight["input_tokens"] == 0
    assert actual["input_tokens"] == 321
    assert actual["output_tokens"] == 42
    assert actual["extra_fields"]["token_count_type"] == "provider_actual"
    assert actual["extra_fields"]["actual_usage_available"] is True
    assert actual["extra_fields"]["estimated_input_tokens"] == (
        preflight["extra_fields"]["estimated_input_tokens"]
    )
    assert actual["extra_fields"]["available_input_budget_tokens"] == 3332


def test_chat_budget_preflight_writes_jsonl_record(tmp_path, monkeypatch):
    log_path = tmp_path / "calls.jsonl"
    monkeypatch.setattr(logger_module, "CALL_LOG_PATH", log_path)
    bot = make_bot()

    bot.log_chat_budget(
        estimated_input_tokens=123,
        input_budget_tokens=3332,
        retrieved_tokens=45,
        context_trimmed=True,
        budget_failure=False,
    )

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert isinstance(record, dict)
    assert record["call_type"] == "chat_budget"
    assert record["estimated_input_tokens"] == 123
    assert record["available_input_budget_tokens"] == 3332
    assert record["context_trimmed"] is True
