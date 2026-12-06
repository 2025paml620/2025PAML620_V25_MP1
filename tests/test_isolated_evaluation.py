from pathlib import Path
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import json

from src.isolated_evaluation import (
    copy_source_state,
    is_quota_error,
    latest_by_turn,
    provider_error_details,
    quota_retry_plan,
    request_pacing_wait_seconds,
    retry_after_seconds,
    sanitize_provider_message,
)


class ProviderError(Exception):
    def __init__(
        self,
        message="provider response",
        *,
        status=429,
        headers=None,
        body=None,
        request_id=None,
        code=None,
    ):
        super().__init__(message or "")
        self.message = message
        self.status_code = status
        self.body = body
        self.request_id = request_id
        self.code = code
        self.response = SimpleNamespace(status_code=status, headers=headers or {})


def test_quota_errors_are_detected_without_retrying_or_exposing_payload():
    assert is_quota_error(ProviderError("quota reached"))
    assert is_quota_error(RuntimeError("RESOURCE_EXHAUSTED"))
    assert not is_quota_error(RuntimeError("invalid prompt"))


def test_retry_after_header_is_used_as_seconds():
    error = ProviderError(headers={"Retry-After": "4.5"})
    assert retry_after_seconds(error) == 4.5
    assert quota_retry_plan(error, 1)["delay_seconds"] == 4.5


def test_retry_after_http_date_is_parsed():
    now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
    error = ProviderError(headers={"retry-after": "Sat, 05 Dec 2026 12:00:09 GMT"})
    assert retry_after_seconds(error, now=now) == 9.0


def test_missing_retry_after_uses_bounded_exponential_backoff():
    plan = quota_retry_plan(
        ProviderError(), 3, backoff_base_seconds=2, max_wait_seconds=10
    )
    assert plan == {
        "delay_seconds": 8,
        "retry_after_seconds": None,
        "pause_reason": None,
    }


def test_retry_after_over_wait_limit_pauses_instead_of_sleeping_too_long():
    plan = quota_retry_plan(
        ProviderError(headers={"retry-after": "900"}), 1, max_wait_seconds=120
    )
    assert plan["delay_seconds"] is None
    assert plan["pause_reason"] == "retry_after_exceeds_max_wait"


def test_http_400_diagnostics_capture_structured_error_and_request_id():
    error = ProviderError(
        None,
        status=400,
        body={"error": {"message": "Unsupported request field", "code": "bad_request"}},
        headers={"x-request-id": "req_400_example"},
    )

    details = provider_error_details(
        error,
        run_id="factmem__hybrid_sem__session_B",
        evaluation_run_id="factmem",
        session="B",
        turn_id=28,
    )

    assert details["error_status"] == 400
    assert details["error_type"] == "ProviderError"
    assert details["error_code"] == "bad_request"
    assert details["provider_error_message"] == "Unsupported request field"
    assert details["provider_request_id"] == "req_400_example"
    assert details["run_id"] == "factmem__hybrid_sem__session_B"
    assert details["evaluation_run_id"] == "factmem"
    assert details["session"] == "B"
    assert details["turn_id"] == 28


def test_http_429_diagnostics_include_retry_information():
    error = ProviderError(
        "Rate limit reached",
        status=429,
        headers={"Retry-After": "7.5", "x-request-id": "req_429_example"},
        body={"error": {"message": "Rate limit reached", "code": "rate_limit_exceeded"}},
    )

    details = provider_error_details(
        error,
        run_id="run_b",
        evaluation_run_id="run",
        session="B",
        turn_id=28,
    )

    assert details["error_status"] == 429
    assert details["error_code"] == "rate_limit_exceeded"
    assert details["provider_request_id"] == "req_429_example"
    assert details["retry_after_seconds"] == 7.5


def test_missing_request_id_is_recorded_as_null():
    error = ProviderError("Bad request", status=400, headers={})
    details = provider_error_details(
        error, run_id="run_b", evaluation_run_id="run", session="B", turn_id=28
    )
    assert details["provider_request_id"] is None


def test_request_id_is_read_from_exception_when_available():
    error = ProviderError("Bad request", status=400, request_id="req_exception")
    details = provider_error_details(
        error, run_id="run_b", evaluation_run_id="run", session="B", turn_id=28
    )
    assert details["provider_request_id"] == "req_exception"


def test_provider_error_message_redacts_credentials_and_is_length_limited():
    message = (
        "Invalid value gsk_abcdef123456 api_key=plainsecret "
        "Authorization: Bearer bearersecret client_secret=clientsecret "
        "eyJaaaaa.bbbbb.ccccc " + "x" * 700
    )
    sanitized = sanitize_provider_message(message)

    assert sanitized is not None
    assert len(sanitized) <= 500
    for secret in (
        "gsk_abcdef123456", "plainsecret", "bearersecret",
        "clientsecret", "eyJaaaaa.bbbbb.ccccc",
    ):
        assert secret not in sanitized


def test_missing_or_malformed_error_response_is_safe():
    error = ProviderError(
        None,
        status=429,
        headers=object(),
        body="not-json",
    )
    details = provider_error_details(
        error, run_id="run_b", evaluation_run_id="run", session="B", turn_id=28
    )

    assert details["error_status"] == 429
    assert details["error_type"] == "ProviderError"
    assert details["error_code"] is None
    assert details["provider_error_message"] is None
    assert details["provider_request_id"] is None
    assert details["retry_after_seconds"] is None
    assert "headers" not in details
    assert "body" not in details


def test_request_pacing_respects_rolling_tpm_usage(tmp_path):
    now = datetime(2026, 12, 5, 12, 0, 30, tzinfo=timezone.utc)
    log_path = tmp_path / "calls.jsonl"
    log_path.write_text(json.dumps({
        "ts": (now - timedelta(seconds=30)).isoformat(),
        "call_type": "chat",
        "input_tokens": 4000,
        "output_tokens": 0,
    }) + "\n", encoding="utf-8")

    wait = request_pacing_wait_seconds(log_path, now=now, next_request_tokens=4032)
    assert wait >= 30


def test_request_pacing_uses_configurable_minimum_interval(tmp_path):
    log_path = tmp_path / "calls.jsonl"
    now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
    log_path.write_text(json.dumps({
        "ts": (now - timedelta(seconds=1)).isoformat(),
        "call_type": "chat",
        "input_tokens": 1,
        "output_tokens": 0,
    }) + "\n", encoding="utf-8")
    assert request_pacing_wait_seconds(
        log_path, now=now, min_interval_seconds=3.25
    ) == 2.25


def test_resume_index_uses_latest_append_only_turn_record():
    rows = [
        {"turn_id": 1, "status": "api_error", "attempt": 1},
        {"turn_id": 1, "status": "ok", "attempt": 2},
        {"turn_id": 2, "status": "ok", "attempt": 1},
    ]
    latest = latest_by_turn(rows)
    assert latest[1]["status"] == "ok"
    assert latest[1]["attempt"] == 2
    assert set(latest) == {1, 2}


def test_isolated_state_copy_keeps_source_snapshot_and_worker_copy(tmp_path):
    config_root = tmp_path / "hybrid_mem"
    copy_source_state(config_root)

    for relative in (
        Path("db/recallbot.db"),
        Path("memory/semantic_memory.json"),
        Path("memory/episodic_memory.jsonl"),
        Path("memory/session_reflection.json"),
    ):
        snapshot = config_root / "source_snapshot" / relative
        working = config_root / "working" / relative
        assert snapshot.is_file()
        assert working.is_file()
        assert snapshot.read_bytes() == working.read_bytes()
