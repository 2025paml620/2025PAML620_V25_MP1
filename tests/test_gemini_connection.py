"""
Optional Gemini API integration test for RecallBot V25.

This test is skipped during normal pytest runs because the project now uses
Groq for chat generation. Enable it explicitly only when you want to verify
that the legacy Gemini connection is still available:

    $env:RUN_GEMINI_INTEGRATION = "1"
    python -m pytest -v tests/test_gemini_connection.py

The test never creates a Gemini client during pytest collection.
"""

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

# Load project-level environment files before evaluating the skip condition.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / "apikey.env")
load_dotenv(PROJECT_ROOT / ".env", override=False)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
RUN_GEMINI_INTEGRATION = os.getenv("RUN_GEMINI_INTEGRATION") == "1"


@pytest.mark.skipif(
    not RUN_GEMINI_INTEGRATION or not GEMINI_API_KEY,
    reason=(
        "Optional Gemini integration test. Set RUN_GEMINI_INTEGRATION=1 "
        "and provide GEMINI_API_KEY to enable it."
    ),
)
def test_gemini_connection():
    """Make one small live request to verify Gemini API connectivity."""
    from google import genai

    client = genai.Client(api_key=GEMINI_API_KEY)
    model = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash")

    response = client.models.generate_content(
        model=model,
        contents="Reply with the word OK.",
    )

    assert response is not None
    assert response.text
