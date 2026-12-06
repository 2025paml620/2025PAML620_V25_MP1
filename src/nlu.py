"""
Rule-based NLU for RecallBot V25 (intent + entities).

The dialogue manager in src/chatbot.py routes messages with the same rule
families (forget -> memory, booking -> slot filling, order ID -> database
read, otherwise -> retrieval + generation). This module makes that NLU step
explicit so it can be logged (call_type "nlu") and measured against labelled
utterances (see src/evaluate_nlu.py and data/nlu_labelled.json).

Intents (coarse, aligned with the dialogue-manager routes):
    chit_chat, set_preference, update_preference, forget, get_order,
    book_delivery, provide_slot, confirm_booking, cancel_booking,
    complaint, memory_recall, state_follow_up, kb_question
"""

import re

from src.fact_extractor import extract_facts, extract_forget_action

INTENTS = (
    "chit_chat", "set_preference", "update_preference", "forget",
    "get_order", "book_delivery", "provide_slot", "confirm_booking",
    "cancel_booking", "complaint", "memory_recall", "state_follow_up",
    "kb_question",
)

ORDER_ID = re.compile(r"\bORD-\d+\b", re.IGNORECASE)
POLICY_CODE = re.compile(r"\b(?!ORD-)[A-Z]{2,5}-\d{2,4}\b")
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
WRITTEN_DATE = re.compile(
    r"\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{4}\b",
    re.IGNORECASE,
)
WEEKDAY = re.compile(
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)
SLOT = re.compile(r"\b(morning|afternoon|evening|subah|dopahar|shaam)\b", re.IGNORECASE)

BOOKING_PHRASES = (
    "book delivery", "book a delivery", "schedule delivery",
    "reschedule delivery", "delivery book", "delivery schedule",
    "delivery ke liye book", "book a slot", "book a delivery slot",
)
COMPLAINT_PHRASES = (
    "damaged", "broken", "wrong item", "not working", "defective",
    "faulty", "complaint about", "want to report",
)
RECALL_PATTERNS = (
    r"\bdo you (still )?remember\b", r"\bwhat did i\b", r"\bdid i (ask|say|tell|book)\b",
    r"\bwhich .* did i\b", r"\bwhat .* do i (currently )?prefer\b",
    r"\bdo i (currently )?prefer\b", r"\bmaine .* (kiya|kaha|bataya) tha\b",
    r"\byaad hai\b", r"\bremember about me\b", r"\bthe complaint i raised\b",
    r"\bkar di,? right\b", r"\bremove kar di\b", r"\blast time you told me\b",
    r"\bmy (current|preferred) \w+\b.*\?", r"\bwhich .* (do|did) i\b",
)
FOLLOW_UP_PATTERNS = (
    r"^\s*(and|aur)\s+(for|what about|ke liye)\b", r"^\s*what about\b",
    r"^\s*and for\b", r"^\s*aur\b.*\bke liye\b",
)
CHIT_CHAT_PATTERNS = (
    r"^\s*(hi|hello|hey|namaste)\b(?!.*\b(update|order|refund|return)\b)",
    r"^\s*(thanks|thank you|great,? thanks|ok thanks|shukriya|dhanyavaad)\b(?!.*\?)",
    r"\bthat is all\b", r"\bthat's all\b", r"\bbye\b", r"\bi will check again later\b",
    r"\btips for\b", r"\bhow are you\b", r"\bthat explanation was helpful\b",
)
UPDATE_MARKERS = (
    r"\bupdate\b", r"\bactually\b", r"\bab\b.*\bnahi\b", r"\binstead\b",
    r"\bnow\b", r"\bchange my\b", r"\bno longer\b",
)
CONFIRM = re.compile(r"^\s*(yes|yeah|yep|haan|han|ha|confirm|confirmed)\b", re.IGNORECASE)
CANCEL = re.compile(r"^\s*(no|nope|cancel|nahi)\s*[.!]?\s*$", re.IGNORECASE)
QUESTION_WORDS = re.compile(
    r"\?|\b(what|how|when|which|where|why|can|does|is|are|kya|kaise|kab|"
    r"kitne|kaunse|kaunsa|kahan|hota)\b",
    re.IGNORECASE,
)


def extract_entities(message: str) -> dict:
    """Return the identifiers and slot values the dialogue manager uses."""
    entities = {}
    order = ORDER_ID.search(message)
    if order:
        entities["order_id"] = order.group(0).upper()
    codes = sorted({code.upper() for code in POLICY_CODE.findall(message)})
    if codes:
        entities["policy_codes"] = codes
    date = ISO_DATE.search(message) or WRITTEN_DATE.search(message)
    if date:
        entities["date_text"] = date.group(0)
    weekday = WEEKDAY.search(message)
    if weekday:
        entities["weekday"] = weekday.group(1).capitalize()
    slot = SLOT.search(message)
    if slot:
        entities["time_slot"] = {
            "subah": "Morning", "dopahar": "Afternoon", "shaam": "Evening",
        }.get(slot.group(1).lower(), slot.group(1).capitalize())
    facts = extract_facts(message)
    if facts:
        entities["facts"] = facts
    forget = extract_forget_action(message)
    if forget:
        entities["forget"] = forget
    return entities


def _any(patterns, text):
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def detect_intent(message: str, state: dict | None = None) -> dict:
    """
    Classify one user message. Rule order follows the dialogue manager:
    memory actions, then the slot-filling task, then tools, then generation.
    """
    state = state or {}
    text = " ".join(str(message).strip().split())
    lower = text.lower()
    entities = extract_entities(text)
    pending = state.get("pending_booking")

    if "forget" in entities:
        intent = "forget"
    elif pending and CONFIRM.match(lower):
        intent = "confirm_booking"
    elif pending and CANCEL.match(lower):
        intent = "cancel_booking"
    elif _any(FOLLOW_UP_PATTERNS, lower):
        intent = "state_follow_up"
    elif any(phrase in lower for phrase in BOOKING_PHRASES):
        intent = "book_delivery"
    elif pending and (
        "date_text" in entities or "time_slot" in entities or "weekday" in entities
    ) and not QUESTION_WORDS.search(lower):
        intent = "provide_slot"
    elif "facts" in entities:
        intent = "update_preference" if _any(UPDATE_MARKERS, lower) else "set_preference"
    elif _any(RECALL_PATTERNS, lower):
        intent = "memory_recall"
    elif any(phrase in lower for phrase in COMPLAINT_PHRASES):
        intent = "complaint"
    elif "order_id" in entities:
        intent = "get_order"
    elif _any(CHIT_CHAT_PATTERNS, lower):
        intent = "chit_chat"
    elif QUESTION_WORDS.search(lower) or "policy_codes" in entities:
        intent = "kb_question"
    else:
        intent = "chit_chat"

    return {"intent": intent, "entities": entities}
