"""
Rule-based semantic fact extraction for RecallBot V25.

This module deliberately extracts only a small set of explicit, stable
preferences. It does not store order IDs, card/bank details, passwords,
one-time delivery addresses, or other transient/sensitive information.
"""

import re
from typing import Dict, List, Optional


ANNOTATION_KEY_ALIASES = {
    "preferred_language": "preferred_language",
    "delivery_time_preference": "delivery_time_preference",
    "contact_channel": "contact_preference",
    "contact_preference": "contact_preference",
    "preferred_payment_method": "payment_preference",
    "payment_preference": "payment_preference",
    "preferred_product_category": "preferred_product_category",
    "delivery_instruction": "delivery_instruction",
    "preferred_currency": "preferred_currency",
    "comparison_priority": "comparison_priority",
}


def canonical_fact_key(key: str) -> str:
    """Map annotation/legacy labels to the key used for new store writes."""
    normalized = _normalise_text(key).replace(" ", "_")
    return ANNOTATION_KEY_ALIASES.get(normalized, normalized)


# Each pattern captures an explicitly stated preference/value.
FACT_PATTERNS = [
    (
        "preferred_language",
        [
            r"\b(?:i prefer|please reply in|reply in|speak in|use)\s+(english|hindi|hinglish)\b",
            r"\b(?:mujhe|please)\s+(english|hindi|hinglish)\s+mein(?:\s+reply)?\s+karo\b",
            r"\b(?:meri language|my language)\s+(?:is|=)\s*(english|hindi|hinglish)\b",
            r"\b(?:update\s+)?my language preference\s*:\s*(english|hindi|hinglish)\s+is better\b",
        ],
    ),
    (
        "delivery_time_preference",
        [
            r"\b(?:deliver|delivery)\s+(?:it\s+)?(?:in|during|at)\s+(morning|afternoon|evening)\b",
            r"\b(?:i prefer|prefer)\s+(morning|afternoon|evening)\s+delivery\b",
            r"\b(?:shaam|subah|dopahar)\s+mein\s+delivery\b",
            r"\bmujhe\s+delivery\s+(morning|afternoon|evening)\s+mein\s+prefer\b",
            r"\bdelivery preference\s*:\s*.*?\b(morning|afternoon|evening)\s+better\b",
        ],
    ),
    (
        "contact_preference",
        [
            r"\b(?:contact|notify|inform)\s+me\s+(?:by|through|via)\s+(email|sms|text|phone|call|whatsapp)\b",
            r"\b(?:email|sms|text|phone|call|whatsapp)\s+(?:is|as)\s+my\s+preferred\s+(?:contact|notification)\s+(?:method|channel)\b",
            r"\bmujhe\s+(?:call|message|sms|whatsapp)\s+(?:karna|bhejna)\b",
            r"\bcontact me on\s+(email|sms|text|phone|call|whatsapp)\b",
        ],
    ),
    (
        "preferred_product_category",
        [
            r"\b(?:i prefer|i like|my preferred category is|i usually buy)\s+(electronics|clothing|books|groceries|home appliances)\b",
            r"\b(?:mujhe|i like)\s+(electronics|clothing|books|groceries|home appliances)\s+pasand\s+hai\b",
            r"\bi mostly shop for\s+(electronics|clothing|books|groceries|home appliances)\b",
        ],
    ),
    (
        "payment_preference",
        [
            r"\b(?:i prefer|my preferred payment method is|prefer)\s+(upi|cash on delivery|cod|credit card|debit card|net banking)\b",
            r"\b(?:payment|pay)\s+(?:by|through|using)\s+(upi|cash on delivery|cod|net banking)\b",
            r"\bpayment ke liye main usually\s+(upi|cash on delivery|cod|net banking)\s+use karta hoon\b",
        ],
    ),
    (
        "delivery_instruction",
        [r"\bleave the package with\s+(.+?)\s+if i am unavailable\b"],
    ),
    (
        "preferred_currency",
        [r"\bshow prices in\s+(inr|usd|eur|gbp)\b"],
    ),
    (
        "comparison_priority",
        [r"\bwhen i compare electronics,\s*(.+?)\s+is important to me\b"],
    ),
]


FORGET_ALL_PATTERNS = [
    r"\bforget everything (?:you know )?about me\b",
    r"\bdelete all my (?:saved )?(?:facts|memories|preferences)\b",
    r"\bmeri saari (?:baatein|memories|preferences)\s+bhool jao\b",
    r"\bsab kuchh?\s+bhool jao\b",
]

FORGET_KEY_ALIASES = {
    "language": "preferred_language",
    "my language": "preferred_language",
    "language preference": "preferred_language",
    "meri language": "preferred_language",
    "delivery time": "delivery_time_preference",
    "delivery preference": "delivery_time_preference",
    "contact method": "contact_preference",
    "contact preference": "contact_preference",
    "notification preference": "contact_preference",
    "product category": "preferred_product_category",
    "category preference": "preferred_product_category",
    "payment preference": "payment_preference",
    "payment method": "payment_preference",
}

FORGET_PATTERNS = [
    r"\bforget\s+(?:my\s+)?(?:whatsapp\s+)?(?P<key>contact preference)\b",
    r"\bforget\s+(?:my\s+)?(?P<key>language preference|preferred language|language|delivery time|delivery preference|contact method|notification preference|product category|category preference|payment preference|payment method)\b",
    r"\b(?:bhool jao|bhool jana)\s+(?:meri\s+)?(?P<key>language|delivery preference|contact method|payment preference)\b",
    r"\bmeri\s+(?P<key>language)\s+(?:bhool jao|bhool jana)\b",
]


def _normalise_text(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def extract_forget_action(message: str) -> Optional[Dict[str, str]]:
    """Return a delete action only when the user explicitly asks to forget."""
    text = _normalise_text(message)

    if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in FORGET_ALL_PATTERNS):
        return {"action": "forget_user"}

    for pattern in FORGET_PATTERNS:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            alias = _normalise_text(match.group("key"))
            return {
                "action": "forget_fact",
                "key": canonical_fact_key(FORGET_KEY_ALIASES.get(alias, alias)),
            }

    return None


def extract_facts(message: str) -> List[Dict[str, str]]:
    """
    Extract explicit facts as [{'key': ..., 'value': ...}].

    Returns an empty list for greetings, questions, filler, and unsupported
    statements. Existing SemanticMemoryStore.add_fact handles updates.
    """
    text = _normalise_text(message)

    # A forget request must not also create a new fact from the same message.
    if extract_forget_action(text):
        return []

    facts = []
    for key, patterns in FACT_PATTERNS:
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                value = match.group(1).strip()
                if key == "delivery_time_preference":
                    value = {
                        "shaam": "evening",
                        "subah": "morning",
                        "dopahar": "afternoon",
                    }.get(value, value)
                elif key == "payment_preference" and value == "cod":
                    value = "cash on delivery"
                elif key == "delivery_instruction":
                    value = f"leave with {value} if unavailable"
                elif key == "preferred_currency":
                    value = value.upper()
                elif key == "comparison_priority":
                    value = " ".join(value.split())

                facts.append({"key": key, "value": value})
                break

    # Avoid duplicate keys if more than one pattern matched.
    unique = {}
    for fact in facts:
        unique[fact["key"]] = fact
    return list(unique.values())
