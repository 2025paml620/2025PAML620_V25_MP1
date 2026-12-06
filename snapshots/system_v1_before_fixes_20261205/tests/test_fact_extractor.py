import pytest

from src.fact_extractor import extract_facts, extract_forget_action


@pytest.mark.parametrize(
    "message, expected",
    [
        ("Please reply in Hindi", [{"key": "preferred_language", "value": "hindi"}]),
        ("Mujhe Hinglish mein reply karo", [{"key": "preferred_language", "value": "hinglish"}]),
        ("I prefer evening delivery", [{"key": "delivery_time_preference", "value": "evening"}]),
        ("Contact me by WhatsApp", [{"key": "contact_preference", "value": "whatsapp"}]),
        ("I prefer electronics", [{"key": "preferred_product_category", "value": "electronics"}]),
        ("I prefer UPI", [{"key": "payment_preference", "value": "upi"}]),
    ],
)
def test_extract_explicit_facts(message, expected):
    assert extract_facts(message) == expected


def test_filler_does_not_create_fact():
    assert extract_facts("Hi, thanks, okay!") == []


def test_question_does_not_create_fact():
    assert extract_facts("What is the status of my order?") == []


def test_forget_one_fact():
    assert extract_forget_action("Please forget my language preference") == {
        "action": "forget_fact",
        "key": "preferred_language",
    }


def test_hinglish_forget_one_fact():
    assert extract_forget_action("Meri language bhool jao") == {
        "action": "forget_fact",
        "key": "preferred_language",
    }


def test_forget_all():
    assert extract_forget_action("Forget everything you know about me") == {
        "action": "forget_user"
    }


def test_forget_request_does_not_extract_facts():
    assert extract_facts("Forget my language preference") == []


@pytest.mark.parametrize(
    "message, expected",
    [
        ("Mujhe delivery evening mein prefer hai.", {
            "key": "delivery_time_preference", "value": "evening",
        }),
        ("Please contact me on WhatsApp for order updates.", {
            "key": "contact_preference", "value": "whatsapp",
        }),
        ("Payment ke liye main usually UPI use karta hoon.", {
            "key": "payment_preference", "value": "upi",
        }),
        ("I mostly shop for electronics.", {
            "key": "preferred_product_category", "value": "electronics",
        }),
        ("Update my delivery preference: ab evening nahi, morning better rahega.", {
            "key": "delivery_time_preference", "value": "morning",
        }),
        ("Hi again. Actually, please update my language preference: Hindi is better for me now.", {
            "key": "preferred_language", "value": "hindi",
        }),
        ("For future deliveries, leave the package with reception if I am unavailable.", {
            "key": "delivery_instruction", "value": "leave with reception if unavailable",
        }),
        ("Please show prices in INR.", {
            "key": "preferred_currency", "value": "INR",
        }),
        ("When I compare electronics, warranty information is important to me.", {
            "key": "comparison_priority", "value": "warranty information",
        }),
    ],
)
def test_extract_annotated_conversation_fact_events(message, expected):
    assert extract_facts(message) == [expected]


def test_annotated_language_and_delivery_updates_extract_new_values():
    from src.fact_extractor import canonical_fact_key

    old_language = extract_facts("Please reply in Hinglish")
    new_language = extract_facts(
        "Hi again. Actually, please update my language preference: Hindi is better for me now."
    )
    old_delivery = extract_facts("Mujhe delivery evening mein prefer hai.")
    new_delivery = extract_facts(
        "Update my delivery preference: ab evening nahi, morning better rahega."
    )

    assert canonical_fact_key(old_language[0]["key"]) == canonical_fact_key(new_language[0]["key"])
    assert (old_language[0]["value"], new_language[0]["value"]) == ("hinglish", "hindi")
    assert canonical_fact_key(old_delivery[0]["key"]) == canonical_fact_key(new_delivery[0]["key"])
    assert (old_delivery[0]["value"], new_delivery[0]["value"]) == ("evening", "morning")


def test_annotated_whatsapp_contact_forget_uses_canonical_key():
    assert extract_forget_action("Please forget my WhatsApp contact preference.") == {
        "action": "forget_fact",
        "key": "contact_preference",
    }
    assert extract_facts("Please forget my WhatsApp contact preference.") == []


@pytest.mark.parametrize(
    "annotation_key, store_key",
    [
        ("contact_channel", "contact_preference"),
        ("contact_preference", "contact_preference"),
        ("preferred_payment_method", "payment_preference"),
        ("payment_preference", "payment_preference"),
        ("preferred_language", "preferred_language"),
        ("delivery_instruction", "delivery_instruction"),
    ],
)
def test_annotation_key_aliases(annotation_key, store_key):
    from src.fact_extractor import canonical_fact_key

    assert canonical_fact_key(annotation_key) == store_key
