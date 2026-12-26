import re

from closed_loop.messages import MESSAGES

BANNED = [r"\bpanic\b", r"\bjust\b", r"harmless", r"nothing to worry", r"you'?re fine", r"deep breath", r"big breath", r"anxiety attack"]


def test_no_message_diagnoses_or_reassures():
    for key, text in MESSAGES.items():
        for pat in BANNED:
            assert not re.search(pat, text, re.IGNORECASE), (key, pat)


def test_urgent_messages_name_emergency_help():
    for key in ("get_help_now", "hr_ceiling", "known_heart_condition"):
        assert "emergency" in MESSAGES[key].lower()


def test_pacer_opening_leads_with_breathing_not_heart_rate():
    """Team 1 Day 2: heart-rate feedback raised anxiety in panic disorder (Ehlers 1988)."""
    msg = MESSAGES["pacer_started"].lower()
    assert "heart" not in msg and "pulse rate" not in msg
    assert msg.startswith("let's breathe slowly")


def test_each_red_flag_question_asks_one_thing():
    from closed_loop.messages import RED_FLAG_QUESTIONS
    for _, mid in RED_FLAG_QUESTIONS:
        q = MESSAGES[mid]
        assert q.count("?") == 1 and " or is this" not in q.lower()
