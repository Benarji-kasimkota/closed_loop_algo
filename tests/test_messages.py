import re

from closed_loop.messages import MESSAGES

BANNED = [r"\bpanic\b", r"\bjust\b", r"harmless", r"nothing to worry", r"you'?re fine", r"deep breath", r"big breath", r"anxiety attack"]


def test_no_message_diagnoses_or_reassures():
    for key, text in MESSAGES.items():
        for pat in BANNED:
            assert not re.search(pat, text, re.IGNORECASE), (key, pat)


def test_urgent_messages_name_emergency_help():
    for key in ("get_help_now", "hr_ceiling", "known_heart_condition", "not_settling_firm", "sudden_jump_check"):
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


def test_advice_steps_stay_calm():
    """Team 1 Day 4: 120 bpm for 10 min and the 10 min not-settling step are advice, not emergency."""
    for key in ("sustained_fast_rate", "not_settling"):
        assert "emergency" not in MESSAGES[key].lower()


def test_nothing_says_unconscious():
    """Team 2: a watch cannot sense consciousness, only whether the person answers."""
    for key, text in MESSAGES.items():
        assert "unconscious" not in text.lower() and "conscious" not in text.lower(), key


def test_label_options_show_no_heart_rate_or_score():
    # Team 1 day 5 (Dec 31): "Panic or sudden fear" is now named on purpose (the wearer's own
    # word); what must never reach the wearer is a heart rate, a score or the model's guess
    from closed_loop.messages import LABEL_OPTIONS, MESSAGES
    for key, text in LABEL_OPTIONS:
        low = text.lower()
        assert "bpm" not in low and "score" not in low and "heart rate" not in low
    for k in ("evening_check", "evening_check_surge", "evening_check_done"):
        low = MESSAGES[k].lower()
        assert "bpm" not in low and "heart" not in low and "score" not in low
