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
