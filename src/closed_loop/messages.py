"""Every sentence the wearer can see, in one place, so it can be reviewed.

Rules (Team 3 6.7, Team 1 design cautions):
  * Describe, never diagnose: say what the watch sees, never "you're having a
    panic attack". The word "panic" never appears in anything the wearer sees.
  * Never reassure that symptoms are harmless: a heart attack shares panic's
    chemistry and symptoms (Little 1986, Slavikova 2007, Fieraru 2026).
  * Calm, action-first wording: alarm-style alerts raised anxiety and skin
    conductance in people with panic disorder (Ehlers 1988).
  * Pace breathing slowly; never ask for deep or big breaths (Team 1:
    over-breathing cuts vagal tone, George 1989; CART, Meuret and Ritz 2010).

tests/test_messages.py enforces these rules on every entry. Wording is a
draft for Team 1 to review.
"""

MESSAGES: dict[str, str] = {
    "offer_breathing": "Your body seems a bit keyed up. Want to breathe slowly with me for a few minutes?",
    "pacer_started": "Your heart rate is high while you're still. Follow the gentle pulses on your wrist: in as it rises, out slowly as it fades.",
    "check_in": "How are you right now?",
    "red_flag_question": "Do you have chest pain or pressure, trouble breathing, or feel faint? Or is this the first time you've felt like this?",
    "get_help_now": "Please get medical help now. Call your local emergency number. You can keep the slow breathing going while you call.",
    "known_heart_condition": "You told us you have a heart condition. Please get medical help now. Call your local emergency number. The slow breathing can run while you call.",
    "not_settling": "Your heart rate has stayed high for a while. Please consider getting medical help. The slow breathing can keep running.",
    "hr_ceiling": "Your heart rate is very high while you're still. Please get medical help now. Call your local emergency number.",
    "rhythm_check": "Your watch saw an uneven pulse while you were still. A watch can't check heart rhythm properly, so it's worth asking a doctor to check.",
    "sustained_load": "Your watch has seen a lot of high-arousal time over the past few weeks. It may be worth mentioning to a doctor.",
    "baseline_shift": "Your readings this week look different from your usual. Has anything changed, like a new medicine, illness, travel, a new job or the season?",
    "post_episode": "Your heart rate is back near your usual. That lasted {minutes} minutes. You got through it.",
}

CHECK_IN_OPTIONS = ("stressed", "fine", "exercising")


def text(message_id: str, **kwargs) -> str:
    return MESSAGES[message_id].format(**kwargs)
