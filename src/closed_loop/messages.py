"""Every sentence the wearer can see, in one place, so it can be reviewed.

Rules (Team 3 6.7, Team 1 design cautions):
  * Describe, never diagnose: say what the watch sees, never "you're having a
    panic attack". The word "panic" never appears in anything the wearer sees.
  * Never reassure that symptoms are harmless: a heart attack shares panic's
    chemistry and symptoms (Little 1986, Slavikova 2007, Fieraru 2026).
  * Calm, action-first wording: alarm-style alerts raised anxiety and skin
    conductance in people with panic disorder (Ehlers 1988).
  * Open the pacer with breathing, not heart rate: heart-rate feedback raised
    anxiety in people with panic disorder (Ehlers 1988; Team 1 Day 2 wording).
    Heart-rate wording stays in the safety messages, where the wearer needs it.
  * Pace breathing slowly; never ask for deep or big breaths (Team 1:
    over-breathing cuts vagal tone, George 1989; CART, Meuret and Ritz 2010).

tests/test_messages.py enforces these rules on every entry. Wording is a
draft for Team 1 to review.
"""

MESSAGES: dict[str, str] = {
    "offer_breathing": "Your body seems a bit keyed up. Want to breathe slowly with me for a few minutes?",
    "pacer_started": "Let's breathe slowly together. Follow the gentle pulses on your wrist.",
    "check_in": "How are you right now?",
    "red_flag_chest_pain": "Do you have any chest pain or pressure?",
    "red_flag_breathing": "Are you having trouble breathing?",
    "red_flag_fainting": "Do you feel faint, or have you fainted?",
    "red_flag_first_time": "Is this the first time you've felt like this?",
    "first_episode_check": "Since this is the first time, please get a medical check soon. If anything gets worse, call your local emergency number.",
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

# Asked one at a time, symptoms first (Team 1 Day 2: separate the symptom
# questions from "first time"). Keys match SafetyLayer.answer_red_flags.
RED_FLAG_QUESTIONS = (
    ("chest_pain", "red_flag_chest_pain"),
    ("breathing_trouble", "red_flag_breathing"),
    ("fainting", "red_flag_fainting"),
    ("first_time", "red_flag_first_time"),
)


def text(message_id: str, **kwargs) -> str:
    return MESSAGES[message_id].format(**kwargs)
