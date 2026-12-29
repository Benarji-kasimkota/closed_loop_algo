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
    "not_settling": "Your heart rate has stayed up for about 10 minutes. If it doesn't ease soon, it's worth contacting a doctor. The slow breathing can keep running.",
    "not_settling_firm": "Your heart rate has stayed high for about 30 minutes. Please contact a doctor or urgent care now. If you have chest pain, trouble breathing or feel faint, call your local emergency number.",
    "sustained_fast_rate": "Your heart rate has been above 120 for about 10 minutes while you've been still. It's worth getting it checked by a doctor, today if you can.",
    "sudden_jump_check": "Your heart rate went up suddenly and is very steady. A watch can't tell why, so please get it checked by a doctor. If you have chest pain, trouble breathing or feel faint, call your local emergency number.",
    "hr_ceiling": "Your heart rate is very high while you're still. Please get medical help now. Call your local emergency number.",
    "rhythm_check": "Your watch saw an uneven pulse while you were still. A watch can't check heart rhythm properly, so it's worth asking a doctor to check.",
    "sustained_load": "Your watch has seen a lot of high-arousal time over the past few weeks. It may be worth mentioning to a doctor.",
    "baseline_shift": "Your readings this week look different from your usual. Has anything changed, like a new medicine, illness, travel, a new job or the season?",
    "post_episode": "Your heart rate is back near your usual. That lasted {minutes} minutes. You got through it.",
    # v0.2 escalation step (Feasibility Report). Calm words, one large tap, no fast vibration.
    "pacer_check_in": "Do you feel better now? Tap once for yes, or turn your wrist for no.",
    "pacer_check_in_again": "Checking in again. Do you feel better now? Tap once for yes.",
    "second_session_offer": "That's okay. Would you like another round of slow breathing?",
    "contact_offer": "Would you like me to message your trusted contact so they can check on you?",
    "call_button": "If this is a medical emergency, you can call emergency services from here.",
    "countdown": "You haven't answered and your heart rate is very high. Calling emergency services in {seconds} seconds. Tap to cancel.",
    "countdown_cancelled": "Okay, no call. I'm still here. The slow breathing can keep running.",
    "emergency_call_ready": "You haven't answered. Your trusted contact has been told. Tap here to call emergency services.",
    # Sent to the trusted contact, never to the wearer. Never says "unconscious":
    # a watch cannot sense consciousness, only whether the person answers (Team 2).
    "contact_no_answer": "{name}'s watch asked twice whether they felt better and they did not answer. Heart rate {hr} bpm ({grade} signal). Location attached. Please check on them.",
    "contact_wearer_asked": "{name} asked their watch to let you know they're having a hard time and would like you to check on them. Location attached.",
    "contact_emergency_called": "{name}'s watch called emergency services. They did not answer two prompts. Heart rate {hr} bpm ({grade} signal). Location attached.",
    # v0.2 label tap after an episode (Team 1 Phase B day 2): the only way to tell
    # a sudden wave of fear from stress. Feeds the per-person calibration path.
    "label_tap": "When you have a moment: what was that like?",
    # Phase B day 3 (Team 1): the cue stops or changes if arousal rises while it runs
    # (relaxation-induced anxiety in about 15-53%). Never blames the wearer.
    "cue_stopped": "Let's pause the breathing for now. Some people find it doesn't suit them in the moment, and that's okay.",
    "cue_switch_offer": "Let's pause the breathing. Would you like to try something else, like naming a few things you can see around you?",
    # Phase B day 3 (Team 1): recovery taps at the cue's end and 10 minutes later.
    "recovery_tap": "How do you feel compared with before?",
    "recovery_tap_later": "Ten minutes on: how do you feel compared with before?",
}

# Recovery tap answers (Team 1 day 3); keys are internal.
RECOVERY_OPTIONS = ("calmer", "about_the_same", "worse")

# Shown on the label tap. Keys are internal labels; the wearer sees the text.
LABEL_OPTIONS = (
    ("sudden_fear", "A sudden wave of fear"),
    ("dizzy_or_short_of_air", "Dizzy, choking or short of air"),
    ("stress", "Stress"),
    ("exercise", "Exercise"),
    ("something_else", "Something else"),
)

# Contact messages go to another person; the wearer's own rules still apply to them.
CONTACT_MESSAGES = ("contact_no_answer", "contact_wearer_asked", "contact_emergency_called")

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
