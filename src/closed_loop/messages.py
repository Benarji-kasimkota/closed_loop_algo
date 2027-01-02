"""Every sentence the wearer can see, in one place, so it can be reviewed.

Rules (Team 3 6.7, Team 1 design cautions):
  * Describe, never diagnose: say what the watch sees, never "you're having a
    panic attack". The watch never says what it thinks a moment was; "panic"
    appears only as a choice the wearer picks (Team 1, Jan 1).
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
    # Team 1 day 6 (Jan 1): after the wearer's own panic tap the offer names no body state
    "offer_breathing_tap": "Want to breathe slowly with me for a few minutes?",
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
    # Phase B day 6 (Team 1, Team 3 15.7): the settling check and the responsiveness check are kept apart.
    "pacer_check_in": "Do you feel better now?",
    "pacer_check_in_again": "Checking in again. Do you feel better now?",
    # Team 1 review, Phase B day 7 (Jan 2): the first check shows a short animation of the twist
    "responsive_check": "Tap the screen, or turn your wrist back and forth, to let me know you're there.",
    "responsive_check_again": "Tap the screen now to let me know you're there.",
    "twist_setup": "Try it now: turn your wrist back and forth.",
    "twist_setup_done": "Got it. That's how you let me know you're there.",
    "second_session_offer": "That's okay. Would you like another round of slow breathing?",
    "contact_offer": "Would you like me to message your trusted contact so they can check on you?",
    "crisis_line_offer": "Would you like to talk to someone now? You can call or text 988.",
    "call_button": "For a medical emergency, you can call 9-1-1 from here.",
    "countdown": "You haven't answered. Calling for help in {seconds} seconds. Tap the screen to cancel.",
    "countdown_call_button": "You haven't answered. The call button will come up in {seconds} seconds. Tap the screen to cancel.",
    "countdown_cancelled": "Okay, no call. I'm still here.",
    "emergency_call_ready": "You haven't answered. Your trusted contact has been told. Tap here to call 9-1-1.",
    "emergency_call_ready_no_contact": "You haven't answered. Tap here to call 9-1-1.",
    # Sent to the trusted contact, never to the wearer. Never says "unconscious":
    # a watch cannot sense consciousness, only whether the person answers (Team 2).
    "contact_no_answer": "{name}'s watch checked on them twice and they did not respond. Heart rate {hr} bpm ({grade} signal). Location attached. Please check on them.",
    "contact_wearer_asked": "{name} asked their watch to let you know they're having a hard time and would like you to check on them. Location attached.",
    "contact_emergency_called": "{name}'s watch called emergency services. They did not answer two prompts. Heart rate {hr} bpm ({grade} signal). Location attached.",
    # Played on the emergency call when auto_call is on (off by default). Says what the watch saw, never
    # "unconscious" (Team 1, Team 3 15.7).
    "emergency_call_recording": "This is an automated call from a wearable. The wearer did not respond to two prompts and has not moved. Heart rate {hr} bpm, signal grade {grade}. Their location is being sent.",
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
    # Phase B day 5 (Team 1, Dec 31): the evening check shows only a time and a length, never a
    # heart rate, a score or the watch's guess (Ehlers 1988; Siepe & Fried 2025).
    "evening_check": "Quick look back at today. About 20 seconds.",
    "evening_check_surge": "Around {time}, for about {minutes} minutes. What was going on?",
    "evening_check_done": "Thanks. That's all for today.",
    # Team 1 day 5: after "Panic or sudden fear", three short questions, asked in the evening.
    "symptom_built_fast": "Did it build up to its worst within about 10 minutes?",
    "symptom_list": "What did you feel? Tap any.",
    "symptom_strength": "At its worst, how strong? 0 to 10",
    # Team 1 day 6 (Jan 1): said for now as well as next time
    "symptom_safety_line": ("Chest pain, fainting or trouble breathing can have other causes. If you have any of them "
                            "now, call 9-1-1. If they come back, call 9-1-1 then too."),
    "body_detail": "What was it? (You can skip this.)",
    # Team 1 day 5: the one-tap live label (a long-press on the watch)
    "live_tap_logged": "Logged. When did it start?",
    "live_tap_what": "What is it?",
    # Team 1 day 4: progress toward the 10 labels a personal model needs.
    "label_progress": "{count} of {needed} answers so far. With {needed}, the watch can start learning your own patterns.",
    "label_progress_done": "Thanks: you've given enough answers for the watch to start learning your own patterns.",
}

# Recovery tap answers (Team 1 day 3); keys are internal.
RECOVERY_OPTIONS = ("calmer", "about_the_same", "worse")

# Shown on every label tap and in the evening check (Team 1 day 5, Dec 31: exact wording, fixed
# order). Keys are internal labels; the wearer sees the text. Day 4 kept "panic" off the
# choices; Team 1's day 5 wording names it as the wearer's own choice. The watch still never
# says what it thinks a moment was.
LABEL_OPTIONS = (
    ("sudden_fear", "Panic or sudden fear"),
    ("stress", "Stress or worry"),
    ("body", "Something physical"),
    ("nothing", "Nothing I noticed"),
    ("dont_remember", "Don't remember"),
)
BODY_HINT = "exercise, stairs, coffee, illness, heat"  # small text under "Something physical"
BODY_DETAILS = ("exercise", "coffee", "ill", "hot", "other")

# The live tap (Team 1 day 5): when did it start, then what is it ("later" goes to the evening check).
STARTED_OPTIONS = (("just_now", 0.0), ("5_min", 300.0), ("15_min", 900.0), ("30_min_or_more", 1800.0))
LIVE_TAP_OPTIONS = (("sudden_fear", "Panic or fear"), ("stress", "Stress"), ("body", "Body"), ("later", "Later"))

# Older label keys (v0.2, the check-in and day 4) and the choice each one becomes.
# Day 4's "not sure" splits into "nothing I noticed" and "don't remember"; old answers
# become "don't remember", which moves nothing.
LEGACY_LABELS = {
    "dizzy_or_short_of_air": "sudden_fear",
    "exercise": "body",
    "exercising": "body",
    "something_else": "dont_remember",
    "stressed": "stress",
    "fine": "nothing",
    "not_sure": "dont_remember",
}

# The 13 DSM-5 panic symptoms in plain words, in a fixed order (Team 1 day 5).
PANIC_SYMPTOMS = (
    ("heart", "Pounding heart"), ("breath", "Short of breath"), ("chest", "Chest tight or pain"),
    ("dizzy", "Dizzy"), ("shaking", "Shaking"), ("sweating", "Sweating"), ("hot_cold", "Hot or cold"),
    ("tingling", "Tingling or numb"), ("unreal", "Feeling unreal"), ("control", "Fear of losing control"),
    ("dying", "Fear of dying"), ("choking", "Choking"), ("nausea", "Nausea"),
)
# Team 1 day 6 (Jan 1): outside the 13 DSM-5 items, never counted toward 4, but it gets the safety line
EXTRA_SYMPTOMS = (("fainted", "Fainted or nearly fainted"),)
SAFETY_LINE_SYMPTOMS = ("chest", "breath", "choking", "fainted")

# Asked after a "Panic or sudden fear" answer (Team 1 day 5); every one can be skipped.
SYMPTOM_QUESTIONS = (
    ("built_fast", "symptom_built_fast"),
    ("symptoms", "symptom_list"),
    ("strength", "symptom_strength"),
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
